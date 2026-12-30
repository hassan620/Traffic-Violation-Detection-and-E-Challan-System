#!/usr/bin/env python3
"""Step 8 - train the Bike/LTV/HTV detector (YOLOv8, transfer learning from COCO).

Two stages
  1. all data (your frames + UA-DETRAC + MIO-TCD), starting from COCO weights
  2. fine-tune on your own frames only (data/dataset/own_only.yaml), backbone
     frozen, low learning rate: adapts the model to your camera and local vehicles

Hardware is detected on the machine that runs this script: model size, batch,
workers and device default to what fits that machine (override any of them).

    python scripts/08_train.py --dry-run          # show settings, validate, no training
    python scripts/08_train.py                    # train with auto settings
    python scripts/08_train.py --model yolov8m.pt --epochs 150 --batch 16
    python scripts/08_train.py --resume runs/<name>_stage1/weights/last.pt
Result: models/best.pt (+ runs/<name>_stage*/ with curves, confusion matrix, ...)
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from wld import hardware  # noqa: E402
from wld.dataio import split_images  # noqa: E402

# Augmentation for fixed roadside cameras: colour/scale/translation and
# horizontal flips help; rotation, vertical flips and shear do not occur.
AUGMENT = dict(hsv_h=0.015, hsv_s=0.6, hsv_v=0.4, degrees=0.0, translate=0.1, scale=0.5, shear=0.0,
               perspective=0.0, flipud=0.0, fliplr=0.5, mosaic=1.0, mixup=0.1)


def num(v: str):
    f = float(v)
    return int(f) if f.is_integer() else f


def list_count(data_yaml: Path, split: str) -> int:
    try:
        return len(split_images(data_yaml, split))
    except (KeyError, FileNotFoundError):
        return 0


def final_metrics(trainer) -> dict:
    m = getattr(trainer, "metrics", None) or {}
    return {k: round(float(v), 4) for k, v in m.items() if isinstance(v, (int, float))}


def main():
    info = hardware.detect()
    rec = hardware.recommend(info)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=ROOT / "data/dataset/data.yaml")
    ap.add_argument("--own-data", type=Path, default=ROOT / "data/dataset/own_only.yaml")
    ap.add_argument("--model", default=rec["model"], help=f"COCO starting weights (auto: {rec['model']})")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--finetune-epochs", type=int, default=30, help="stage 2 on own data (0 = skip)")
    ap.add_argument("--freeze", type=int, default=10, help="layers frozen in stage 2 (10 = backbone)")
    ap.add_argument("--imgsz", type=int, default=640, help="960 helps if vehicles are small/far away (needs more VRAM)")
    ap.add_argument("--batch", type=num, default=rec["batch"], help=f"auto: {rec['batch']}; -1 = AutoBatch (CUDA only)")
    ap.add_argument("--device", default=rec["device"], help=f"auto: {rec['device']} ('0', '0,1', 'cpu', 'mps')")
    ap.add_argument("--workers", type=int, default=rec["workers"])
    ap.add_argument("--cache", default=str(rec["cache"]), help="False | ram | disk (ram speeds up epochs)")
    ap.add_argument("--patience", type=int, default=25, help="early stopping patience (epochs)")
    ap.add_argument("--name", default=f"wld_{datetime.now():%Y%m%d_%H%M}")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resume", type=Path, default=None, help="path to an interrupted run's weights/last.pt")
    ap.add_argument("--dry-run", action="store_true", help="validate settings and data, do not train")
    a = ap.parse_args()

    print(hardware.describe(info, rec))
    from ultralytics import YOLO

    models_dir = ROOT / "models"
    models_dir.mkdir(exist_ok=True)

    if a.resume:
        model = YOLO(str(a.resume))
        model.train(resume=True)
        best = Path(model.trainer.best)
        shutil.copy2(best, models_dir / "best.pt")
        print(f"Resumed run finished. Best weights -> {models_dir / 'best.pt'}")
        return

    if not a.data.exists():
        sys.exit(f"{a.data} not found - run scripts/07_build_dataset.py first.")
    cache = {"false": False, "none": False, "true": "ram"}.get(a.cache.lower(), a.cache)
    if a.device in ("cpu", "mps") and a.batch == -1:
        a.batch = rec["batch"]
        print("AutoBatch needs a CUDA GPU: using batch", a.batch)

    stage1 = dict(data=str(a.data), epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, device=a.device,
                  workers=a.workers, cache=cache, patience=a.patience, project=str(ROOT / "runs"),
                  name=f"{a.name}_stage1", exist_ok=True, seed=a.seed, cos_lr=True, close_mosaic=10,
                  optimizer="auto", plots=True, **AUGMENT)
    do_stage2 = a.finetune_epochs > 0 and a.own_data.exists() and list_count(a.own_data, "train") > 0
    stage2 = dict(stage1, data=str(a.own_data), epochs=a.finetune_epochs, name=f"{a.name}_stage2",
                  optimizer="AdamW", lr0=0.0005, lrf=0.1, warmup_epochs=1, freeze=a.freeze,
                  mosaic=0.5, mixup=0.0, close_mosaic=min(5, a.finetune_epochs), patience=max(10, a.finetune_epochs // 3))

    from ultralytics.cfg import get_cfg
    get_cfg(overrides={k: v for k, v in stage1.items()})  # raises on an invalid setting
    if do_stage2:
        get_cfg(overrides=stage2)
    print(f"\nTraining images: {list_count(a.data, 'train')}, validation: {list_count(a.data, 'val')}")
    print("Stage 1:", {k: v for k, v in stage1.items() if k not in AUGMENT})
    print("Stage 2:", {k: stage2[k] for k in ('data', 'epochs', 'lr0', 'freeze')} if do_stage2 else "skipped (no own_only.yaml or --finetune-epochs 0)")
    if a.dry_run:
        print("\nDry run OK - settings are valid. Remove --dry-run to train.")
        return

    model = YOLO(a.model)
    model.train(**stage1)
    best = Path(model.trainer.best)
    summary = {"stage1": {"best": str(best), "metrics": final_metrics(model.trainer)}}
    shutil.copy2(best, models_dir / "best_stage1.pt")

    if do_stage2:
        model2 = YOLO(str(best))
        model2.train(**stage2)
        best = Path(model2.trainer.best)
        summary["stage2"] = {"best": str(best), "metrics": final_metrics(model2.trainer)}

    shutil.copy2(best, models_dir / "best.pt")
    summary.update(hardware=info, args={k: str(v) for k, v in vars(a).items()}, final_weights=str(models_dir / "best.pt"))
    (models_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nDone. Final weights: {models_dir / 'best.pt'}")
    print("Next: python scripts/09_evaluate_detector.py")


if __name__ == "__main__":
    main()
