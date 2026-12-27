#!/usr/bin/env python3
"""Step 9 - evaluate the detector on the held-out test frames and compare it with
the pretrained COCO baseline (motorcycle->Bike, car->LTV, bus/truck->HTV).

Both models are scored with the same code, so the comparison is fair:
precision, recall, F1 (at --conf), AP50 and AP50-95 per class, and a confusion
matrix that shows LTV<->HTV mix-ups.

    python scripts/09_evaluate_detector.py
    python scripts/09_evaluate_detector.py --weights models/best.pt --baseline yolov8s.pt --official
Outputs: reports/detector/{metrics.json, comparison.md, confusion_*.png}
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
from tqdm import tqdm  # noqa: E402

from wld.classes import CLASS_ID, CLASSES  # noqa: E402
from wld.dataio import label_path_for, read_label, split_images, yolo_to_xyxy  # noqa: E402
from wld.detector import VehicleDetector  # noqa: E402
from wld.metrics import confusion_matrix, evaluate_detections  # noqa: E402


def load_gt(images):
    gt = {}
    for p in images:
        with Image.open(p) as im:
            w, h = im.size
        rows = read_label(label_path_for(p))
        cls = np.array([r[0] for r in rows], int)
        boxes = np.array([yolo_to_xyxy(*r[1:], w, h) for r in rows]).reshape(-1, 4)
        gt[str(p)] = (cls, boxes)
    return gt


def predict(weights, images, imgsz, device):
    det = VehicleDetector(weights, conf=0.001, imgsz=imgsz, device=device, agnostic_nms=False)
    preds, t = {}, 0.0
    for p in tqdm(images, desc=f"predict {Path(str(weights)).name}"):
        t0 = time.perf_counter()
        boxes = det.predict_raw(str(p), conf=0.001).boxes
        t += time.perf_counter() - t0
        if boxes is None or len(boxes) == 0:
            preds[str(p)] = (np.zeros(0, int), np.zeros(0), np.zeros((0, 4)))
            continue
        c = boxes.cls.cpu().numpy().astype(int)
        keep = np.array([k in det.lookup for k in c], bool)
        cls = np.array([CLASS_ID[det.lookup[k]] for k in c[keep]], int)
        preds[str(p)] = (cls, boxes.conf.cpu().numpy()[keep], boxes.xyxy.cpu().numpy()[keep])
    return preds, 1000 * t / max(len(images), 1), det.is_baseline


def plot_cm(cm, title, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = CLASSES + ["background"]
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)), CLASSES + ["missed"], rotation=30)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    default_data = ROOT / "data/dataset/own_only.yaml"
    ap.add_argument("--data", type=Path, default=default_data if default_data.exists() else ROOT / "data/dataset/data.yaml")
    ap.add_argument("--split", default="test")
    ap.add_argument("--weights", default=str(ROOT / "models/best.pt"))
    ap.add_argument("--baseline", default="yolov8s.pt", help="COCO model for comparison ('' to skip)")
    ap.add_argument("--conf", type=float, default=0.5, help="operating threshold for precision/recall/F1")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", type=Path, default=ROOT / "reports/detector")
    ap.add_argument("--official", action="store_true", help="also run Ultralytics' own val (extra plots)")
    a = ap.parse_args()

    images = split_images(a.data, a.split)
    if not images:
        sys.exit(f"No images in split '{a.split}' of {a.data}")
    a.out.mkdir(parents=True, exist_ok=True)
    print(f"Evaluating on {len(images)} images ({a.data.name}, split={a.split})")
    gt = load_gt(images)

    results = {}
    models = [("fine-tuned", a.weights)] + ([("COCO baseline", a.baseline)] if a.baseline else [])
    for name, w in models:
        preds, ms, _ = predict(w, images, a.imgsz, a.device)
        m = evaluate_detections(gt, preds, len(CLASSES), conf_thr=a.conf)
        cm = confusion_matrix(gt, preds, len(CLASSES), conf_thr=a.conf)
        m["ms_per_image"] = round(ms, 1)
        m["confusion_matrix"] = cm.tolist()
        results[name] = {"weights": str(w), **m}
        plot_cm(cm, f"{name} (conf {a.conf})", a.out / f"confusion_{name.split()[0].replace('-', '_')}.png")

    lines = [f"Test images: {len(images)} | operating threshold conf={a.conf}, IoU=0.5", "",
             "| Model | mAP@0.5 | mAP@0.5:0.95 | Precision | Recall | F1 | " + " | ".join(f"AP50 {c}" for c in CLASSES) + " | ms/img |",
             "|---" * (7 + len(CLASSES)) + "|"]
    for name, r in results.items():
        pcs = " | ".join(f"{pc['AP50']:.3f}" for pc in r["per_class"])
        lines.append(f"| {name} | {r['mAP50']:.3f} | {r['mAP50_95']:.3f} | {r['precision']:.3f} | {r['recall']:.3f} | {r['f1']:.3f} | {pcs} | {r['ms_per_image']} |")
    ft = results["fine-tuned"]["confusion_matrix"]
    ltv, htv = CLASS_ID["LTV"], CLASS_ID["HTV"]
    mix = (ft[ltv][htv] + ft[htv][ltv]) / max(1, sum(ft[ltv][:3]) + sum(ft[htv][:3]))
    lines += ["", f"LTV/HTV mix-ups (fine-tuned, share of matched LTV+HTV boxes): {100 * mix:.1f}%"]
    table = "\n".join(lines)
    print("\n" + table)
    (a.out / "comparison.md").write_text(table + "\n", encoding="utf-8")
    (a.out / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    if a.official:
        from ultralytics import YOLO

        YOLO(a.weights).val(data=str(a.data), split=a.split, imgsz=a.imgsz, device=a.device,
                            project=str(a.out), name="ultralytics_val", exist_ok=True, plots=True)
    print(f"\nSaved to {a.out}")


if __name__ == "__main__":
    main()
