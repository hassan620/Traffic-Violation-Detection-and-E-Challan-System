#!/usr/bin/env python3
"""Step 5 - pre-label your frames with a COCO model so you only correct boxes.

Writes a YOLO-format folder you can upload to Roboflow (images + labels +
data.yaml). Classes come out as Bike/LTV/HTV, but COCO calls pickups "truck",
so pre-labelled pickups appear as HTV: fix those to LTV while reviewing.

    python scripts/05_prelabel_frames.py --frames data/raw/own_frames --weights yolov8x.pt
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import yaml  # noqa: E402
from tqdm import tqdm  # noqa: E402

from wld.classes import CLASS_ID, CLASSES  # noqa: E402
from wld.dataio import list_images, write_label, xyxy_to_yolo  # noqa: E402
from wld.detector import VehicleDetector  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames", type=Path, default=ROOT / "data/raw/own_frames")
    ap.add_argument("--out", type=Path, default=ROOT / "data/raw/own_prelabels")
    ap.add_argument("--weights", default="yolov8x.pt", help="bigger COCO model = better pre-labels")
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--imgsz", type=int, default=1280, help="large size helps far-away vehicles")
    ap.add_argument("--device", default=None)
    a = ap.parse_args()

    imgs = list_images(a.frames)
    if not imgs:
        sys.exit(f"No images in {a.frames}")
    det = VehicleDetector(a.weights, conf=a.conf, imgsz=a.imgsz, device=a.device)
    (a.out / "images").mkdir(parents=True, exist_ok=True)
    n_boxes = 0
    for p in tqdm(imgs, desc="pre-labelling"):
        res = det.predict_raw(str(p))
        h, w = res.orig_shape
        rows = []
        if res.boxes is not None:
            for b, c in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.cls.cpu().numpy().astype(int)):
                if c in det.lookup:
                    yb = xyxy_to_yolo(*b, w, h, 2)
                    if yb:
                        rows.append((CLASS_ID[det.lookup[c]], *yb))
        shutil.copy2(p, a.out / "images" / p.name)
        write_label(a.out / "labels" / f"{p.stem}.txt", rows)
        n_boxes += len(rows)
    (a.out / "data.yaml").write_text(yaml.safe_dump({"nc": len(CLASSES), "names": CLASSES}, sort_keys=False), encoding="utf-8")
    (a.out / "classes.txt").write_text("\n".join(CLASSES) + "\n", encoding="utf-8")
    print(f"{len(imgs)} images, {n_boxes} pre-labelled boxes -> {a.out}")
    print("Upload this whole folder to Roboflow, review every image, then export as 'YOLOv8'.")


if __name__ == "__main__":
    main()
