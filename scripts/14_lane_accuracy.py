#!/usr/bin/env python3
"""Step 14 - lane-assignment accuracy (target >= 90% on 200 vehicles).

1) sample: pick random vehicles from a test video, save one image per vehicle
   (lanes drawn, the vehicle boxed) and a CSV with the predicted lane.
2) open each image, write the true lane in the CSV's true_lane column
   (leave 'none' if the vehicle is outside all lanes).
3) score: accuracy overall and per lane.

    python scripts/14_lane_accuracy.py sample --source data/test_videos/clip1.mp4 --n 200
    python scripts/14_lane_accuracy.py score --csv reports/lane_check/lane_samples.csv
"""
from __future__ import annotations

import argparse
import csv
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402

from wld.lanes import LaneLayout  # noqa: E402


def sample(a):
    from wld.detector import VehicleDetector

    layout = LaneLayout.load(a.lanes)
    det = VehicleDetector(a.weights, conf=a.conf, imgsz=a.imgsz, device=a.device)
    cap = cv2.VideoCapture(str(a.source))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    layout = layout.scaled(w, h)
    rng = random.Random(a.seed)
    frames = sorted(rng.sample(range(total), min(total, a.n * 2)))
    out = a.out / "images"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for fi in frames:
        if len(rows) >= a.n:
            break
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, frame = cap.read()
        if not ok:
            continue
        dets = det(frame)
        for d in rng.sample(dets, min(a.per_frame, len(dets))):
            if len(rows) >= a.n:
                break
            sid = len(rows) + 1
            lane = layout.lane_for_box(d.x1, d.y1, d.x2, d.y2)  # same rule as the violation engine
            img = frame.copy()
            for l in layout.lanes:
                cv2.polylines(img, [l.polygon], True, (255, 255, 255), 2)
                x, y = layout.label_points()[l.id]
                org = (min(max(x - 10, 5), w - 40), min(max(y - 15, 35), h - 10))
                cv2.putText(img, str(l.id), org, cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
            cv2.rectangle(img, (int(d.x1), int(d.y1)), (int(d.x2), int(d.y2)), (0, 0, 255), 3)
            cv2.circle(img, (int((d.x1 + d.x2) / 2), int(d.y2)), 6, (0, 0, 255), -1)
            cv2.putText(img, f"#{sid}", (int(d.x1), max(20, int(d.y1) - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
            name = f"sample_{sid:03d}.jpg"
            cv2.imwrite(str(out / name), img)
            rows.append({"sample_id": sid, "image": f"images/{name}", "frame": fi, "class": d.cls,
                         "predicted_lane": lane if lane else "none", "true_lane": ""})
    cap.release()
    path = a.out / "lane_samples.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["sample_id"])
        wr.writeheader()
        wr.writerows(rows)
    print(f"{len(rows)} samples -> {path}. Fill the true_lane column, then run: score --csv {path}")


def score(a):
    rows = [r for r in csv.DictReader(open(a.csv, newline="", encoding="utf-8")) if r.get("true_lane", "").strip()]
    if not rows:
        sys.exit("No rows with true_lane filled in.")
    ok = [r for r in rows if r["predicted_lane"].strip().lower() == r["true_lane"].strip().lower()]
    print(f"Lane assignment accuracy: {len(ok)}/{len(rows)} = {100 * len(ok) / len(rows):.1f}%")
    per = Counter(r["true_lane"] for r in rows)
    good = Counter(r["true_lane"] for r in ok)
    for lane in sorted(per):
        print(f"  lane {lane}: {good[lane]}/{per[lane]} = {100 * good[lane] / per[lane]:.1f}%")
    wrong = Counter((r["true_lane"], r["predicted_lane"]) for r in rows if r not in ok)
    if wrong:
        print("Most common errors (true -> predicted):", wrong.most_common(5))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample")
    s.add_argument("--source", type=Path, required=True)
    s.add_argument("--weights", default=str(ROOT / "models/best.pt"))
    s.add_argument("--lanes", type=Path, default=ROOT / "configs/lanes.json")
    s.add_argument("--n", type=int, default=200)
    s.add_argument("--per-frame", type=int, default=2)
    s.add_argument("--conf", type=float, default=0.5)
    s.add_argument("--imgsz", type=int, default=640)
    s.add_argument("--device", default=None)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--out", type=Path, default=ROOT / "reports/lane_check")
    c = sub.add_parser("score")
    c.add_argument("--csv", type=Path, default=ROOT / "reports/lane_check/lane_samples.csv")
    a = ap.parse_args()
    sample(a) if a.cmd == "sample" else score(a)


if __name__ == "__main__":
    main()
