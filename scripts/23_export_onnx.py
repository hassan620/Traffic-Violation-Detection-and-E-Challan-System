"""Make models/best.onnx from your trained best.pt and check that it gives the same detections.

Run this ONCE on your own PC with your normal project .venv, from the project root:

    python scripts/23_export_onnx.py

It (1) exports the model to ONNX (a light format that runs without PyTorch, for free web hosting),
(2) runs the .pt and the .onnx model on the same video frames and compares their detections,
(3) prints PASS or FAIL and how fast the ONNX model is on your CPU.
"""
from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from wld.detector import VehicleDetector  # noqa: E402


def iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def matched(src, dst, thr=0.6):
    """How many boxes in src have a box of the same class in dst with IoU >= thr."""
    n = 0
    for d in src:
        if any(e.cls == d.cls and iou((d.x1, d.y1, d.x2, d.y2), (e.x1, e.y1, e.x2, e.y2)) >= thr for e in dst):
            n += 1
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pt", type=Path, default=ROOT / "models/best.pt", help="your trained best.pt")
    ap.add_argument("--video", type=Path, default=ROOT / "data/samples/MVI_39501.mp4")
    ap.add_argument("--out", type=Path, default=ROOT / "models/best.onnx")
    ap.add_argument("--imgsz", type=int, default=960, help="largest image size the ONNX model will be asked to use")
    ap.add_argument("--frames", type=int, default=10)
    a = ap.parse_args()

    if not a.video.exists() and (ROOT / "data/raw/test_videos" / a.video.name).exists():
        a.video = ROOT / "data/raw/test_videos" / a.video.name  # copies without data/samples

    from ultralytics import YOLO

    print("1/3 Exporting to ONNX (it may offer to install 'onnx': answer yes) ...")
    exported = Path(YOLO(str(a.pt)).export(format="onnx", imgsz=a.imgsz, dynamic=True, simplify=False, opset=12))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    if exported.resolve() != a.out.resolve():  # Ultralytics writes next to the .pt: same file with the default --out
        shutil.copy(exported, a.out)
    print(f"    saved {a.out} ({a.out.stat().st_size / 1e6:.1f} MB)")

    print("2/3 Comparing .pt and .onnx on", a.video.name)
    cap = cv2.VideoCapture(str(a.video))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    pt = VehicleDetector(a.pt, conf=0.4, imgsz=640, device="cpu")
    ox = VehicleDetector(a.out, conf=0.4, imgsz=640)
    n_pt = n_ox = m_pt = m_ox = 0
    t_ox = 0.0
    for k in range(a.frames):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int((k + 0.5) * total / a.frames))
        ok, frame = cap.read()
        if not ok:
            continue
        d_pt = pt(frame)
        t = time.time()
        d_ox = ox(frame)
        t_ox += time.time() - t
        n_pt, n_ox = n_pt + len(d_pt), n_ox + len(d_ox)
        m_pt, m_ox = m_pt + matched(d_pt, d_ox), m_ox + matched(d_ox, d_pt)
    rec = m_pt / max(n_pt, 1)
    pre = m_ox / max(n_ox, 1)
    print(f"    .pt found {n_pt} vehicles, .onnx found {n_ox}")
    print(f"    {rec:.0%} of the .pt detections are also in the .onnx output; {pre:.0%} the other way round")
    print(f"3/3 ONNX speed on this CPU: {1000 * t_ox / a.frames:.0f} ms per frame")
    ok = rec >= 0.9 and pre >= 0.9
    print("PASS: models/best.onnx is ready." if ok else "FAIL: the two models disagree - send this output to the project helper.")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
