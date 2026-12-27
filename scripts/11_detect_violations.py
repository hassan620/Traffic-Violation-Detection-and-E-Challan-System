#!/usr/bin/env python3
"""Step 11 - run wrong-lane detection on videos (inference).

For every frame: detect vehicles -> lane of each box (bottom-centre point) ->
rule check -> per-lane timer. Green = allowed, yellow = Bike/HTV inside the
grace period, red = violation (alarm, snapshot, CSV row).

    python scripts/11_detect_violations.py --source data/test_videos/clip1.mp4 --show --alarm
    python scripts/11_detect_violations.py --source data/test_videos/          # every video in a folder
    python scripts/11_detect_violations.py --source 0 --show                   # webcam
    python scripts/11_detect_violations.py --source clip.mp4 --weights yolov8s.pt   # COCO baseline
Outputs per video in outputs/<video>/: annotated.mp4, violations.csv, snapshots/, summary.json
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tqdm import tqdm  # noqa: E402

from wld.dataio import list_videos  # noqa: E402
from wld.detector import VehicleDetector  # noqa: E402
from wld.engine import is_live_source, run_video  # noqa: E402
from wld.lanes import LaneLayout  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True, help="video file, folder of videos, webcam index or stream URL")
    ap.add_argument("--weights", default=str(ROOT / "models/best.pt"))
    ap.add_argument("--lanes", type=Path, default=ROOT / "configs/lanes.json")
    ap.add_argument("--out", type=Path, default=ROOT / "outputs")
    ap.add_argument("--grace", type=float, default=None, help="override grace_seconds from the lanes config")
    ap.add_argument("--max-missed", type=int, default=None, help="override max_missed_frames")
    ap.add_argument("--conf", type=float, default=0.5)
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default=None, help="'0', 'cpu', 'mps' (default: auto)")
    ap.add_argument("--stride", type=int, default=1, help="process every Nth frame (faster on slow machines)")
    ap.add_argument("--show", action="store_true", help="show a live window (q to stop)")
    ap.add_argument("--no-video", action="store_true", help="do not save annotated.mp4")
    ap.add_argument("--alarm", action="store_true", help="play a sound on each violation")
    ap.add_argument("--save-detections", action="store_true", help="cache raw detections (for 13_grace_ablation.py)")
    ap.add_argument("--max-frames", type=int, default=0, help="stop after N frames (0 = whole video)")
    a = ap.parse_args()

    w = Path(a.weights)
    if not w.exists() and w.parent != Path("."):  # a bare name like yolov8s.pt is downloaded automatically
        sys.exit(f"{w} not found - train first (step 8) or pass --weights yolov8s.pt for the COCO baseline.")
    if not a.lanes.exists():
        sys.exit(f"{a.lanes} not found - draw lanes first (step 10), or copy configs/lanes_example.json.")

    layout = LaneLayout.load(a.lanes)
    det = VehicleDetector(a.weights, conf=a.conf, iou=a.iou, imgsz=a.imgsz, device=a.device)
    print(f"Model: {a.weights} ({'COCO baseline, classes mapped' if det.is_baseline else 'fine-tuned'}) | "
          f"lanes: {a.lanes.name} | grace: {a.grace if a.grace is not None else layout.grace_seconds}s")

    sources = [a.source] if is_live_source(a.source) else list_videos(Path(a.source))
    if not sources:
        sys.exit(f"No videos found at {a.source}")
    for src in sources:
        print(f"\n> {src}")
        bar = tqdm(unit="frame")

        def progress(n, total):
            bar.total = total or None
            bar.n = n
            bar.refresh()

        res = run_video(src, layout, a.out, det, grace=a.grace, max_missed=a.max_missed, stride=a.stride,
                        save_video=not a.no_video, show=a.show, alarm=a.alarm,
                        save_detections=a.save_detections, progress=progress, max_frames=a.max_frames)
        bar.close()
        s = res.summary
        print(f"  {s['violations']} violation(s) {s['violations_per_lane']} | {s['duration_s']}s of video | "
              f"inference {s['avg_inference_ms']} ms/frame ({s['inference_fps']} FPS), end-to-end {s['end_to_end_fps']} FPS")
        print(f"  results: {res.out_dir}")


if __name__ == "__main__":
    main()
