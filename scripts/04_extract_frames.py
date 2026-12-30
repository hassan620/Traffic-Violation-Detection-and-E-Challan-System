#!/usr/bin/env python3
"""Step 4 - extract frames from your own traffic videos for labelling.

Frames are named <video>__f<frame>.jpg. Keep these names: later steps use them
to keep all frames of one video in the same split (no train/test leakage).
Near-duplicate frames (nothing moved) and blurry frames are skipped.

    python scripts/04_extract_frames.py --videos data/raw/own_videos --every-sec 1.0
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from wld.dataio import list_videos  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--videos", type=Path, default=ROOT / "data/raw/own_videos", help="video file or folder")
    ap.add_argument("--out", type=Path, default=ROOT / "data/raw/own_frames")
    ap.add_argument("--every-sec", type=float, default=1.0, help="one frame every N seconds")
    ap.add_argument("--max-per-video", type=int, default=0, help="0 = no limit")
    ap.add_argument("--min-diff", type=float, default=3.0, help="skip a frame if it barely differs from the last kept one")
    ap.add_argument("--min-sharpness", type=float, default=40.0, help="skip blurry frames (variance of Laplacian)")
    a = ap.parse_args()

    videos = list_videos(a.videos)
    if not videos:
        sys.exit(f"No videos found in {a.videos}")
    a.out.mkdir(parents=True, exist_ok=True)
    grand = 0
    for v in videos:
        cap = cv2.VideoCapture(str(v))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        step = max(1, round(fps * a.every_sec))
        stem = v.stem.replace("__", "_")
        kept = dup = blur = 0
        last = None
        idx = -1
        while True:
            ok = cap.grab()
            if not ok:
                break
            idx += 1
            if idx % step:
                continue
            ok, frame = cap.retrieve()
            if not ok:
                break
            small = cv2.cvtColor(cv2.resize(frame, (320, 180)), cv2.COLOR_BGR2GRAY)
            if cv2.Laplacian(small, cv2.CV_64F).var() < a.min_sharpness:
                blur += 1
                continue
            if last is not None and np.abs(small.astype(np.int16) - last).mean() < a.min_diff:
                dup += 1
                continue
            last = small.astype(np.int16)
            cv2.imwrite(str(a.out / f"{stem}__f{idx:06d}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
            kept += 1
            if a.max_per_video and kept >= a.max_per_video:
                break
        cap.release()
        grand += kept
        print(f"{v.name}: kept {kept} frames (skipped {dup} near-duplicates, {blur} blurry)")
    print(f"Total {grand} frames in {a.out}. Aim for about 800 labelled frames across several videos.")


if __name__ == "__main__":
    main()
