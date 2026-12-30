#!/usr/bin/env python3
"""Step 10 - draw the lane polygons for a camera view (once per camera).

Opens one frame of the video. Click the corners of each lane, starting with
lane 1 (the slow lane), then the next lane, and so on.

  left click   add a point          right click / u   undo last point
  n or Enter   finish this lane     d                 delete last finished lane
  s            save and quit        q or Esc          quit without saving

Lanes listed in --restricted allow only LTV; the others allow all classes.
You can edit the JSON afterwards (rules, grace_seconds, points).

    python scripts/10_draw_lanes.py --source data/raw/own_videos/cam1.mp4 --out configs/lanes.json
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from wld.classes import CLASSES  # noqa: E402
from wld.lanes import Lane, LaneLayout  # noqa: E402

PALETTE = [(255, 160, 0), (60, 200, 60), (0, 140, 255), (200, 0, 200), (0, 200, 255), (255, 255, 0)]
HELP = "click corners | n=finish lane  u=undo  d=delete lane  s=save  q=quit"


def grab_frame(source: str, at_sec: float):
    if Path(source).suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}:
        return cv2.imread(source)
    cap = cv2.VideoCapture(int(source) if source.isdigit() else source)
    cap.set(cv2.CAP_PROP_POS_MSEC, at_sec * 1000)
    ok, frame = cap.read()
    cap.release()
    return frame if ok else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True, help="video, image, or webcam index")
    ap.add_argument("--at-sec", type=float, default=1.0, help="which moment of the video to show")
    ap.add_argument("--out", type=Path, default=ROOT / "configs/lanes.json")
    ap.add_argument("--restricted", default="3,4,5", help="lanes where only LTV is allowed")
    ap.add_argument("--grace", type=float, default=10.0, help="seconds a Bike/HTV may stay in a restricted lane")
    ap.add_argument("--max-missed", type=int, default=5)
    ap.add_argument("--name", default=None)
    a = ap.parse_args()

    frame = grab_frame(a.source, a.at_sec)
    if frame is None:
        sys.exit(f"Could not read a frame from {a.source}")
    H, W = frame.shape[:2]
    scale = min(1.0, 1400 / W, 820 / H)
    restricted = {int(x) for x in a.restricted.split(",") if x.strip()}
    lanes: list[list[tuple[float, float]]] = []
    current: list[tuple[float, float]] = []

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            current.append((x / scale, y / scale))
        elif event == cv2.EVENT_RBUTTONDOWN and current:
            current.pop()

    win = "Draw lanes"
    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(win, on_mouse)
    while True:
        view = cv2.resize(frame, (int(W * scale), int(H * scale)))
        overlay = view.copy()
        for i, pts in enumerate(lanes):
            poly = (np.array(pts) * scale).astype(np.int32)
            cv2.fillPoly(overlay, [poly], PALETTE[i % len(PALETTE)])
        cv2.addWeighted(overlay, 0.3, view, 0.7, 0, view)
        for i, pts in enumerate(lanes):
            poly = (np.array(pts) * scale).astype(np.int32)
            cv2.polylines(view, [poly], True, (255, 255, 255), 2)
            cx, cy = poly.mean(axis=0).astype(int)
            rule = "LTV only" if i + 1 in restricted else "all"
            cv2.putText(view, f"Lane {i + 1} ({rule})", (cx - 50, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        if current:
            pts = (np.array(current) * scale).astype(np.int32)
            cv2.polylines(view, [pts], False, (0, 255, 255), 2)
            for p in pts:
                cv2.circle(view, tuple(int(v) for v in p), 4, (0, 255, 255), -1)
        cv2.rectangle(view, (0, 0), (view.shape[1], 28), (0, 0, 0), -1)
        cv2.putText(view, f"Drawing lane {len(lanes) + 1}: {HELP}", (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.imshow(win, view)
        k = cv2.waitKey(30) & 0xFF
        if k in (ord("n"), 13):
            if len(current) >= 3:
                lanes.append(current.copy())
                current.clear()
            else:
                print("A lane needs at least 3 points.")
        elif k == ord("u") and current:
            current.pop()
        elif k == ord("d") and lanes:
            lanes.pop()
        elif k == ord("s"):
            if len(current) >= 3:
                lanes.append(current.copy())
            if not lanes:
                print("Nothing to save.")
                continue
            break
        elif k in (ord("q"), 27):
            cv2.destroyAllWindows()
            sys.exit("Quit without saving.")
    cv2.destroyAllWindows()

    layout = LaneLayout(
        lanes=[Lane(i + 1, np.array(pts).round().astype(np.int32), {"LTV"} if i + 1 in restricted else set(CLASSES))
               for i, pts in enumerate(lanes)],
        frame_size=(W, H), grace_seconds=a.grace, max_missed_frames=a.max_missed,
        name=a.name or Path(a.source).stem,
    )
    layout.save(a.out)
    preview = frame.copy()
    for lane in layout.lanes:
        cv2.polylines(preview, [lane.polygon], True, (0, 255, 255), 3)
        x, y = layout.label_points()[lane.id]  # visible part of the lane, clamped to the image
        org = (min(max(x - 50, 5), W - 120), min(max(y - 15, 30), H - 10))
        cv2.putText(preview, f"Lane {lane.id}", org, cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
    cv2.imwrite(str(a.out.with_name(a.out.stem + "_preview.jpg")), preview)
    print(f"Saved {len(layout.lanes)} lanes to {a.out} (preview: {a.out.stem}_preview.jpg)")


if __name__ == "__main__":
    main()
