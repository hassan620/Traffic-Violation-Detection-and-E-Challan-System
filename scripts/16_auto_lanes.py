#!/usr/bin/env python3
"""Step 16 - find the lanes of a camera view automatically (no clicking).

Watches the traffic, finds the road's vanishing point from the vehicles' paths,
clusters where vehicles drive into lanes (or uses painted lane markings when
there is too little traffic), numbers lanes from the kerb and applies the rule
"first --open-lanes lanes open to all, the rest LTV only". See wld/autolanes.py.

    python scripts/16_auto_lanes.py --source data/raw/test_videos/MVI_40191.mp4
    python scripts/16_auto_lanes.py --source data/raw/test_videos            # every video in the folder
    python scripts/16_auto_lanes.py --source clip.mp4 --driving-side left     # Pakistan (left-hand traffic)
    python scripts/16_auto_lanes.py --source clip.mp4 --direction going       # one way: traffic going away
    python scripts/16_auto_lanes.py --source clip.mp4 --direction both        # lanes for both directions
Writes configs/auto/<video>.json (+ _preview.jpg). Use it with step 11:
    python scripts/11_detect_violations.py --source <video> --lanes configs/auto/<video>.json --grace 3
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tqdm import tqdm  # noqa: E402

from wld.autolanes import auto_lanes, save_result  # noqa: E402
from wld.dataio import list_videos  # noqa: E402
from wld.detector import VehicleDetector  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", type=Path, required=True, help="video file or folder of videos")
    default_w = ROOT / "models/best.pt"
    ap.add_argument("--weights", default=str(default_w) if default_w.exists() else "yolov8s.pt")
    ap.add_argument("--conf", type=float, default=0.4)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default=None)
    ap.add_argument("--driving-side", choices=["right", "left"], default="right",
                    help="right = China/UA-DETRAC, left = Pakistan; lane 1 is the kerb (slow) lane")
    ap.add_argument("--open-lanes", type=int, default=2, help="kerb-side lanes open to all classes")
    ap.add_argument("--direction", choices=["coming", "going", "both"], default="coming",
                    help="one way (lanes L1.. only for traffic coming toward / going away from the camera, the other "
                         "side of the road is ignored) or both directions (C1.., G1..)")
    ap.add_argument("--max-seconds", type=float, default=120, help="watch at most this much of each video")
    ap.add_argument("--stride", type=int, default=2, help="look at every Nth frame while watching")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "configs/auto")
    a = ap.parse_args()

    videos = list_videos(a.source)
    if not videos:
        sys.exit(f"No videos at {a.source}")
    det = VehicleDetector(a.weights, conf=a.conf, imgsz=a.imgsz, device=a.device)
    for v in videos:
        print(f"\n> {v.name}")
        bar = tqdm(unit="frame", leave=False)

        def progress(n, total):
            bar.total = total
            bar.n = n
            bar.refresh()

        try:
            res = auto_lanes(v, det, a.driving_side, a.open_lanes, max_seconds=a.max_seconds, stride=a.stride,
                             progress=progress, direction=a.direction)
        except ValueError as e:
            bar.close()
            print(f"  could not find lanes: {e}")
            continue
        bar.close()
        res.meta["weights"] = a.weights
        out = a.out_dir / f"{v.stem}.json"
        preview = save_result(res, out)
        m = res.meta
        print(f"  lanes from {m['lanes_from']}, {m['moving_vehicles_used']} moving vehicles, VP {m['vanishing_point']}")
        if m["confidence"] != "high":
            print("  LOW CONFIDENCE: check the preview; if wrong, use 'Manual lane marking' in the GUI (lane_gui.py)")
        for d, g in m["directions"].items():
            print(f"  {d:6s}: {g['lanes']} lanes ({g['vehicles_followed']} vehicles)")
        print("  " + ", ".join(f"{l['name']}={l['rule']}" for l in m["lanes"]))
        if m.get("suggested_grace_s"):
            print(f"  vehicles stay ~{m['typical_lane_time_s']['median']} s in a lane area -> suggested --grace {m['suggested_grace_s']}")
        print(f"  saved {out} and {preview.name}")


if __name__ == "__main__":
    main()
