#!/usr/bin/env python3
"""Step 13 - ablation study: how the grace period changes alarms.

Runs the detector ONCE per test video (detections are cached), then replays
only the lane rules for each grace value and scores them against the same
ground truth as step 12. Shows the trade-off: a short grace period raises
false alarms on overtaking vehicles, a long one misses real violations.

    python scripts/13_grace_ablation.py --videos data/test_videos --gt data/ground_truth.csv --graces 0 5 10 15
Outputs: reports/ablation/{ablation.csv, ablation.md, ablation.png}
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from wld.dataio import list_videos  # noqa: E402
from wld.engine import event_rows, replay_detections, run_video  # noqa: E402
from wld.lanes import LaneLayout  # noqa: E402

_spec = importlib.util.spec_from_file_location("evalviol", ROOT / "scripts/12_evaluate_violations.py")
evalviol = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(evalviol)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--videos", type=Path, default=ROOT / "data/test_videos")
    ap.add_argument("--gt", type=Path, default=ROOT / "data/ground_truth.csv")
    ap.add_argument("--weights", default=str(ROOT / "models/best.pt"))
    ap.add_argument("--lanes", type=Path, default=ROOT / "configs/lanes.json")
    ap.add_argument("--graces", nargs="+", type=float, default=[0, 5, 10, 15])
    ap.add_argument("--policy-grace", type=float, default=10.0)
    ap.add_argument("--tolerance", type=float, default=2.0)
    ap.add_argument("--conf", type=float, default=0.5)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default=None)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--cache", type=Path, default=ROOT / "outputs/ablation_cache")
    ap.add_argument("--out", type=Path, default=ROOT / "reports/ablation")
    a = ap.parse_args()

    layout = LaneLayout.load(a.lanes)
    _, gt_real = evalviol.load_gt(a.gt, a.policy_grace)
    videos = list_videos(a.videos)
    if not videos:
        sys.exit(f"No videos in {a.videos}")

    detector = None
    caches = {}
    for v in videos:
        cache = a.cache / v.stem / "detections.jsonl.gz"
        if not cache.exists():
            if detector is None:
                from wld.detector import VehicleDetector

                detector = VehicleDetector(a.weights, conf=a.conf, imgsz=a.imgsz, device=a.device)
            print(f"detecting {v.name} (once) ...")
            run_video(v, layout, a.cache, detector, stride=a.stride, save_video=False, save_detections=True)
        caches[v.stem] = cache

    rows = []
    for g in a.graces:
        pred, durations = [], {}
        for name, cache in caches.items():
            events, meta = replay_detections(cache, layout, grace=g)
            durations[name] = meta["duration_s"]
            for r in event_rows(events, name):
                pred.append(r)
        res, *_ = evalviol.score(pred, gt_real, durations, a.tolerance)
        rows.append({"grace_s": g, **{k: res[k] for k in ("alarms", "TP", "FP", "FN", "precision", "recall", "f1", "false_alarms_per_10min")}})

    a.out.mkdir(parents=True, exist_ok=True)
    with open(a.out / "ablation.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    md = ["| Grace (s) | Alarms | TP | FP | FN | Precision | Recall | F1 | False alarms / 10 min |", "|---" * 9 + "|"]
    md += [f"| {r['grace_s']:g} | {r['alarms']} | {r['TP']} | {r['FP']} | {r['FN']} | {r['precision']:.3f} | "
           f"{r['recall']:.3f} | {r['f1']:.3f} | {r['false_alarms_per_10min']} |" for r in rows]
    (a.out / "ablation.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    gs = [r["grace_s"] for r in rows]
    fig, ax1 = plt.subplots(figsize=(6, 3.6))
    for key in ("precision", "recall", "f1"):
        ax1.plot(gs, [r[key] for r in rows], marker="o", label=key.capitalize())
    ax1.set_xlabel("Grace period (s)")
    ax1.set_ylim(0, 1.05)
    ax1.set_ylabel("Score")
    ax2 = ax1.twinx()
    ax2.bar(gs, [r["false_alarms_per_10min"] or 0 for r in rows], width=1.2, alpha=0.2, color="red", label="False alarms / 10 min")
    ax2.set_ylabel("False alarms / 10 min")
    fig.legend(loc="lower right", fontsize=8)
    ax1.set_title(f"Effect of grace period (policy: {a.policy_grace:g} s)")
    fig.tight_layout()
    fig.savefig(a.out / "ablation.png", dpi=150)
    print(f"Saved to {a.out}")


if __name__ == "__main__":
    main()
