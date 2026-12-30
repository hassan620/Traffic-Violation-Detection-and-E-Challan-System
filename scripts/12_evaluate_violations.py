#!/usr/bin/env python3
"""Step 12 - system-level evaluation: compare detected violations with the
violations you noted by hand on unseen test videos.

Ground truth CSV (copy templates/ground_truth_template.csv): one row for EVERY
time a Bike/HTV entered a restricted lane, with when it entered and left:
    video,lane,start_s,end_s,vehicle_class,notes
Rows that last at least --policy-grace seconds are real violations; shorter
ones are allowed stays (e.g. overtaking), so an alarm on them is a false alarm.

    python scripts/12_evaluate_violations.py --gt data/ground_truth.csv --runs outputs
Outputs: reports/violations/{metrics.json, matches.csv}
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from wld.metrics import match_events, prf  # noqa: E402


def load_gt(path: Path, policy_grace: float):
    rows = list(csv.DictReader(open(path, newline="", encoding="utf-8")))
    for r in rows:
        r["video"] = Path(r["video"]).stem
    real = [r for r in rows if float(r["end_s"]) - float(r["start_s"]) >= policy_grace]
    return rows, real


def score(pred, gt_real, durations: dict, tolerance: float):
    """Returns (metrics, matches, unmatched_pred, unmatched_gt)."""
    matches, fp, fn = match_events(pred, gt_real, tolerance)
    minutes = sum(durations.values()) / 60
    res = {"alarms": len(pred), "true_violations": len(gt_real), "TP": len(matches), "FP": len(fp), "FN": len(fn),
           **prf(len(matches), len(fp), len(fn)),
           "false_alarms_per_10min": round(len(fp) / (minutes / 10), 3) if minutes else None,
           "video_minutes": round(minutes, 2)}
    return res, matches, fp, fn


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gt", type=Path, default=ROOT / "data/ground_truth.csv")
    ap.add_argument("--runs", type=Path, default=ROOT / "outputs", help="folder with per-video results of step 11")
    ap.add_argument("--policy-grace", type=float, default=10.0, help="a stay this long or longer is a real violation")
    ap.add_argument("--tolerance", type=float, default=2.0, help="seconds of slack when matching times")
    ap.add_argument("--out", type=Path, default=ROOT / "reports/violations")
    a = ap.parse_args()

    if not a.gt.exists():
        sys.exit(f"{a.gt} not found - fill in templates/ground_truth_template.csv for your test videos.")
    gt_all, gt_real = load_gt(a.gt, a.policy_grace)
    videos = {r["video"] for r in gt_all}
    pred, durations = [], {}
    for run in sorted(p for p in a.runs.iterdir() if (p / "violations.csv").exists()):
        summary = json.loads((run / "summary.json").read_text(encoding="utf-8")) if (run / "summary.json").exists() else {}
        name = Path(summary.get("video", run.name)).stem
        if name not in videos:
            continue
        durations[name] = float(summary.get("duration_s", 0))
        for r in csv.DictReader(open(run / "violations.csv", newline="", encoding="utf-8")):
            r["video"] = name
            pred.append(r)
    missing = videos - set(durations)
    if missing:
        print(f"WARNING: no results for {sorted(missing)} - run step 11 on them first.")

    res, matches, fp, fn = score(pred, gt_real, durations, a.tolerance)
    res.update(policy_grace=a.policy_grace, tolerance_s=a.tolerance, videos=sorted(durations))
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "metrics.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    with open(a.out / "matches.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["result", "video", "lane", "pred_start_s", "pred_alert_s", "pred_end_s", "gt_start_s", "gt_end_s", "gt_class"])
        for i, j in matches:
            p, g = pred[i], gt_real[j]
            w.writerow(["TP", p["video"], p["lane"], p["start_s"], p["alert_s"], p["end_s"], g["start_s"], g["end_s"], g.get("vehicle_class", "")])
        for i in fp:
            p = pred[i]
            w.writerow(["FP", p["video"], p["lane"], p["start_s"], p["alert_s"], p["end_s"], "", "", ""])
        for j in fn:
            g = gt_real[j]
            w.writerow(["FN", g["video"], g["lane"], "", "", "", g["start_s"], g["end_s"], g.get("vehicle_class", "")])
    print(f"Alarms: {res['alarms']}  real violations: {res['true_violations']}  TP {res['TP']}  FP {res['FP']}  FN {res['FN']}")
    print(f"Precision {res['precision']:.3f}  Recall {res['recall']:.3f}  F1 {res['f1']:.3f}  "
          f"false alarms per 10 min: {res['false_alarms_per_10min']}")
    print(f"Saved to {a.out}")


if __name__ == "__main__":
    main()
