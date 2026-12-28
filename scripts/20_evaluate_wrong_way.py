#!/usr/bin/env python3
"""Step 20 - wrong-way detection: evaluation with automatic ground truth (no hand labelling, no new detection).

UA-DETRAC has no wrong-way drivers, so two tests are made from the same videos:

  forward   the clips as filmed. Every alarm here is a false alarm (unless the annotations themselves show a
            vehicle moving against its lane) -> false alarms per hour of normal traffic.
  reversed  the clips played backwards. Every vehicle that drives along a lane now drives against it -> recall,
            precision and alarm delay. The detector works frame by frame, so the cached detections of the forward
            clip are simply replayed in reverse order (the tracker and the wrong-way logic see a new video).
            Limit: a real wrong-way vehicle shows its front where a legal one shows its back; the method uses
            motion only, so this does not change what it measures.

Ground truth (from the annotations, per lane):
  * a lane's legal direction = the direction most annotated vehicles drive through it in the forward clip
  * a true wrong-way vehicle = an annotated vehicle whose net movement through a lane is at least
    --gt-travel box heights against that lane's direction
Predicted alarms are matched to annotated vehicles by the vehicle's box at the moment of the alarm (IoU >= 0.3).

Thresholds are chosen on the 4 test videos whose sequences had frames in the training set ("seen") and then
fixed; the 15 held-out videos are reported with those values.

    python scripts/20_evaluate_wrong_way.py
Outputs: reports/wrong_way/{metrics.json, variants.csv, per_video.csv, sweep.csv, learning.csv, events.csv, report.md}
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from wld.engine import classify_detections, read_detection_cache  # noqa: E402
from wld.metrics import box_iou  # noqa: E402
from wld.tracking import LOW_CONF, VehicleTracker  # noqa: E402
from wld.wrongway import (BORDER, LEARN_TRAVEL, MIN_SPEED, MIN_TIME_S, MIN_TRAVEL, WINDOW_S,  # noqa: E402
                          WrongWayMonitor, lane_axis)

_spec = importlib.util.spec_from_file_location("evalsys", ROOT / "scripts/18_evaluate_system.py")
evalsys = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(evalsys)

TRACKERS = [("gt_tracks", "Annotated boxes and ids (perfect tracker)"),
            ("yolo_botsort", "YOLO + BoT-SORT"), ("yolo_bytetrack", "YOLO + ByteTrack"), ("yolo_ocsort", "YOLO + OC-SORT")]
ABLATIONS = [  # name, monitor params, label (all on YOLO + BoT-SORT)
    ("full", {}, "Full method (box-height units, Theil-Sen slope, jump check)"),
    ("pixels", {"normalise": False, "min_speed": 8.0, "min_travel": 25.0}, "Pixels instead of box heights"),
    ("no_robust", {"robust": False}, "End-to-end displacement, no jump check"),
]
SWEEP_TRAVEL = [0.5, 1.0, 1.5, 2.0, 3.0]
SWEEP_TIME = [0.5, 1.0, 1.5, 2.0]


def reverse(frames):
    n = max(i for i, _ in frames) + 1 if frames else 0
    return [(n - 1 - i, ds) for i, ds in reversed(frames)]


def usable(d, w, h):
    return d.x1 > BORDER and d.y1 > BORDER and d.x2 < w - BORDER and d.y2 < h - BORDER and d.y2 > d.y1


def lane_paths(gt_frames, layout, fps):
    """Annotated vehicle id -> lane -> [(t, x, y, box height)] (usable samples inside that lane)."""
    w, h = layout.frame_size
    paths = {}
    for idx, dets in gt_frames:
        items, _ = classify_detections(dets, layout)
        for d, lane, _ in items:
            if lane is None or not usable(d, w, h):
                continue
            paths.setdefault(d.tid, {}).setdefault(lane, []).append((idx / fps, (d.x1 + d.x2) / 2, d.y2, d.y2 - d.y1))
    return paths


def net_travel(samples, axis):
    """Net movement along `axis` from the first to the last sample, in box heights."""
    a, b = samples[0], samples[-1]
    hm = float(np.median([s[3] for s in samples]))
    return (np.dot((b[1] - a[1], b[2] - a[2]), axis)) / max(hm, 1.0)


def oracle_directions(paths, layout):
    """Lane id -> (direction, votes for it, all votes) from the annotated vehicles of the forward clip."""
    axes = {l.id: lane_axis(l.polygon) for l in layout.lanes}
    votes = {l.id: [] for l in layout.lanes}
    for lanes in paths.values():
        for lane, s in lanes.items():
            if len(s) >= 3:
                m = net_travel(s, axes[lane])
                if abs(m) >= LEARN_TRAVEL:
                    votes[lane].append(1 if m > 0 else -1)
    out = {}
    for lane, v in votes.items():
        if v:
            sign = 1 if v.count(1) >= v.count(-1) else -1
            out[lane] = ("coming" if sign > 0 else "going", v.count(sign), len(v))
    return out


def true_wrong_way(paths, layout, directions, gt_travel):
    """Annotated vehicles moving against their lane: {vehicle id: (lane, first t in lane, travel)}."""
    axes = {l.id: lane_axis(l.polygon) for l in layout.lanes}
    out = {}
    for vid, lanes in paths.items():
        for lane, s in lanes.items():
            if lane not in directions or len(s) < 3:
                continue
            sign = 1 if directions[lane] == "coming" else -1
            m = -net_travel(s, axes[lane]) * sign
            if m >= gt_travel and (vid not in out or m > out[vid][2]):
                out[vid] = (lane, s[0][0], m)
    return out


def track_inputs(v, frames, tracker, conf):
    """(frame idx, [TrackedDetection]) once per tracker; the wrong-way logic is then replayed many times."""
    gt = v["gt"]
    keep = lambda d: d.cls != "Bike" and gt.keep(d)  # noqa: E731
    vt = VehicleTracker(tracker, conf=conf, fps=v["fps"])
    return [(i, vt.update([d for d in ds if d.conf >= LOW_CONF and keep(d)], i)) for i, ds in frames]


def with_lanes(tracked, layout):
    """Lane of every box, once (the wrong-way logic is replayed many times on the same input)."""
    return [(idx, classify_detections(dets, layout)[0]) for idx, dets in tracked]


def run_monitor(tracked, layout, fps, directions, **params):
    mon = WrongWayMonitor(layout, max_gap_seconds=layout.max_missed_frames / fps, learn=False,
                          directions=directions, **params)
    for idx, items in tracked:
        mon.update(idx / fps, idx, items)
    mon.finish()
    return mon.events


def score(events, gt_frames_by_idx, truth, gt_ids=False):
    """Match alarms to annotated vehicles. Returns (TP, FP, FN, delays, rows)."""
    matched, rows, delays, fp = set(), [], [], 0
    for ev in events:
        vid = ev.track_id if gt_ids else None
        if not gt_ids:
            dets = gt_frames_by_idx.get(ev.alert_frame, [])
            if dets:
                iou = box_iou(np.array([ev.box]), np.array([[d.x1, d.y1, d.x2, d.y2] for d in dets]))[0]
                if iou.max() >= 0.3:
                    vid = dets[int(iou.argmax())].tid
        if vid is not None and vid in truth and vid not in matched:
            matched.add(vid)
            delays.append(ev.alert_s - truth[vid][1])
            rows.append({"result": "TP", "vehicle": vid, "lane": ev.lane, "alert_s": round(ev.alert_s, 2),
                         "delay_s": round(ev.alert_s - truth[vid][1], 2), "travel": round(ev.travel, 2)})
        else:
            fp += 1
            why = "no annotated vehicle there" if vid is None else ("second alarm for the same vehicle" if vid in matched
                                                                     else "vehicle not moving against its lane")
            rows.append({"result": "FP", "vehicle": vid, "lane": ev.lane, "alert_s": round(ev.alert_s, 2), "why": why,
                         "travel": round(ev.travel, 2)})
    fn = [vid for vid in truth if vid not in matched]
    rows += [{"result": "FN", "vehicle": vid, "lane": truth[vid][0], "travel": round(truth[vid][2], 2)} for vid in fn]
    return len(matched), fp, len(fn), delays, rows


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else None
    r = tp / (tp + fn) if tp + fn else None
    f = 2 * p * r / (p + r) if p and r else (0.0 if p is not None and r is not None else None)
    return p, r, f


def summarise(rows):
    tp, fp, fn = (sum(r[k] for r in rows) for k in ("TP", "FP", "FN"))
    fp_unl = sum(r["FP_unlabelled"] for r in rows)
    fwd_fa = sum(r["forward_FA"] for r in rows)
    hours = sum(r["minutes"] for r in rows) / 60
    p, rc, f = prf(tp, fp, fn)
    delays = [d for r in rows for d in r["delays"]]
    return {"videos": len(rows), "minutes": round(hours * 60, 2), "true_wrong_way": tp + fn, "alarms": tp + fp,
            "TP": tp, "FP": fp, "FN": fn, "precision": p, "recall": rc, "f1": f,
            "FP_on_unannotated_vehicles": fp_unl,
            "precision_annotated_only": tp / (tp + fp - fp_unl) if tp + fp - fp_unl else None,
            "mean_delay_s": round(float(np.mean(delays)), 2) if delays else None,
            "median_delay_s": round(float(np.median(delays)), 2) if delays else None,
            "forward_false_alarms": fwd_fa, "false_alarms_per_hour": round(fwd_fa / hours, 2) if hours else None,
            "forward_true_wrong_way": sum(r["forward_true"] for r in rows)}


def evaluate_set(videos, data, inp, params):
    """One (input, params) setting over a list of videos -> per-video rows."""
    out = []
    for v in videos:
        d = data[v["name"]]
        fwd = run_monitor(d[inp]["fwd"], v["layout"], v["fps"], d["dirs"], **params)
        rev = run_monitor(d[inp]["rev"], v["layout"], v["fps"], d["dirs"], **params)
        gt_ids = inp == "gt_tracks"
        tp, fp, fn, delays, ev_rows = score(rev, d["gt_rev_idx"], d["truth_rev"], gt_ids)
        ftp, ffp, ffn, _, f_rows = score(fwd, d["gt_fwd_idx"], d["truth_fwd"], gt_ids)
        out.append({"video": v["name"], "group": v["group"], "weather": v["weather"], "lanes": v["lanes"],
                    "minutes": v["minutes"], "TP": tp, "FP": fp, "FN": fn, "delays": delays,
                    "FP_unlabelled": sum(1 for e in ev_rows if e.get("why") == "no annotated vehicle there"),
                    "forward_FA": ffp, "forward_true": len(d["truth_fwd"]), "forward_TP": ftp,
                    "rows": [dict(r, test="reversed") for r in ev_rows] + [dict(r, test="forward") for r in f_rows]})
    return out


def write_csv(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def f3(x):
    return "-" if x is None else f"{x:.3f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--videos", type=Path, nargs="+", default=[ROOT / "data/raw/test_videos", ROOT / "data/raw/heldout_videos"])
    ap.add_argument("--lanes-dirs", type=Path, nargs="+", default=[ROOT / "configs/auto", ROOT / "configs/eval_lanes"])
    ap.add_argument("--detrac", type=Path, default=ROOT / "data/raw/UA-DETRAC")
    ap.add_argument("--weights", default=str(ROOT / "models/best.pt"))
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--conf", type=float, default=0.4)
    ap.add_argument("--gt-travel", type=float, default=1.0, help="box heights against the lane = true wrong-way vehicle")
    ap.add_argument("--cache", type=Path, default=ROOT / "reports/cache")
    ap.add_argument("--out", type=Path, default=ROOT / "reports/wrong_way")
    a = ap.parse_args()
    a.grace = None
    a.out.mkdir(parents=True, exist_ok=True)

    videos = evalsys.load_videos(a)
    data, learning = {}, []
    t0 = time.time()
    for v in videos:
        cache = a.cache / f"{v['name']}_{Path(a.weights).stem}_{a.imgsz}.jsonl.gz"
        if not cache.exists():
            sys.exit(f"{cache} missing - run scripts/18_evaluate_system.py first (it caches the detections).")
        frames = read_detection_cache(cache)[1]
        gt, lay, fps = v["gt"], v["layout"], v["fps"]
        gt_fwd = [(i, [d for d in ds if gt.keep(d)]) for i, ds in gt.frame_list()]
        gt_rev = reverse(gt_fwd)
        paths_fwd, paths_rev = lane_paths(gt_fwd, lay, fps), lane_paths(gt_rev, lay, fps)
        oracle = oracle_directions(paths_fwd, lay)
        dirs = {lane: o[0] for lane, o in oracle.items()}
        d = {"dirs": dirs, "truth_fwd": true_wrong_way(paths_fwd, lay, dirs, a.gt_travel),
             "truth_rev": true_wrong_way(paths_rev, lay, dirs, a.gt_travel),
             "gt_fwd_idx": dict(gt_fwd), "gt_rev_idx": dict(gt_rev),
             "gt_tracks": {"fwd": with_lanes(gt_fwd, lay), "rev": with_lanes(gt_rev, lay)}}
        for name, _ in TRACKERS[1:]:
            kind = name.split("_", 1)[1]
            d[name] = {"fwd": with_lanes(track_inputs(v, frames, kind, a.conf), lay),
                       "rev": with_lanes(track_inputs(v, reverse(frames), kind, a.conf), lay)}
        data[v["name"]] = d
        # direction of each lane: lane config vs. annotations vs. learnt online from YOLO + BoT-SORT
        mon = WrongWayMonitor(lay, max_gap_seconds=lay.max_missed_frames / fps, learn=True,
                              directions={l.id: None for l in lay.lanes})
        for idx, items in d["yolo_botsort"]["fwd"]:
            mon.update(idx / fps, idx, items)
        for l in lay.lanes:
            o = oracle.get(l.id)
            learned = mon.direction(l.id)
            learning.append({"video": v["name"], "group": v["group"], "lane": l.label, "lanes": v["lanes"],
                             "annotated_direction": o[0] if o else None,
                             "annotated_agreement": f"{o[1]}/{o[2]}" if o else None,
                             "config_direction": l.direction, "learned_direction": learned,
                             "learned_after_s": mon.learned_at.get(l.id), "learn_status": mon.source[l.id]})
        print(f"{v['name']}: {len(d['truth_rev'])} vehicles drive against their lane when reversed, "
              f"{len(d['truth_fwd'])} in the forward clip ({time.time() - t0:.0f}s)")

    seen = [v for v in videos if v["group"] == "seen"]
    held = [v for v in videos if v["group"] == "held-out"]

    # 1) choose min travel / min time on the seen videos (YOLO + BoT-SORT): best F1 on reversed clips with no
    #    false alarm in the forward clips; then the same values everywhere
    sweep = []
    for travel in SWEEP_TRAVEL:
        for tmin in SWEEP_TIME:
            p = {"min_travel": travel, "min_time_s": tmin}
            for split, vs in (("seen (tuning)", seen), ("held-out", held)):
                s = summarise(evaluate_set(vs, data, "yolo_botsort", p))
                sweep.append({"split": split, "min_travel": travel, "min_time_s": tmin, **{k: s[k] for k in (
                    "true_wrong_way", "TP", "FP", "FN", "precision", "recall", "f1", "median_delay_s",
                    "forward_false_alarms", "false_alarms_per_hour")}})
    # rule: among settings with no false alarm on the seen forward clips, the most conservative one (largest
    # min travel, then largest min time) whose F1 is within 0.01 of the best - stricter settings protect against
    # false alarms in conditions the 4 seen videos do not show
    tune = [r for r in sweep if r["split"] == "seen (tuning)"]
    ok = [r for r in tune if r["forward_false_alarms"] == 0] or tune
    top = max(r["f1"] or 0 for r in ok)
    best = max((r for r in ok if (r["f1"] or 0) >= top - 0.01), key=lambda r: (r["min_travel"], r["min_time_s"]))
    chosen = {"min_travel": best["min_travel"], "min_time_s": best["min_time_s"]}
    print(f"chosen on the seen videos: min travel {chosen['min_travel']} box heights, min time {chosen['min_time_s']} s"
          f" (code defaults: {MIN_TRAVEL}, {MIN_TIME_S})")

    # 2) trackers and ablations with the chosen values
    results, per_video, ev_rows = {}, [], []
    settings = [(name, label, name, {}) for name, label in TRACKERS] + \
               [(f"ablation_{n}", lab, "yolo_botsort", p) for n, p, lab in ABLATIONS if n != "full"]
    for key, label, inp, extra in settings:
        params = {**chosen, **extra}
        if "min_travel" in extra:  # pixel ablation: its own thresholds
            params = dict(extra)
        rows = evaluate_set(videos, data, inp, params)
        results[key] = {"label": label, "all": summarise(rows), "seen": summarise([r for r in rows if r["group"] == "seen"]),
                        "held-out": summarise([r for r in rows if r["group"] == "held-out"])}
        for w in sorted({v["weather"] for v in held}):
            results[key][f"held-out {w}"] = summarise([r for r in rows if r["group"] == "held-out" and r["weather"] == w])
        for r in rows:
            per_video.append({"setting": key, **{k: r[k] for k in ("video", "group", "weather", "lanes", "TP", "FP", "FN",
                                                                  "forward_FA", "forward_true")},
                              "median_delay_s": round(float(np.median(r["delays"])), 2) if r["delays"] else None})
            if key in ("yolo_botsort", "gt_tracks"):
                ev_rows += [{"setting": key, "video": r["video"], **e} for e in r["rows"]]

    variants = [{"setting": k, "label": v["label"], "group": g, **{m: v[g][m] for m in (
        "videos", "minutes", "true_wrong_way", "alarms", "TP", "FP", "FN", "precision", "recall", "f1",
        "FP_on_unannotated_vehicles", "precision_annotated_only", "mean_delay_s",
        "median_delay_s", "forward_false_alarms", "false_alarms_per_hour", "forward_true_wrong_way")}}
        for k, v in results.items() for g in v if g != "label"]
    write_csv(a.out / "variants.csv", variants)
    write_csv(a.out / "per_video.csv", per_video)
    write_csv(a.out / "sweep.csv", sweep)
    write_csv(a.out / "learning.csv", learning)
    write_csv(a.out / "events.csv", ev_rows)

    # direction learning summary
    rows_l = [r for r in learning if r["annotated_direction"]]
    learned = [r for r in rows_l if r["learned_direction"]]
    correct = [r for r in learned if r["learned_direction"] == r["annotated_direction"]]
    cfg = [r for r in rows_l if r["config_direction"]]
    cfg_ok = [r for r in cfg if r["config_direction"] == r["annotated_direction"]]
    lt = [r["learned_after_s"] for r in learned if r["learned_after_s"] is not None]
    learn_sum = {"lanes_with_traffic": len(rows_l), "learned": len(learned), "learned_correct": len(correct),
                 "median_time_to_learn_s": round(float(np.median(lt)), 1) if lt else None,
                 "lanes_with_config_direction": len(cfg), "config_direction_correct": len(cfg_ok)}
    metrics = {"chosen_thresholds": chosen, "window_s": WINDOW_S, "min_speed_box_heights_per_s": MIN_SPEED,
               "gt_travel": a.gt_travel, "results": results, "direction_learning": learn_sum}
    (a.out / "metrics.json").write_text(json.dumps(metrics, indent=2, default=float), encoding="utf-8")

    # report
    L = ["# Wrong-way detection - evaluation", "",
         f"{len(videos)} UA-DETRAC videos ({len(held)} held out, {sum(v['minutes'] for v in videos):.1f} min), each played "
         "forward (normal traffic: false alarms) and reversed (every moving vehicle drives against its lane: recall).",
         f"Thresholds chosen on the {len(seen)} seen videos: min travel **{chosen['min_travel']}** box heights, "
         f"min time **{chosen['min_time_s']} s** (window {WINDOW_S} s, min speed {MIN_SPEED} box heights/s).", "",
         "| Setting | Group | True wrong-way (reversed) | Precision (annotated only) | Recall | F1 | Median delay (s) | False alarms forward (per hour) |",
         "|---|---|---|---|---|---|---|---|"]
    for k, v in results.items():
        for g in ("held-out", "seen", "all"):
            s = v[g]
            L.append(f"| {v['label']} | {g} | {s['true_wrong_way']} | {f3(s['precision'])} ({f3(s['precision_annotated_only'])}) | {f3(s['recall'])} | {f3(s['f1'])} "
                     f"| {s['median_delay_s']} | {s['forward_false_alarms']} ({s['false_alarms_per_hour']}) |")
    L += ["", f"Direction learning (YOLO + BoT-SORT, forward clips): {learn_sum}", ""]
    (a.out / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    print(f"\nSaved to {a.out} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
