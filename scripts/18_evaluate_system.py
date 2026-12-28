#!/usr/bin/env python3
"""Step 18 - system evaluation with automatic ground truth (no hand labelling).

For every test video that is a UA-DETRAC sequence with saved lanes (configs/auto/<video>.json):

  1. Ground truth ("oracle"): the same lane rules run on UA-DETRAC's annotated boxes, vehicle ids and types.
     A true violation = one vehicle of a class not allowed in a lane staying there >= the grace period.
  2. Detection runs once over the video (cached at confidence 0.1); every variant is replayed from the cache:
       gt_boxes_no_tracking   annotated boxes + tracking-free lane timers  -> error of the tracking-free logic alone
       yolo_no_tracking       the current system (GUI default: conf 0.4, image size 960)
       yolo_bytetrack         + ByteTrack: one timer per vehicle, class voted over the vehicle's frames
       yolo_bytetrack_novote  ByteTrack without the class vote (ablation)
       yolo_botsort, yolo_ocsort  other trackers
  3. Predicted alarms are matched one-to-one to true violations (same video and lane, overlapping in time
     +- --tolerance seconds). Precision, recall, F1, false alarms per 10 minutes, alarm delay.

Rule sets (--scenarios): the lane rules decide what counts as a violation, and the ground truth is made with the
same rules, so any rule set is a fair test. The saved rules give only a few violations in these short videos, so
two stricter rule sets are added as stress tests:
       configured   the lane rules saved in the GUI for each video
       htv_banned   HTV not allowed in any lane (every bus / truck that drives through is a violation)
       bus_lane     the kerb lane (of each direction) is a bus / truck lane: LTV not allowed there (dense traffic: shows what
                    happens when restricted vehicles follow each other closely)

Boxes inside UA-DETRAC's unlabelled "ignored regions" are dropped from both sides, and so are Bike detections
(UA-DETRAC labels no motorbikes); Bike alarms are listed separately for a manual check.
Results are split into videos whose sequence had frames in the training set ("seen") and held-out videos.

    python scripts/18_evaluate_system.py
    python scripts/18_evaluate_system.py --graces 0.5 1 2 3 4 6 8      # grace-period sweep values
Outputs: reports/system/{metrics.json, variants.csv, per_video.csv, grace_sweep.csv, events.csv, report.md}
(each row has a "scenario" column)
         data/ground_truth_auto.csv  (every restricted stay, in the format of templates/ground_truth_template.csv)
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tqdm import tqdm  # noqa: E402

from wld.detector import Detection, VehicleDetector  # noqa: E402
from wld.detrac import find_xmls, load_sequence  # noqa: E402
from wld.engine import read_detection_cache, replay_frames  # noqa: E402
from wld.evaluation import cached_detections, event_dicts, score_events, source_info  # noqa: E402
from wld.classes import CLASSES  # noqa: E402
from wld.lanes import Lane, LaneLayout  # noqa: E402
from wld.tracking import LOW_CONF, VehicleTracker  # noqa: E402

VARIANTS = [  # name, input, tracker, class vote, label
    ("gt_boxes_no_tracking", "gt", None, True, "Annotated boxes, no tracking"),
    ("yolo_no_tracking", "yolo", None, True, "YOLO, no tracking (current system)"),
    ("yolo_bytetrack", "yolo", "bytetrack", True, "YOLO + ByteTrack + class vote"),
    ("yolo_bytetrack_novote", "yolo", "bytetrack", False, "YOLO + ByteTrack, no class vote"),
    ("yolo_botsort", "yolo", "botsort", True, "YOLO + BoT-SORT + class vote"),
    ("yolo_ocsort", "yolo", "ocsort", True, "YOLO + OC-SORT + class vote"),
]
SWEEP_VARIANTS = [v for v in VARIANTS if v[0] in ("gt_boxes_no_tracking", "yolo_no_tracking", "yolo_bytetrack", "yolo_botsort")]
GUI_DEFAULT_GRACE = 3.0  # lane_gui.py: suggested grace of the video, else 3 s


def training_sequences() -> set:
    p = ROOT / "data/dataset/train.txt"
    if not p.exists():
        return set()
    return set(re.findall(r"(MVI_\d+)", p.read_text(encoding="utf-8")))


def load_videos(a):
    """Every video that is a UA-DETRAC sequence and has a lane config (first match in --lanes-dirs)."""
    xmls = find_xmls(a.detrac)
    seen = training_sequences()
    videos = []
    for folder in a.videos:
        for v in sorted(Path(folder).glob("*.mp4")):
            cfg_path = next((d / f"{v.stem}.json" for d in a.lanes_dirs if (d / f"{v.stem}.json").exists()), None)
            if v.stem not in xmls or cfg_path is None or any(x["name"] == v.stem for x in videos):
                continue
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            fps, n, w, h = source_info(v)
            layout = LaneLayout.load(cfg_path).scaled(w, h)
            grace = a.grace if a.grace is not None else float(cfg.get("auto", {}).get("suggested_grace_s") or GUI_DEFAULT_GRACE)
            gt = load_sequence(xmls[v.stem], n)
            if gt.n_frames != n:
                print(f"WARNING {v.stem}: video has {n} frames, annotations {gt.n_frames}")
            manual = str(cfg.get("auto", {}).get("lanes_from", "")).startswith("manual")
            videos.append(dict(name=v.stem, path=v, fps=fps, frames=n, minutes=n / fps / 60, layout=layout,
                               grace=grace, gt=gt, group="seen" if v.stem in seen else "held-out",
                               weather=gt.weather, lanes="manual" if manual else "automatic"))
    return videos


def groups_of(videos) -> dict:
    """Named subsets of the videos that results are reported for."""
    g = {"all": videos, "seen": [v for v in videos if v["group"] == "seen"],
         "held-out": [v for v in videos if v["group"] == "held-out"]}
    for w in sorted({v["weather"] for v in videos}):
        g[f"held-out {w}"] = [v for v in g["held-out"] if v["weather"] == w]
    return {k: vs for k, vs in g.items() if vs}


SCENARIOS = {
    "configured": "lane rules saved in the GUI",
    "htv_banned": "HTV not allowed in any lane",
    "bus_lane": "kerb lane of each direction bus/truck only (LTV not allowed)",
}


KERB_LANE_IDS = (1, 11)  # lane 1 / L1 / C1, and G1 (kerb lane of the other direction in automatic lane configs)


def scenario_layout(layout: LaneLayout, scenario: str) -> LaneLayout:
    lanes = []
    for l in layout.lanes:
        allowed = set(l.allowed)
        if scenario == "htv_banned":
            allowed = {"Bike", "LTV"}
        elif scenario == "bus_lane":
            allowed = {"HTV"} if l.id in KERB_LANE_IDS else set(CLASSES)
        lanes.append(Lane(l.id, l.polygon, allowed, l.name))
    return LaneLayout(lanes, layout.frame_size, layout.grace_seconds, layout.max_missed_frames, layout.name)


def prepare_inputs(videos, frames_of, conf):
    """Per (variant, video): the boxes the lane rules see. Tracking does not depend on lanes or grace, so it runs
    once here; every scenario / grace replay then only re-runs the lane timers."""
    inputs = {}
    for v in videos:
        gt = v["gt"]
        no_bike = lambda d, gt=gt: d.cls != "Bike" and gt.keep(d)  # noqa: E731
        inputs[("oracle", v["name"])] = ([(i, [d for d in ds if gt.keep(d)]) for i, ds in gt.frame_list()], "given")
        for name, src, tracker, vote, _ in VARIANTS:
            if src == "gt":
                frames = [(i, [Detection(d.x1, d.y1, d.x2, d.y2, d.cls, d.conf) for d in ds if gt.keep(d)])
                          for i, ds in gt.frame_list()]
                inputs[(name, v["name"])] = (frames, None)
                continue
            raw = frames_of[v["name"]]
            if tracker is None:
                inputs[(name, v["name"])] = ([(i, [d for d in ds if d.conf >= conf and no_bike(d)]) for i, ds in raw], None)
                continue
            vt = VehicleTracker(tracker, conf=conf, fps=v["fps"], vote=vote)
            inputs[(name, v["name"])] = ([(i, vt.update([d for d in ds if d.conf >= LOW_CONF and no_bike(d)], i))
                                          for i, ds in raw], "given")
            if name == "yolo_bytetrack":
                v["tracker"] = vt
    return inputs


def replay(v, inputs, name, scenario, grace):
    frames, mode = inputs[(name, v["name"])]
    events, _ = replay_frames(frames, scenario_layout(v["layout"], scenario), v["fps"], 1, grace, None,
                              min_conf=0.0, tracker=mode)
    return event_dicts(events, v["name"])


def evaluate(videos, inputs, scenario, grace_for, tolerance, variants=VARIANTS):
    """Returns ({variant: {"all"/"seen"/"held-out": metrics}}, per-video rows, event rows, true events)."""
    gt_ev = {v["name"]: replay(v, inputs, "oracle", scenario, grace_for(v)) for v in videos}
    out, per_video, rows = {}, [], []
    for var in variants:
        pred = {v["name"]: replay(v, inputs, var[0], scenario, grace_for(v)) for v in videos}
        out[var[0]] = {}
        for group, vs in groups_of(videos).items():
            p = [e for v in vs for e in pred[v["name"]]]
            g = [e for v in vs for e in gt_ev[v["name"]]]
            res, matches, fp, fn = score_events(p, g, sum(v["minutes"] for v in vs),
                                                {v["name"]: grace_for(v) for v in vs}, tolerance)
            out[var[0]][group] = res
            if group == "all":
                base = {"scenario": scenario, "variant": var[0]}
                for i, j in matches:
                    rows.append({**base, "result": "TP", **_ev(p[i], "pred"), **_ev(g[j], "gt")})
                rows += [{**base, "result": "FP", **_ev(p[i], "pred")} for i in fp]
                rows += [{**base, "result": "FN", **_ev(g[j], "gt")} for j in fn]
        for v in videos:
            res, *_ = score_events(pred[v["name"]], gt_ev[v["name"]], v["minutes"], {v["name"]: grace_for(v)}, tolerance)
            per_video.append({"scenario": scenario, "variant": var[0], "video": v["name"], "group": v["group"],
                              "weather": v["weather"], "lanes": v["lanes"], "grace_s": grace_for(v), **res})
    return out, per_video, rows, gt_ev


def _ev(e, side):
    return {"video": e["video"], "lane": e["lane"], f"{side}_start_s": round(e["start_s"], 2),
            f"{side}_alert_s": round(e["alert_s"], 2), f"{side}_end_s": round(e["end_s"], 2),
            f"{side}_class": e["classes"], f"{side}_vehicle_id": e["track_id"]}


def write_csv(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def fmt(x, nd=3):
    return "-" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--videos", type=Path, nargs="+", default=[ROOT / "data/raw/test_videos", ROOT / "data/raw/heldout_videos"])
    ap.add_argument("--lanes-dirs", type=Path, nargs="+", default=[ROOT / "configs/auto", ROOT / "configs/eval_lanes"],
                    help="where lane configs <video>.json are looked up (GUI-saved lanes first)")
    ap.add_argument("--detrac", type=Path, default=ROOT / "data/raw/UA-DETRAC")
    ap.add_argument("--weights", default=str(ROOT / "models/best.pt"))
    ap.add_argument("--conf", type=float, default=0.4, help="system confidence (GUI default 0.4)")
    ap.add_argument("--imgsz", type=int, default=960, help="GUI default 960")
    ap.add_argument("--device", default=None)
    ap.add_argument("--grace", type=float, default=None, help="one grace period for all videos (default: per video, as in the GUI)")
    ap.add_argument("--graces", type=float, nargs="*", default=[0.5, 1, 2, 3, 4, 6, 8])
    ap.add_argument("--scenarios", nargs="+", default=list(SCENARIOS), choices=list(SCENARIOS))
    ap.add_argument("--tolerance", type=float, default=1.0, help="seconds of slack when matching alarms to violations")
    ap.add_argument("--out", type=Path, default=ROOT / "reports/system")
    ap.add_argument("--cache", type=Path, default=ROOT / "reports/cache", help="detections cache (shared with step 17)")
    a = ap.parse_args()

    videos = load_videos(a)
    if not videos:
        sys.exit("No test video with UA-DETRAC annotations and saved lanes found.")
    det = None
    frames_of = {}
    cache_dir = a.cache
    for v in videos:
        v["conf"] = a.conf
        cache = cache_dir / f"{v['name']}_{Path(a.weights).stem}_{a.imgsz}.jsonl.gz"
        if not cache.exists():
            det = det or VehicleDetector(a.weights, conf=a.conf, imgsz=a.imgsz, device=a.device)
            bar = tqdm(desc=f"detect {v['name']}", unit="frame", total=v["frames"])
            cached_detections(v["path"], det, cache, progress=lambda n, t: bar.update(n - bar.n))
            bar.close()
        frames_of[v["name"]] = read_detection_cache(cache)[1]

    print(f"\n{len(videos)} videos, {sum(v['minutes'] for v in videos):.1f} min "
          f"({sum(v['group'] == 'held-out' for v in videos)} held out). Grace per video: "
          + ", ".join(f"{v['name']} {v['grace']:g}s" for v in videos))
    print("Tracking every video once per tracker ...")
    inputs = prepare_inputs(videos, frames_of, a.conf)

    results, per_video, rows, sweep, n_true = {}, [], [], [], {}
    for sc in a.scenarios:
        res, pv, ev_rows, gt_ev = evaluate(videos, inputs, sc, lambda v: v["grace"], a.tolerance)
        results[sc], n_true[sc] = res, {v["name"]: len(gt_ev[v["name"]]) for v in videos}
        per_video += pv
        rows += ev_rows
        for g in a.graces:  # same grace for every video
            r, *_ = evaluate(videos, inputs, sc, lambda v, g=g: g, a.tolerance, SWEEP_VARIANTS)
            for name, groups in r.items():
                sweep.append({"scenario": sc, "grace_s": g, "variant": name, **{k: groups["all"][k] for k in
                              ("true_violations", "alarms", "TP", "FP", "FN", "precision", "recall", "f1",
                               "false_alarms_per_10min", "mean_delay_s")}})

    # Bike alarms (UA-DETRAC labels no motorbikes, so they cannot be scored) - count for a manual look
    bikes = 0
    for v in videos:
        frames = [(i, [d for d in ds if d.conf >= a.conf and d.cls == "Bike" and v["gt"].keep(d)])
                  for i, ds in frames_of[v["name"]]]
        ev, _ = replay_frames(frames, v["layout"], v["fps"], 1, v["grace"], None, min_conf=0.0)
        bikes += len(ev)

    # every restricted stay under the saved rules, in the hand-labelling template's format (usable by step 12)
    auto_gt = ROOT / "data/ground_truth_auto.csv"
    with open(auto_gt, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["video", "lane", "start_s", "end_s", "vehicle_class", "notes"])
        for v in videos:
            for e in replay(v, inputs, "oracle", "configured", 0.0):
                w.writerow([v["name"] + ".mp4", e["lane"], f"{e['start_s']:.2f}", f"{e['end_s']:.2f}", e["classes"],
                            f"auto: UA-DETRAC vehicle id {e['track_id']}"])

    a.out.mkdir(parents=True, exist_ok=True)
    metrics = {"settings": {"weights": a.weights, "conf": a.conf, "imgsz": a.imgsz, "tolerance_s": a.tolerance,
                            "grace_per_video": {v["name"]: v["grace"] for v in videos},
                            "videos": {v["name"]: {"group": v["group"], "weather": v["weather"], "lanes": v["lanes"],
                                                   "minutes": round(v["minutes"], 2)} for v in videos},
                            "minutes": round(sum(v["minutes"] for v in videos), 2),
                            "scenarios": {sc: SCENARIOS[sc] for sc in a.scenarios}},
               "true_violations": n_true, "results": results, "bike_alarms_not_scored": bikes}
    (a.out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    write_csv(a.out / "variants.csv", [{"scenario": sc, "variant": n, "group": g, **m}
                                       for sc, r in results.items() for n, groups in r.items() for g, m in groups.items()])
    write_csv(a.out / "per_video.csv", per_video)
    write_csv(a.out / "grace_sweep.csv", sweep)
    write_csv(a.out / "events.csv", rows)

    label = {v[0]: v[4] for v in VARIANTS}
    lines = ["# System evaluation (automatic ground truth from UA-DETRAC)", "",
             f"{len(videos)} videos ({sum(v['group'] == 'held-out' for v in videos)} held out), "
             f"{metrics['settings']['minutes']} min; lanes: {sum(v['lanes'] == 'manual' for v in videos)} marked by hand, "
             f"{sum(v['lanes'] == 'automatic' for v in videos)} found automatically (not checked). Matching tolerance {a.tolerance:g} s. Grace per video as in the GUI. "
             f"Bike alarms (not scorable, UA-DETRAC has no motorbike labels): {bikes}.", ""]
    for sc in a.scenarios:
        lines += [f"## Rules: {sc} ({SCENARIOS[sc]}) - {sum(n_true[sc].values())} true violations", ""]
        for group in ("all", "seen", "held-out"):
            lines += [f"**{group} videos**", "",
                      "| Variant | Alarms | TP | FP | FN | Precision | Recall | F1 | False alarms / 10 min | Delay (s) |",
                      "|---|---|---|---|---|---|---|---|---|---|"]
            for n, groups in results[sc].items():
                m = groups.get(group)
                if m:
                    lines.append(f"| {label[n]} | {m['alarms']} | {m['TP']} | {m['FP']} | {m['FN']} | {fmt(m['precision'])} | "
                                 f"{fmt(m['recall'])} | {fmt(m['f1'])} | {fmt(m['false_alarms_per_10min'], 2)} | "
                                 f"{fmt(m['mean_delay_s'], 2)} |")
            lines.append("")
        wgroups = [g for g in results[sc]["yolo_bytetrack"] if g.startswith("held-out ")]
        if wgroups:
            lines += ["**held-out videos by weather** (F1, true violations in brackets)", "",
                      "| Weather | Videos | " + " | ".join(label[n] for n in ("gt_boxes_no_tracking", "yolo_no_tracking", "yolo_bytetrack")) + " |",
                      "|---|---|---|---|---|"]
            for g in wgroups:
                n_v = sum(1 for v in videos if v["group"] == "held-out" and v["weather"] == g.split(" ", 1)[1])
                cells = [f"{fmt(results[sc][n][g]['f1'])} ({results[sc][n][g]['true_violations']})"
                         for n in ("gt_boxes_no_tracking", "yolo_no_tracking", "yolo_bytetrack")]
                lines.append(f"| {g.split(' ', 1)[1]} | {n_v} | " + " | ".join(cells) + " |")
            lines.append("")
    (a.out / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"Saved to {a.out} and {auto_gt}")


if __name__ == "__main__":
    main()
