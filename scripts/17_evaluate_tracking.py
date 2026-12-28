#!/usr/bin/env python3
"""Step 17 - tracking, counting and detection accuracy on held-out UA-DETRAC sequences.

Uses the UA-DETRAC sequences that were NOT used for training (the validation sequences in
data/dataset/val.txt: no frame of them was trained on; they were only used to pick the best epoch) and
their annotations (every vehicle's box and id in every frame) as ground truth - nothing is labelled by hand.

For every sequence (as a video in --videos, made with step 15):
  * detection is run once (cached at confidence 0.1, shared with step 18)
  * each tracker (ByteTrack, BoT-SORT, OC-SORT; same thresholds as the system) is run on the cached boxes
  * tracking: MOTA, IDF1, ID switches, mostly tracked / lost (wld/mot.py, IoU >= 0.5)
  * counting in the lanes: vehicles counted by the system (tracks seen in a marked lane in >= 5 frames) vs annotated
    vehicles (seen in a marked lane in >= 5 frames), total and per lane - for sequences with a lane config
    (GUI-saved, else found automatically by step 16). Counting over the whole frame is reported too, but it
    mostly measures what UA-DETRAC leaves unlabelled (parked cars, far-away and cut-off vehicles)
  * detection: AP50 per class and precision / recall at the system confidence (0.4)
Results per sequence, per weather (sunny / cloudy / rainy / night) and overall.

Boxes in UA-DETRAC's ignored (unlabelled) regions and Bike boxes (motorbikes are not labelled) are dropped first.

    python scripts/17_evaluate_tracking.py
Outputs: reports/tracking/{metrics.json, per_sequence.csv, summary.csv, report.md}
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from tqdm import tqdm  # noqa: E402

from wld.classes import CLASS_ID, CLASSES  # noqa: E402
from wld.detector import VehicleDetector  # noqa: E402
from wld.detrac import find_xmls, load_sequence  # noqa: E402
from wld.engine import read_detection_cache  # noqa: E402
from wld.lanes import LaneLayout  # noqa: E402
from wld.evaluation import cached_detections, source_info  # noqa: E402
from wld.metrics import evaluate_detections  # noqa: E402
from wld.mot import evaluate_mot, summarise  # noqa: E402
from wld.tracking import LOW_CONF, MIN_HITS, TRACKERS, VehicleTracker  # noqa: E402

SCORED = ["LTV", "HTV"]  # classes UA-DETRAC labels


def held_out_sequences() -> list:
    p = ROOT / "data/dataset/val.txt"
    if not p.exists():
        sys.exit(f"{p} not found - it lists which sequences were held out from training.")
    return sorted(set(re.findall(r"(MVI_\d+)", p.read_text(encoding="utf-8"))))


def gt_counts(gt, min_hits: int) -> dict:
    frames, cls = {}, gt.vehicles()
    for dets in gt.frames.values():
        for d in dets:
            if gt.keep(d):
                frames[d.tid] = frames.get(d.tid, 0) + 1
    out = {c: 0 for c in SCORED}
    for tid, n in frames.items():
        if n >= min_hits:
            out[cls[tid]] += 1
    out["total"] = sum(out.values())
    return out


def lane_counts_gt(gt, layout, min_hits: int) -> dict:
    """{lane id: annotated vehicles} - a vehicle counts in the lane it was seen in most, if >= min_hits frames in lanes."""
    hits = {}
    for dets in gt.frames.values():
        for d in dets:
            if not gt.keep(d):
                continue
            lane = layout.lane_for_box(d.x1, d.y1, d.x2, d.y2)
            if lane is not None:
                h = hits.setdefault(d.tid, {})
                h[lane] = h.get(lane, 0) + 1
    out = {}
    for h in hits.values():
        if sum(h.values()) >= min_hits:
            lane = max(h, key=h.get)
            out[lane] = out.get(lane, 0) + 1
    return out


def lane_counts_pred(vt) -> dict:
    """Same rule for the tracker's vehicles (tracks seen in lanes in >= min_hits frames)."""
    out = {}
    for tid, h in vt.lane_hits.items():
        if sum(h.values()) >= vt.min_hits:
            lane = max(h, key=h.get)
            out[lane] = out.get(lane, 0) + 1
    return out


def detection_scores(gt, frames, conf: float) -> dict:
    g, p = {}, {}
    for i, dets in frames:
        dets = [d for d in dets if gt.keep(d)]
        p[i] = (np.array([CLASS_ID[d.cls] for d in dets], int), np.array([d.conf for d in dets]),
                np.array([[d.x1, d.y1, d.x2, d.y2] for d in dets]).reshape(-1, 4))
        gd = [d for d in gt.frames.get(i, []) if gt.keep(d)]
        g[i] = (np.array([CLASS_ID[d.cls] for d in gd], int), np.array([[d.x1, d.y1, d.x2, d.y2] for d in gd]).reshape(-1, 4))
    r = evaluate_detections(g, p, len(CLASSES), conf_thr=conf)
    out = {"mAP50": r["mAP50"], "precision": r["precision"], "recall": r["recall"]}
    for c in SCORED:
        out[f"AP50_{c}"] = r["per_class"][CLASS_ID[c]]["AP50"]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--videos", type=Path, nargs="+", default=[ROOT / "data/raw/test_videos", ROOT / "data/raw/heldout_videos"])
    ap.add_argument("--detrac", type=Path, default=ROOT / "data/raw/UA-DETRAC")
    ap.add_argument("--weights", default=str(ROOT / "models/best.pt"))
    ap.add_argument("--conf", type=float, default=0.4, help="system confidence = trackers' high threshold")
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--device", default=None)
    ap.add_argument("--trackers", nargs="+", default=list(TRACKERS), choices=list(TRACKERS))
    ap.add_argument("--cache", type=Path, default=ROOT / "reports/cache")
    ap.add_argument("--lanes-dirs", type=Path, nargs="+", default=[ROOT / "configs/auto", ROOT / "configs/eval_lanes"])
    ap.add_argument("--out", type=Path, default=ROOT / "reports/tracking")
    a = ap.parse_args()

    xmls = find_xmls(a.detrac)
    wanted = held_out_sequences()
    paths = {}
    for folder in a.videos:
        for v in sorted(Path(folder).glob("*.mp4")):
            if v.stem in wanted and v.stem in xmls:
                paths.setdefault(v.stem, v)
    missing = [s for s in wanted if s not in paths]
    if missing:
        print(f"No video for {missing} - make them with: python scripts/15_images_to_video.py "
              f"--src data/raw/UA-DETRAC/DETRAC-Images/<sequence> --out data/raw/heldout_videos")
    if not paths:
        sys.exit("No held-out sequence found.")

    det, rows, per_seq = None, [], {}
    for name, path in tqdm(sorted(paths.items()), desc="sequences"):
        fps, n, w, h = source_info(path)
        cache = a.cache / f"{name}_{Path(a.weights).stem}_{a.imgsz}.jsonl.gz"
        if not cache.exists():
            det = det or VehicleDetector(a.weights, conf=a.conf, imgsz=a.imgsz, device=a.device)
            cached_detections(path, det, cache)
        frames = read_detection_cache(cache)[1]
        gt = load_sequence(xmls[name], n)
        keep = lambda d, gt=gt: d.cls != "Bike" and gt.keep(d)  # noqa: E731
        gt_frames = {i: [(d.tid, (d.x1, d.y1, d.x2, d.y2)) for d in ds if gt.keep(d)] for i, ds in gt.frames.items()}
        counts_gt = gt_counts(gt, MIN_HITS)
        cfg = next((d / f"{name}.json" for d in a.lanes_dirs if (d / f"{name}.json").exists()), None)
        layout = LaneLayout.load(cfg).scaled(w, h) if cfg else None
        lanes_gt = lane_counts_gt(gt, layout, MIN_HITS) if layout else None
        dscore = detection_scores(gt, frames, a.conf)
        base = {"sequence": name, "weather": gt.weather, "camera": gt.camera_state, "frames": n,
                "minutes": round(n / fps / 60, 2), **{f"det_{k}": v for k, v in dscore.items()}}
        per_seq[name] = {"weather": gt.weather, "camera": gt.camera_state, "frames": n, "detection": dscore,
                         "gt_counts": counts_gt, "trackers": {}}
        for kind in a.trackers:
            vt = VehicleTracker(kind, conf=a.conf, fps=fps)
            pred, t0 = {}, time.perf_counter()
            for i, ds in frames:
                tr = vt.update([d for d in ds if d.conf >= LOW_CONF and keep(d)], i)
                pred[i] = [(t.tid, (t.x1, t.y1, t.x2, t.y2)) for t in tr]
                if layout:
                    for t in tr:
                        vt.note_lane(t.tid, layout.lane_for_box(t.x1, t.y1, t.x2, t.y2))
            ms = 1000 * (time.perf_counter() - t0) / max(1, len(frames))
            m = evaluate_mot(gt_frames, pred)
            c = vt.counts()
            row = {**base, "tracker": kind, **{k: m[k] for k in ("MOTA", "IDF1", "ID_switches", "FP", "FN", "TP",
                                                                  "gt_boxes", "pred_boxes", "gt_tracks", "pred_tracks",
                                                                  "mostly_tracked", "mostly_lost", "fragments",
                                                                  "MOTP_iou", "IDP", "IDR")},
                   "tracker_ms_per_frame": round(ms, 2),
                   "count_gt": counts_gt["total"], "count_pred": c["LTV"] + c["HTV"],
                   "count_gt_LTV": counts_gt["LTV"], "count_pred_LTV": c["LTV"],
                   "count_gt_HTV": counts_gt["HTV"], "count_pred_HTV": c["HTV"]}
            row["count_error_pct"] = round(100 * (row["count_pred"] - row["count_gt"]) / max(1, row["count_gt"]), 1)
            if layout:
                lp = lane_counts_pred(vt)
                lanes = sorted(set(lanes_gt) | set(lp))
                row.update(lanes_config=cfg.parent.name, lane_count_gt=sum(lanes_gt.values()), lane_count_pred=sum(lp.values()),
                           lane_count_abs_err_per_lane=sum(abs(lp.get(l, 0) - lanes_gt.get(l, 0)) for l in lanes))
                row["lane_count_error_pct"] = round(100 * (row["lane_count_pred"] - row["lane_count_gt"]) / max(1, row["lane_count_gt"]), 1)
            else:
                row.update(lanes_config="", lane_count_gt=None, lane_count_pred=None, lane_count_abs_err_per_lane=None,
                           lane_count_error_pct=None)
            rows.append(row)
            per_seq[name]["trackers"][kind] = {**m, "counts": c, "tracker_ms_per_frame": round(ms, 2)}

    # summaries: overall and per weather, per tracker (counts added up, then ratios recomputed)
    summary = []
    weathers = ["all"] + sorted({r["weather"] for r in rows})
    for kind in a.trackers:
        for wth in weathers:
            rs = [r for r in rows if r["tracker"] == kind and (wth == "all" or r["weather"] == wth)]
            if not rs:
                continue
            s = summarise([per_seq[r["sequence"]]["trackers"][kind] for r in rs])
            cg, cp = sum(r["count_gt"] for r in rs), sum(r["count_pred"] for r in rs)
            rl = [r for r in rs if r["lane_count_gt"] is not None]
            lg, lpr = sum(r["lane_count_gt"] for r in rl), sum(r["lane_count_pred"] for r in rl)
            lane_err = sum(r["lane_count_abs_err_per_lane"] for r in rl)
            summary.append({"tracker": kind, "weather": wth, "sequences": len(rs), "frames": sum(r["frames"] for r in rs),
                            "MOTA": s["MOTA"], "IDF1": s["IDF1"], "ID_switches": s["ID_switches"],
                            "IDsw_per_100_tracks": round(100 * s["ID_switches"] / max(1, s["gt_tracks"]), 1),
                            "mostly_tracked_pct": round(100 * s["mostly_tracked"] / max(1, s["gt_tracks"]), 1),
                            "mostly_lost_pct": round(100 * s["mostly_lost"] / max(1, s["gt_tracks"]), 1),
                            "FP": s["FP"], "FN": s["FN"], "gt_tracks": s["gt_tracks"],
                            "count_gt": cg, "count_pred": cp,
                            "count_error_pct": round(100 * (cp - cg) / max(1, cg), 1),
                            "mean_abs_count_error_pct": round(float(np.mean([abs(r["count_error_pct"]) for r in rs])), 1),
                            "lane_sequences": len(rl), "lane_count_gt": lg, "lane_count_pred": lpr,
                            "lane_count_error_pct": round(100 * (lpr - lg) / max(1, lg), 1),
                            "lane_count_per_lane_abs_error_pct": round(100 * lane_err / max(1, lg), 1),
                            "det_mAP50": round(float(np.mean([r["det_mAP50"] for r in rs])), 3),
                            "tracker_ms_per_frame": round(float(np.mean([r["tracker_ms_per_frame"] for r in rs])), 2)})

    a.out.mkdir(parents=True, exist_ok=True)
    for path, data in ((a.out / "per_sequence.csv", rows), (a.out / "summary.csv", summary)):
        with open(path, "w", newline="", encoding="utf-8") as f:
            wr = csv.DictWriter(f, fieldnames=list(data[0]))
            wr.writeheader()
            wr.writerows(data)
    (a.out / "metrics.json").write_text(json.dumps(
        {"settings": {"weights": a.weights, "conf": a.conf, "imgsz": a.imgsz, "low_conf": LOW_CONF,
                      "min_hits_for_counting": MIN_HITS, "iou_threshold": 0.5},
         "summary": summary, "sequences": per_seq}, indent=2, default=float), encoding="utf-8")

    f3 = lambda x: f"{x:.3f}"  # noqa: E731
    lines = ["# Tracking, counting and detection on held-out UA-DETRAC sequences", "",
             f"{len(paths)} sequences never used for training, {sum(r['frames'] for r in rows) // len(a.trackers)} frames. "
             "Ground truth = UA-DETRAC annotations (no hand labelling). IoU >= 0.5.", "",
             "| Tracker | Weather | Seq. | MOTA | IDF1 | ID switches (per 100 vehicles) | Mostly tracked | Mostly lost | "
             "Count in lanes: error (counted vs annotated) | Per-lane count error | Whole-frame count error* | Detection mAP50 |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for s in summary:
        lines.append(f"| {s['tracker']} | {s['weather']} | {s['sequences']} | {f3(s['MOTA'])} | {f3(s['IDF1'])} | "
                     f"{s['ID_switches']} ({s['IDsw_per_100_tracks']}) | {s['mostly_tracked_pct']}% | {s['mostly_lost_pct']}% | "
                     f"{s['lane_count_error_pct']:+.1f}% ({s['lane_count_pred']} vs {s['lane_count_gt']}, {s['lane_sequences']} seq.) | "
                     f"{s['lane_count_per_lane_abs_error_pct']}% | {s['count_error_pct']:+.1f}% | {f3(s['det_mAP50'])} |")
    lines += ["", "*Whole frame: includes vehicles UA-DETRAC does not label (parked cars, far away, cut off at the edge), "
              "so it overstates the error; counting in the marked lanes is how the system counts."]
    lines += ["", "## Per sequence (ByteTrack)", "",
              "| Sequence | Weather | Camera | Frames | MOTA | IDF1 | ID sw. | Lanes | In lanes: annotated | Counted | Error | AP50 LTV | AP50 HTV |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if r["tracker"] == "bytetrack":
            lines.append(f"| {r['sequence']} | {r['weather']} | {r['camera']} | {r['frames']} | {f3(r['MOTA'])} | {f3(r['IDF1'])} | "
                         f"{r['ID_switches']} | "
                         f"{('saved in GUI' if r['lanes_config'] == 'auto' else 'automatic (eval)') if r['lanes_config'] else '-'} | "
                         f"{r['lane_count_gt'] if r['lane_count_gt'] is not None else '-'} | "
                         f"{r['lane_count_pred'] if r['lane_count_pred'] is not None else '-'} | "
                         f"{(format(r['lane_count_error_pct'], '+.1f') + '%') if r['lane_count_error_pct'] is not None else '-'} | "
                         f"{f3(r['det_AP50_LTV'])} | {f3(r['det_AP50_HTV'])} |")
    (a.out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nSaved to {a.out}")


if __name__ == "__main__":
    main()
