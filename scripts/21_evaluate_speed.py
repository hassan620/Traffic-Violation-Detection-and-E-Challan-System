#!/usr/bin/env python3
"""Step 21 - speed estimation: what can be checked without measured speeds.

UA-DETRAC has no speed ground truth and no road measurements, so two checks are made instead:

  1. Synthetic camera (exact ground truth). A pinhole camera 8 m above a straight road, looking down at 12 degrees,
     1920x1080. Vehicles drive along the lanes at known speeds (30-120 km/h); their boxes are projected into the
     image with pixel noise of 0, 1 and 2 px. The speed module (wld/speed.py) is run on the boxes exactly as in a
     video. Compared with a naive estimate that uses one metres-per-pixel scale for the whole lane.
  2. UA-DETRAC (no units needed). A vehicle's speed hardly changes during the 2-5 s it is in view, so its measured
     speed should stay steady along its path. The coefficient of variation (CV = std / mean of the 1-s speed
     measurements of one vehicle) does not depend on the unknown road length, so it can be compared without any
     calibration: the homography vs. raw pixel speed (which falls as the vehicle drives away from the camera).

    python scripts/21_evaluate_speed.py
Outputs: reports/speed/{synthetic.csv, consistency.csv, metrics.json, report.md}
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import sys
from collections import namedtuple
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from wld.engine import classify_detections, read_detection_cache  # noqa: E402
from wld.lanes import Lane, LaneLayout  # noqa: E402
from wld.speed import BORDER, SpeedMonitor, lane_homography, to_road  # noqa: E402
from wld.tracking import LOW_CONF, VehicleTracker  # noqa: E402
from wld.wrongway import theil_sen  # noqa: E402

Box = namedtuple("Box", "x1 y1 x2 y2 cls conf tid")
W, H = 1920, 1080
F = 1400.0                       # focal length (px)
CAM_H, PITCH = 8.0, np.radians(12)
LANE_W, Y0, Y1 = 3.5, 14.0, 64.0  # lanes from 14 m to 64 m in front of the camera
FPS = 25.0


def project(X, Y, Z=0.0):
    """Road point (X across, Y ahead, Z up; metres) -> image pixel."""
    # camera frame: x right, y down, z forward; camera at (0, 0, CAM_H) pitched down by PITCH
    yc = CAM_H - Z
    zc = Y * np.cos(PITCH) + yc * np.sin(PITCH)
    ydn = -Y * np.sin(PITCH) + yc * np.cos(PITCH)
    return W / 2 + F * X / zc, H / 2 + F * ydn / zc


def synthetic_layout(n_lanes=3):
    lanes = []
    for i in range(n_lanes):
        xl, xr = (i - n_lanes / 2) * LANE_W, (i - n_lanes / 2 + 1) * LANE_W
        poly = [project(xl, Y1), project(xr, Y1), project(xr, Y0), project(xl, Y0)]
        lanes.append(Lane(i + 1, np.round(poly).astype(np.int32), {"Bike", "LTV", "HTV"}, f"L{i + 1}"))
    return LaneLayout(lanes, (W, H), calibration={"lane_width_m": LANE_W, "road_length_m": Y1 - Y0})


def vehicle_box(X, Y, rng, noise, length=4.5, width=1.8, height=1.5):
    """Image box of a car whose front bumper is at road point (X, Y) (driving toward the camera)."""
    pts = [project(X + dx, Y + dy, z) for dx in (-width / 2, width / 2) for dy in (0, length) for z in (0, height)]
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    x1, y1, x2, y2 = min(xs), min(ys), max(xs), project(X, Y)[1]  # bottom edge = front bumper on the road
    if noise:
        x1, y1, x2, y2 = (v + rng.normal(0, noise) for v in (x1, y1, x2, y2))
    return x1, y1, x2, y2


def synthetic(rng):
    layout = synthetic_layout()
    rows = []
    for noise in (0.0, 1.0, 2.0):
        for kmh in (30, 60, 90, 120):
            for lane in (1, 2, 3):
                for direction in ("coming", "going"):
                    mon = SpeedMonitor(layout, max_gap_seconds=0.5)
                    v = kmh / 3.6 * (-1 if direction == "coming" else 1)
                    X = (lane - 1 - 1.5 + 0.5) * LANE_W + rng.uniform(-0.4, 0.4)
                    Y = Y1 - 1 if direction == "coming" else Y0 + 1
                    t, i = 0.0, 0
                    naive, prev = [], None
                    L = layout.lane(lane)
                    m_per_px = (Y1 - Y0) / (L.polygon[:, 1].max() - L.polygon[:, 1].min())  # one scale for the lane
                    while Y0 < Y < Y1:
                        x1, y1, x2, y2 = vehicle_box(X, Y, rng, noise)
                        d = Box(x1, y1, x2, y2, "LTV", 0.9, 1)
                        items, _ = classify_detections([d], layout)
                        mon.update(t, i, items)
                        if prev is not None:
                            naive.append(abs(y2 - prev) * m_per_px * FPS * 3.6)
                        prev = y2
                        t += 1 / FPS
                        i += 1
                        Y += v / FPS
                    mon.finish()
                    veh = mon.vehicles()
                    est = veh[0]["speed_kmh"] if veh else None
                    rows.append({"noise_px": noise, "true_kmh": kmh, "lane": lane, "direction": direction,
                                 "estimated_kmh": est, "error_pct": None if est is None else round(100 * (est - kmh) / kmh, 2),
                                 "naive_kmh": round(float(np.median(naive)), 1) if naive else None,
                                 "naive_error_pct": round(100 * (float(np.median(naive)) - kmh) / kmh, 2) if naive else None,
                                 "naive_near_far_ratio": round(float(np.mean(naive[:5]) / max(np.mean(naive[-5:]), 1e-6)), 2)
                                 if len(naive) > 10 else None})
    return rows


def track_cv(samples, layout, window=1.0):
    """CV of one vehicle's 1-s speed measurements: homography (road metres) vs raw pixels (bottom edge)."""
    t = np.array([s[0] for s in samples])
    out = {}
    for name in ("homography", "pixels"):
        vals = []
        for k in range(len(samples)):
            win = [j for j in range(k + 1) if t[k] - t[j] <= window]
            if t[k] - t[win[0]] < 0.75 * window or len(win) < 5:
                continue
            tt = t[win]
            if name == "homography":
                pos = np.array([to_road(layout["H"][samples[j][3]], samples[j][1], samples[j][2])[1] for j in win])
            else:
                pos = np.array([samples[j][2] for j in win])
            v = theil_sen(tt, pos, 0.25 * window)
            if v is not None:
                vals.append(abs(v))
        vals = np.array(vals[::5])  # every 5th measurement: roughly independent windows
        if len(vals) >= 3 and vals.mean() > 0:
            out[name] = float(vals.std() / vals.mean())
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--videos", type=Path, nargs="+", default=[ROOT / "data/raw/test_videos", ROOT / "data/raw/heldout_videos"])
    ap.add_argument("--lanes-dirs", type=Path, nargs="+", default=[ROOT / "configs/auto", ROOT / "configs/eval_lanes"])
    ap.add_argument("--detrac", type=Path, default=ROOT / "data/raw/UA-DETRAC")
    ap.add_argument("--cache", type=Path, default=ROOT / "reports/cache")
    ap.add_argument("--out", type=Path, default=ROOT / "reports/speed")
    a = ap.parse_args()
    a.grace = None
    a.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)

    syn = synthetic(rng)
    with open(a.out / "synthetic.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(syn[0]))
        w.writeheader()
        w.writerows(syn)
    syn_sum = {}
    for noise in (0.0, 1.0, 2.0):
        r = [x for x in syn if x["noise_px"] == noise and x["error_pct"] is not None]
        syn_sum[f"noise {noise:g} px"] = {
            "vehicles": len(r), "mean_abs_error_pct": round(float(np.mean([abs(x["error_pct"]) for x in r])), 2),
            "max_abs_error_pct": round(float(np.max([abs(x["error_pct"]) for x in r])), 2),
            "naive_mean_abs_error_pct": round(float(np.mean([abs(x["naive_error_pct"]) for x in r])), 2),
            "naive_near_far_ratio": round(float(np.median([x["naive_near_far_ratio"] for x in r])), 2)}
    print("synthetic:", json.dumps(syn_sum, indent=1))

    spec = importlib.util.spec_from_file_location("evalsys", ROOT / "scripts/18_evaluate_system.py")
    evalsys = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(evalsys)
    videos = evalsys.load_videos(a)
    cons = []
    for v in videos:
        lay = v["layout"]
        geo = {"H": {l.id: lane_homography(l.polygon, 3.5, 1.0) for l in lay.lanes}}  # road length 1: units cancel in CV
        gt = v["gt"]
        sources = {"annotated": [(i, [d for d in ds if gt.keep(d)]) for i, ds in gt.frame_list()]}
        cache = a.cache / f"{v['name']}_best_960.jsonl.gz"
        if cache.exists():
            vt = VehicleTracker("botsort", conf=0.4, fps=v["fps"])
            sources["yolo_botsort"] = [(i, vt.update([d for d in ds if d.conf >= LOW_CONF and d.cls != "Bike"
                                                      and gt.keep(d)], i)) for i, ds in read_detection_cache(cache)[1]]
        w_, h_ = lay.frame_size
        for src, frames in sources.items():
            paths = {}
            for idx, dets in frames:
                items, _ = classify_detections(dets, lay)
                for d, lane, _ in items:
                    if lane is None or not (d.x1 > BORDER and d.y1 > BORDER and d.x2 < w_ - BORDER and d.y2 < h_ - BORDER):
                        continue
                    paths.setdefault(d.tid, []).append((idx / v["fps"], (d.x1 + d.x2) / 2, d.y2, lane))
            for tid, s in paths.items():
                if s[-1][0] - s[0][0] < 2.0:
                    continue
                cv = track_cv(s, geo)
                if "homography" in cv and "pixels" in cv:
                    cons.append({"video": v["name"], "group": v["group"], "lanes": v["lanes"], "source": src,
                                 "vehicle": tid, "seconds": round(s[-1][0] - s[0][0], 2),
                                 "cv_homography": round(cv["homography"], 4), "cv_pixels": round(cv["pixels"], 4)})
    with open(a.out / "consistency.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(cons[0]))
        w.writeheader()
        w.writerows(cons)
    cons_sum = {}
    for src in ("annotated", "yolo_botsort"):
        r = [x for x in cons if x["source"] == src]
        if r:
            cons_sum[src] = {"vehicles": len(r),
                             "median_cv_homography": round(float(np.median([x["cv_homography"] for x in r])), 3),
                             "median_cv_pixels": round(float(np.median([x["cv_pixels"] for x in r])), 3),
                             "share_steadier_with_homography": round(float(np.mean([x["cv_homography"] < x["cv_pixels"]
                                                                                     for x in r])), 3)}
    print("consistency:", json.dumps(cons_sum, indent=1))
    metrics = {"synthetic": syn_sum, "consistency": cons_sum,
               "camera": {"height_m": CAM_H, "pitch_deg": float(np.degrees(PITCH)), "focal_px": F,
                          "lanes_from_m": Y0, "lanes_to_m": Y1, "fps": FPS}}
    (a.out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    L = ["# Speed estimation - checks", "", "## Synthetic camera (known speeds 30-120 km/h, 3 lanes, both directions)", "",
         "| Box noise | Vehicles | Mean abs. error (homography) | Max abs. error | Mean abs. error (one m/px scale) | Naive near/far speed ratio |",
         "|---|---|---|---|---|---|"]
    for k, s in syn_sum.items():
        L.append(f"| {k} | {s['vehicles']} | {s['mean_abs_error_pct']} % | {s['max_abs_error_pct']} % | "
                 f"{s['naive_mean_abs_error_pct']} % | {s['naive_near_far_ratio']} |")
    L += ["", "## Steadiness on UA-DETRAC (CV of one vehicle's speed along its path, lower = steadier)", "",
          "| Tracks | Vehicles | Median CV homography | Median CV pixels | Vehicles steadier with homography |", "|---|---|---|---|---|"]
    for k, s in cons_sum.items():
        L.append(f"| {k} | {s['vehicles']} | {s['median_cv_homography']} | {s['median_cv_pixels']} | "
                 f"{100 * s['share_steadier_with_homography']:.0f} % |")
    (a.out / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
