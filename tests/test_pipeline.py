#!/usr/bin/env python3
"""Self-test of the lane rules, video engine, replay and metrics.

Needs no dataset and no model download: a fake detector "sees" vehicles in a
synthetic video. Run it after installing to check everything works:

    python tests/test_pipeline.py
"""
from __future__ import annotations

import csv
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from wld.detector import Detection  # noqa: E402
from wld.engine import replay_detections, run_video  # noqa: E402
from wld.lanes import LaneLayout  # noqa: E402
from wld.metrics import box_iou, evaluate_detections, match_events  # noqa: E402
from wld.rules import LaneDwellMonitor  # noqa: E402

FPS = 10


class FakeDetector:
    """Scenario (example lanes, 1920x1080, 10 fps, 25 s):
    - LTV in lane 5 the whole time            -> allowed, never an alarm
    - HTV in lane 3 from 2 s to 16 s (14 s)   -> violation at ~12 s
    - Bike in lane 4 from 18 s to 21 s (3 s)  -> overtaking, no alarm with 10 s grace
    - a 3-frame detection gap for the HTV      -> must NOT reset its timer
    """

    def __init__(self):
        self.frame = -1

    def __call__(self, frame):
        self.frame += 1
        t = self.frame / FPS
        dets = [Detection(1450, 800, 1600, 950, "LTV", 0.9)]
        if 2 <= t < 16 and not (6.0 <= t < 6.3):
            dets.append(Detection(880, 700, 1060, 900, "HTV", 0.8))
        if 18 <= t < 21:
            dets.append(Detection(1180, 850, 1260, 960, "Bike", 0.7))
        return dets


def make_video(path: Path, seconds=25):
    wr = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (1920, 1080))
    for i in range(seconds * FPS):
        img = np.full((1080, 1920, 3), 90, np.uint8)
        cv2.putText(img, f"frame {i}", (50, 80), cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 3)
        wr.write(img)
    wr.release()


def test_rules():
    m = LaneDwellMonitor([3], grace_seconds=10, max_gap_seconds=0.5)
    alerts = []
    for f in range(0, 150):
        new, _ = m.update(f / FPS, f, {3: [("HTV", 0.9)]} if f < 120 else {})
        alerts += new
    assert len(alerts) == 1 and abs(alerts[0].alert_s - 10.0) < 1e-6, alerts
    assert m.states[3].state == "clear"
    # grace 0 = instant flagging
    m0 = LaneDwellMonitor([3], 0, 0.5)
    assert len(m0.update(0.0, 0, {3: [("Bike", 0.5)]})[0]) == 1
    print("rules ............ OK")


def test_engine(tmp: Path):
    layout = LaneLayout.load(ROOT / "configs/lanes_example.json")
    video = tmp / "synthetic.mp4"
    make_video(video)
    res = run_video(video, layout, tmp / "out", FakeDetector(), grace=10, save_video=True, save_detections=True)
    rows = list(csv.DictReader(open(res.out_dir / "violations.csv", encoding="utf-8")))
    assert len(rows) == 1, rows
    r = rows[0]
    assert r["lane"] == "3" and r["vehicle_classes"] == "HTV", r
    assert abs(float(r["alert_s"]) - 12.0) < 0.2 and abs(float(r["end_s"]) - 15.9) < 0.2, r
    assert (res.out_dir / r["snapshot"]).exists() and (res.out_dir / "annotated.mp4").stat().st_size > 0
    print("engine ........... OK  (1 violation, lane 3, HTV, alert at %ss)" % r["alert_s"])

    cache = res.out_dir / "detections.jsonl.gz"
    for grace, expected in ((0, 2), (2, 2), (10, 1), (15, 0)):
        events, meta = replay_detections(cache, layout, grace=grace)
        assert len(events) == expected, (grace, len(events))
    print("replay/ablation .. OK  (grace 0/2/10/15 s -> 2/2/1/0 alarms)")


def test_metrics():
    a = np.array([[0, 0, 10, 10]], float)
    assert abs(box_iou(a, np.array([[5, 0, 15, 10]], float))[0, 0] - 1 / 3) < 1e-6
    gt = {"img": (np.array([0, 1]), np.array([[0, 0, 10, 10], [20, 20, 40, 40]], float))}
    pred = {"img": (np.array([0, 1]), np.array([0.9, 0.8]), np.array([[0, 0, 10, 10], [20, 20, 40, 40]], float))}
    m = evaluate_detections(gt, pred, 3)
    assert m["mAP50"] > 0.99 and m["precision"] == 1.0, m
    p = [{"video": "v", "lane": 3, "start_s": 2, "end_s": 15}]
    g = [{"video": "v", "lane": 3, "start_s": 2.5, "end_s": 16}, {"video": "v", "lane": 4, "start_s": 0, "end_s": 20}]
    matches, fp, fn = match_events(p, g)
    assert matches == [(0, 0)] and fp == [] and fn == [1]
    print("metrics .......... OK")


def test_lane_area():
    """A vehicle belongs to the lane covering most of the lower half of its box, not the lane under one point."""
    from wld.lanes import Lane
    # two lanes split by a slanted line (perspective): x = 500 at the top (y=0) -> x = 400 at the bottom (y=400)
    left = Lane(1, np.array([[0, 0], [500, 0], [400, 399], [0, 399]], np.int32), {"Bike", "LTV", "HTV"})
    right = Lane(2, np.array([[500, 0], [999, 0], [999, 399], [400, 399]], np.int32), {"LTV"})
    lay = LaneLayout([left, right], (1000, 400))
    # bus box x 300..520, y 200..399: bottom-centre (410, 399) lies just inside lane 2, but most of the box's lower
    # half is in lane 1 -> the old point rule says lane 2, the area rule lane 1
    assert lay.lane_at(410, 399) == 2
    cover = lay.lane_coverage(300, 200, 520, 399)
    assert cover[1] > 0.5 > cover[2], cover
    assert lay.lane_for_box(300, 200, 520, 399) == 1
    # a box only touching the lanes with a small part (parked car mostly outside) -> no lane
    lay2 = LaneLayout([right], (1000, 400))
    assert lay2.lane_for_box(300, 200, 520, 399) is None
    print("lane area ........ OK  (bus assigned to the lane holding most of it)")


def test_exempt_zone():
    """A bus standing in an exempt zone (bus stop) inside an LTV-only lane is not restricted; a bus outside it is."""
    from wld.engine import classify_detections
    from wld.lanes import ExemptZone, Lane
    lane = Lane(1, np.array([[0, 0], [400, 0], [400, 399], [0, 399]], np.int32), {"LTV"})
    zone = ExemptZone("bus stop", np.array([[0, 200], [400, 200], [400, 399], [0, 399]], np.int32), {"HTV"})
    lay = LaneLayout([lane], (400, 400), zones=[zone])
    _, r_in = classify_detections([Detection(100, 250, 200, 390, "HTV", 0.9)], lay)
    _, r_out = classify_detections([Detection(100, 20, 200, 120, "HTV", 0.9)], lay)
    _, r_car = classify_detections([Detection(100, 250, 200, 390, "Bike", 0.9)], lay)
    assert r_in == {} and 1 in r_out and 1 in r_car   # HTV exempt only in the zone; a Bike is still flagged
    print("exempt zone ...... OK  (HTV allowed at the bus stop, still flagged elsewhere)")


def test_split():
    """Public data: whole sequences go to one split (no frames of one sequence in train AND val/test)."""
    import importlib.util
    import random
    spec = importlib.util.spec_from_file_location("build", ROOT / "scripts/07_build_dataset.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    rows = [{"group": f"MVI_{g}", "image": f"images/MVI_{g}_img{i:05d}.jpg"} for g in range(30) for i in range(60)]
    rows += [{"group": f"mio{i}", "image": f"images/mio{i}.jpg"} for i in range(500)]
    parts = m.split_by_group(rows, [0.8, 0.1, 0.1], random.Random(1))
    seen = {k: {r["group"] for r in parts[k]} for k in parts}
    assert not (seen["train"] & seen["val"]) and not (seen["train"] & seen["test"]) and not (seen["val"] & seen["test"])
    assert all(len(parts[k]) > 0 for k in parts)
    print(f"split by group ... OK  (train/val/test = {len(parts['train'])}/{len(parts['val'])}/{len(parts['test'])}, no shared sequence)")


if __name__ == "__main__":
    test_exempt_zone()
    test_split()
    test_rules()
    test_lane_area()
    test_metrics()
    with tempfile.TemporaryDirectory() as d:
        test_engine(Path(d))
    print("\nAll self-tests passed.")
