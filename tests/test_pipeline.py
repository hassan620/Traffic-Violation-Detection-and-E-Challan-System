#!/usr/bin/env python3
"""Self-test of the lane rules, video engine, replay, metrics, tracking, tracking metrics, wrong-way detection,
speed estimation, plate reading, e-challans and the SMS helpers.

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


def test_tracking():
    """Tracking on: two HTVs one after another in a restricted lane are two violations (one merged event without
    tracking), each with its own vehicle id; a car misdetected as HTV in a few frames stays an LTV (class vote)."""
    from wld.engine import replay_frames
    from wld.tracking import VehicleTracker

    layout = LaneLayout.load(ROOT / "configs/lanes_example.json")
    frames = []
    for f in range(0, 130):  # 10 fps: HTV A near the camera 0-6 s, HTV B further up the lane 6.1-12 s (no gap)
        box = (880, 700, 1060, 900) if f < 61 else (960, 480, 1040, 560)
        frames.append((f, [Detection(*box, "HTV", 0.8)] if f < 121 else []))
    free, _ = replay_frames(frames, layout, FPS, grace=4, max_missed=5, min_conf=0.4)
    tracked, vt = replay_frames(frames, layout, FPS, grace=4, max_missed=5, min_conf=0.4, tracker="bytetrack")
    assert len(free) == 1 and len(tracked) == 2, (free, tracked)
    assert tracked[0].track_id != tracked[1].track_id and all(e.lane == 3 for e in tracked)
    assert vt.counts()["HTV"] == 2, vt.counts()

    vt = VehicleTracker("bytetrack", conf=0.4, fps=FPS)
    for f in range(40):  # an LTV that the detector calls HTV in 5 of 40 frames
        cls = "HTV" if f % 8 == 3 else "LTV"
        out = vt.update([Detection(1450, 800 - 2 * f, 1600, 950 - 2 * f, cls, 0.7)], f)
    assert len({t.tid for t in out}) == 1 and out[0].cls == "LTV" and vt.counts()["LTV"] == 1
    print("tracking ......... OK  (2 HTVs in a row -> 2 violations with ids, class vote keeps the car an LTV)")


def test_mot_metrics():
    """CLEAR-MOT / IDF1 on cases with known answers."""
    from wld.mot import evaluate_mot

    box = lambda x: (x, 0, x + 10, 10)  # noqa: E731
    gt = {f: [(1, box(0))] for f in range(10)}
    r = evaluate_mot(gt, {f: [(1 if f < 5 else 2, box(0))] for f in range(10)})  # id switch half way
    assert r["ID_switches"] == 1 and abs(r["MOTA"] - 0.9) < 1e-9 and abs(r["IDF1"] - 0.5) < 1e-9, r
    r = evaluate_mot(gt, {f: [(1, box(0))] for f in range(10) if f not in (4, 5)})  # 2 missed frames
    assert r["FN"] == 2 and r["fragments"] == 1 and abs(r["MOTA"] - 0.8) < 1e-9 and abs(r["IDF1"] - 16 / 18) < 1e-9, r
    gt2 = {f: [(1, box(0)), (2, box(30))] for f in range(10)}
    swap = {f: [(1, box(0)), (2, box(30))] if f < 5 else [(2, box(0)), (1, box(30))] for f in range(10)}
    r = evaluate_mot(gt2, swap)
    assert r["ID_switches"] == 2 and abs(r["MOTA"] - 0.9) < 1e-9 and abs(r["IDF1"] - 0.5) < 1e-9, r
    print("MOT metrics ...... OK  (MOTA / IDF1 / ID switches match hand-computed values)")


def test_engine_tracking(tmp: Path):
    """The video engine with tracking on: same single violation as without, now with a vehicle id and counts."""
    class ConfDetector(FakeDetector):
        conf = 0.4

        def __call__(self, frame, conf=None):
            return super().__call__(frame)

    layout = LaneLayout.load(ROOT / "configs/lanes_example.json")
    video = tmp / "synthetic_t.mp4"
    make_video(video)
    res = run_video(video, layout, tmp / "out_t", ConfDetector(), grace=10, save_video=False, tracker="bytetrack")
    rows = list(csv.DictReader(open(res.out_dir / "violations.csv", encoding="utf-8")))
    assert len(rows) == 1 and rows[0]["lane"] == "3" and rows[0]["track_id"] != "", rows
    c = res.summary["vehicle_counts"]
    assert (c["LTV"], c["HTV"], c["Bike"]) == (1, 1, 1), c
    print("engine+tracking .. OK  (1 violation by vehicle #%s; counted %s)" % (rows[0]["track_id"], c))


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


def _tracked(x1, y1, x2, y2, tid, cls="LTV"):
    from wld.tracking import TrackedDetection
    return TrackedDetection(x1, y1, x2, y2, cls, 0.9, tid)


def test_wrong_way():
    """A vehicle moving up a 'coming' lane (away from the camera) is wrong-way; one moving down is not; standing
    still is not; a lane without a direction learns it from the first vehicles."""
    from wld.engine import classify_detections
    from wld.lanes import Lane
    from wld.wrongway import WrongWayMonitor

    lane = Lane(1, np.array([[100, 0], [300, 0], [300, 999], [100, 999]], np.int32), {"Bike", "LTV", "HTV"}, "L1", "coming")
    lay = LaneLayout([lane], (400, 1000))
    mon = WrongWayMonitor(lay)
    for f in range(60):  # 25 fps, 2.4 s; boxes 60 px tall, 8 px per frame = 3.3 box heights per second
        dets = [_tracked(150, 100 + 8 * f, 250, 160 + 8 * f, 1),     # down the image: with the traffic
                _tracked(150, 900 - 8 * f, 250, 960 - 8 * f, 2),     # up the image: WRONG WAY
                _tracked(120, 500 + (f % 2), 220, 560 + (f % 2), 3)]  # standing, 1 px jitter
        items, _ = classify_detections(dets, lay)
        mon.update(f / 25, f, items)
    assert [e.track_id for e in mon.events] == [2], mon.events
    ev = mon.events[0]
    assert ev.expected == "coming" and 0.5 < ev.alert_s < 1.5, ev
    # learning: no direction set, 6 vehicles drive down -> lane learnt as "coming", then an upward one is caught
    lane2 = Lane(1, lane.polygon, lane.allowed, "L1", None)
    mon = WrongWayMonitor(LaneLayout([lane2], (400, 1000)))
    t = 0
    for v in range(6):
        for f in range(40):
            items, _ = classify_detections([_tracked(150, 100 + 15 * f, 250, 160 + 15 * f, 10 + v)], mon.layout)
            mon.update(t / 25, t, items)
            t += 1
    assert mon.direction(1) == "coming" and mon.source[1] == "learned", mon.directions()
    for f in range(40):
        items, _ = classify_detections([_tracked(150, 900 - 10 * f, 250, 960 - 10 * f, 99)], mon.layout)
        mon.update(t / 25, t, items)
        t += 1
    assert [e.track_id for e in mon.events] == [99], mon.events
    print("wrong way ........ OK  (wrong-way vehicle caught at %.2fs; lane direction learnt from 6 vehicles)" % ev.alert_s)


def test_speed():
    """A lane drawn as a plain rectangle 900 px long = 90 m: 10 px per frame at 25 fps = 25 m/s = 90 km/h."""
    from wld.engine import classify_detections
    from wld.lanes import Lane
    from wld.speed import SpeedMonitor, lane_corners

    lane = Lane(1, np.array([[100, 50], [300, 50], [300, 950], [100, 950]], np.int32), {"Bike", "LTV", "HTV"}, "L1")
    c = lane_corners(lane.polygon)
    assert c[0][1] == 950 and c[3][1] == 50, c  # bottom corners first
    lay = LaneLayout([lane], (400, 1000), calibration={"lane_width_m": 3.5, "road_length_m": 90})
    mon = SpeedMonitor(lay, limit_kmh=80)
    for f in range(60):
        items, _ = classify_detections([_tracked(150, 820 - 10 * f, 250, 900 - 10 * f, 1)], lay)
        mon.update(f / 25, f, items)
    mon.finish()
    v = mon.vehicles()[0]
    assert abs(v["speed_kmh"] - 90) < 1.0 and v["speeding"] and len(mon.events) == 1, (v, mon.events)
    # the lane's own limit (100 km/h) wins over the run's limit (80): no speeding at 90 km/h; saved and loaded again
    lane.speed_limit = 100
    with tempfile.TemporaryDirectory() as d:
        lay.save(Path(d) / "lanes.json")
        lay2 = LaneLayout.load(Path(d) / "lanes.json")
    assert lay2.lane(1).speed_limit == 100 and lay2.calibration["road_length_m"] == 90
    mon = SpeedMonitor(lay2, limit_kmh=80)
    for f in range(60):
        items, _ = classify_detections([_tracked(150, 820 - 10 * f, 250, 900 - 10 * f, 1)], lay2)
        mon.update(f / 25, f, items)
    mon.finish()
    assert not mon.events and mon.has_limits, mon.events
    print("speed ............ OK  (%.1f km/h measured for 90 km/h; alarm at limit 80; lane limit 100 overrides it)"
          % v["speed_kmh"])


def test_plates_and_challans(tmp: Path):
    """SMS number format, e-challan database (registered owner vs demo owner), plate reader on a drawn plate."""
    from types import SimpleNamespace

    from wld import challan, sms
    from wld.plates import available, clean, looks_pakistani, pretty

    sms.CONFIG_PATH = tmp / "no_sms_gateway.json"  # never send a real SMS from the self-test
    assert sms.to_e164("0300-1234567") == "+923001234567" and sms.to_e164("923001234567") == "+923001234567"
    assert sms.to_e164("+92 300 1234567") == "+923001234567" and not sms.valid_phone("12")
    assert clean("lea-1234") == "LEA1234" and looks_pakistani("LEA1234") and pretty("LEA1234") == "LEA-1234"
    con = challan.connect(tmp / "test.db")
    challan.register(con, "ABC-123", "Test Owner", "0300-0000000")
    read = SimpleNamespace(text="ABC123", confidence=0.95, status="read")
    c = challan.issue(con, video="v.mp4", run_dir=tmp / "run", offence="wrong_way", vehicle_class="LTV", lanes="L1",
                      video_time_s=3.0, track_id=7, detail="test", plate=read)
    assert c["status"] == "sent" and c["amount"] > 0 and Path(c["html"]).exists(), c
    assert c["delivery"] == "demo"  # no gateway set up in the test: inbox only
    unread = SimpleNamespace(text="", confidence=0.0, status="manual review")
    c2 = challan.issue(con, video="v.mp4", run_dir=tmp / "run", offence="speeding", vehicle_class="HTV", lanes="L2",
                       video_time_s=5.0, track_id=8, detail="test", plate=unread)
    assert c2["status"] == "manual review"
    c2 = challan.resolve(con, c2["id"], "XYZ-9876")  # operator types the plate -> demo owner, inbox only
    assert c2["status"] == "sent" and c2["delivery"] == "demo"
    n = con.execute("SELECT COUNT(*) FROM sms").fetchone()[0]
    assert n == 2, n
    con.close()
    challan.FINES_PATH = tmp / "fines.json"  # fine amounts set in the GUI are used for new challans
    challan.save_fines({"wrong_way": {"Bike": 1, "LTV": 1234, "HTV": 9}})
    con = challan.connect(tmp / "test.db")
    c3 = challan.issue(con, video="v.mp4", run_dir=tmp / "run", offence="wrong_way", vehicle_class="LTV", lanes="L1",
                       video_time_s=9.0, track_id=9, detail="test", plate=read)
    assert c3["amount"] == 1234 and challan.fines_table()["speeding"]["LTV"] == 3000, c3["amount"]
    con.close()
    ok, why = available()
    if ok:
        import cv2 as _cv2
        from wld.plates import PlateReader
        img = np.full((90, 330, 3), 245, np.uint8)
        _cv2.rectangle(img, (2, 2), (327, 87), (0, 0, 0), 3)
        _cv2.putText(img, "LEA 1234", (18, 66), _cv2.FONT_HERSHEY_DUPLEX, 1.9, (10, 10, 10), 4, _cv2.LINE_AA)
        car = np.full((380, 460, 3), 90, np.uint8)
        _cv2.rectangle(car, (40, 60), (420, 360), (40, 40, 160), -1)
        car[250:340, 65:395] = img
        r = PlateReader().read_vehicle([car])
        assert r.text == "LEA1234" and r.status == "read", r
        print("plates/challans .. OK  (plate LEA-1234 read; challan sent to the registered owner; manual review works)")
    else:
        print(f"plates/challans .. OK  (database and SMS; plate reader skipped: {why})")


def test_engine_features(tmp: Path):
    """Video engine with every optional feature on: files are written and the default outputs are unchanged."""
    class ConfDetector(FakeDetector):
        conf = 0.4

        def __call__(self, frame, conf=None):
            return super().__call__(frame)

    from wld import sms
    sms.CONFIG_PATH = tmp / "no_sms_gateway.json"  # never send a real SMS from the self-test
    layout = LaneLayout.load(ROOT / "configs/lanes_example.json")
    layout.calibration = {"lane_width_m": 3.5, "road_length_m": 40}
    video = tmp / "synthetic_f.mp4"
    make_video(video)
    res = run_video(video, layout, tmp / "out_f", ConfDetector(), grace=10, save_video=False, tracker="bytetrack",
                    wrong_way=True, speed=True, speed_limit=50, challans=True, db_path=tmp / "eng.db")
    rows = list(csv.DictReader(open(res.out_dir / "violations.csv", encoding="utf-8")))
    assert len(rows) == 1 and rows[0]["lane"] == "3", rows
    for name in ("wrong_way.csv", "speeds.csv", "speeding.csv", "offences.csv"):
        assert (res.out_dir / name).exists(), name
    off = list(csv.DictReader(open(res.out_dir / "offences.csv", encoding="utf-8")))
    assert len(off) == 1 and off[0]["offence"] == "wrong_lane" and off[0]["challan_id"].startswith("EC-"), off
    s = res.summary
    assert s["wrong_way"] == 0 and "speed" in s and s["offences"]["offences"] == 1, s
    try:
        run_video(video, layout, tmp / "out_x", FakeDetector(), wrong_way=True)
        raise AssertionError("wrong-way without tracking must be refused")
    except ValueError:
        pass
    print("engine+features .. OK  (wrong-way/speed/plates/challans files written; 1 offence -> challan %s)"
          % off[0]["challan_id"])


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
    with tempfile.TemporaryDirectory() as d:  # zones survive saving, loading and scaling to another video size
        lay.save(Path(d) / "lanes.json")
        lay2 = LaneLayout.load(Path(d) / "lanes.json").scaled(800, 800)
    assert lay2.zones[0].allowed == {"HTV"} and lay2.zones[0].polygon.max() == 800, lay2.zones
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


def test_onnx():
    """models/best.onnx (light web version, no PyTorch): boxes in frame pixels, classes in project order."""
    weights = ROOT / "models/best.onnx"
    clip = next((p for d in ("data/samples", "data/raw/test_videos") if (p := ROOT / d / "MVI_39501.mp4").exists()), ROOT / "none")
    if not weights.exists() or not clip.exists():
        print("onnx detector .... skipped (models/best.onnx or data/samples not in this copy)")
        return
    from wld.detector import VehicleDetector
    det = VehicleDetector(weights, conf=0.4, imgsz=640)
    assert dict(det.model.names) == {0: "Bike", 1: "LTV", 2: "HTV"}, det.model.names
    cap = cv2.VideoCapture(str(clip))
    ok, frame = cap.read()
    cap.release()
    dets = det(frame)
    h, w = frame.shape[:2]
    assert ok and len(dets) >= 3 and all(0 <= d.x1 < d.x2 <= w and 0 <= d.y1 < d.y2 <= h and d.conf >= 0.4 for d in dets)
    print(f"onnx detector .... OK  ({len(dets)} vehicles in the first frame of {clip.name}, without PyTorch)")


def test_public_mode():
    """WLD_PUBLIC=1 (ngrok / web link): separate demo database, gateway login never loaded, no real SMS."""
    import os
    import subprocess
    code = ("from wld import challan, sms; cfg = {'provider': 'android', 'android': {'url': 'http://127.0.0.1:9/'}};"
            "print(challan.DB_PATH.name, sms.load_config()['provider'], sms.send('0300-0000000', 'x', cfg)[0])")
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env={**os.environ, "WLD_PUBLIC": "1"},
                         capture_output=True, text=True, encoding="utf-8", check=True).stdout.split()
    assert out == ["echallan_public.db", "demo", "demo"], out
    print("public mode ...... OK  (separate demo database, no real SMS)")


if __name__ == "__main__":
    test_exempt_zone()
    test_split()
    test_onnx()
    test_public_mode()
    test_rules()
    test_lane_area()
    test_metrics()
    test_tracking()
    test_mot_metrics()
    test_wrong_way()
    test_speed()
    with tempfile.TemporaryDirectory() as d:
        test_engine(Path(d))
        test_engine_tracking(Path(d))
        test_plates_and_challans(Path(d))
        test_engine_features(Path(d))
    print("\nAll self-tests passed.")
