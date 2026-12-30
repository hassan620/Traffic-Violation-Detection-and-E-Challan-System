"""Video loop: detect -> assign lane -> check rule -> timer -> draw / log / alarm.

Outputs for each video, in <out_root>/<video name>/:
    annotated.mp4         video with lanes, coloured boxes and timers (optional)
    violations.csv        one row per violation event
    snapshots/            annotated frame at the moment each alarm fired
    summary.json          settings, duration, processing speed, counts per lane
    detections.jsonl.gz   raw detections per frame (optional, for fast re-runs)
Only with the optional features (all need tracking):
    wrong_way.csv         vehicles driving against their lane's direction        (wrong_way=True)
    speeds.csv            speed of every measured vehicle                        (speed=True)
    speeding.csv          vehicles over the speed limit                          (speed_limit=...)
    offences.csv          every offence with the plate read and the challan number (plates / challans)
    challans/             printable e-challan pages (HTML)                       (challans=True)
"""
from __future__ import annotations

import csv
import gzip
import json
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2

from .alarm import Alarm
from .classes import CLASSES, CLASS_ID
from .detector import Detection
from .lanes import LaneLayout, rule_text
from .rules import LaneDwellMonitor, TrackDwellMonitor, ViolationEvent
from .tracking import LOW_CONF, TRACKERS, VehicleTracker
from .wrongway import DIRECTION_TEXT, WrongWayMonitor

COLORS = {"allowed": (60, 200, 60), "grace": (0, 210, 255), "violation": (0, 0, 255),  # BGR
          "wrong_way": (255, 0, 255), "speeding": (0, 120, 255)}
CSV_FIELDS = [
    "event_id", "video", "lane", "vehicle_classes", "start_s", "alert_s", "end_s", "duration_s",
    "max_conf", "start_frame", "alert_frame", "end_frame", "snapshot", "track_id",
]
RESULT_FILES = ("annotated.mp4", "annotated_h264.mp4", "violations.csv", "summary.json", "detections.jsonl.gz",
                "wrong_way.csv", "speeds.csv", "speeding.csv", "offences.csv")
WW_FIELDS = ["event_id", "video", "track_id", "vehicle_class", "lane", "lane_direction", "start_s", "alert_s", "end_s",
             "speed_box_heights_per_s", "travel_box_heights", "max_conf", "snapshot"]
SPEED_FIELDS = ["track_id", "class", "lane", "speed_kmh", "max_kmh", "measurements", "speeding"]
SPEEDING_FIELDS = ["event_id", "video", "track_id", "vehicle_class", "lane", "limit_kmh", "speed_kmh", "max_speed_kmh",
                   "start_s", "alert_s", "end_s", "snapshot"]
OFFENCE_FIELDS = ["offence", "event_id", "video", "track_id", "vehicle_class", "lanes", "time_s", "detail", "plate",
                  "plate_confidence", "plate_status", "plate_image", "challan_id", "challan_status", "fine_rs", "owner",
                  "phone", "snapshot"]


@dataclass
class RunResult:
    out_dir: Path
    events: list
    summary: dict


def is_live_source(source) -> bool:
    s = str(source).lower()
    return s.isdigit() or s.startswith(("rtsp://", "rtmp://", "http://", "https://"))


LANE_METHODS = ("area", "point")


def classify_detections(dets, layout: LaneLayout, method: str = "area"):
    """Lane + rule for each detection.

    Returns (items, restricted): items = [(det, lane, allowed)], restricted =
    {lane: [(class, conf)]} for vehicles in a lane their class may not use.
    Tracked vehicles (TrackedDetection, tracking on) are keyed per vehicle instead: {(track id, lane): [...]}.
    method "area": the lane covering most of the box's lower half (LaneLayout.lane_for_box);
    "point": the lane containing the bottom-centre of the box (older rule, kept for comparison).
    """
    items, restricted = [], {}
    for d in dets:
        if method == "point":
            lane = layout.lane_at((d.x1 + d.x2) / 2, d.y2)
        else:
            lane = layout.lane_for_box(d.x1, d.y1, d.x2, d.y2)
        allowed = (lane is None or layout.allowed(lane, d.cls)
                   or layout.in_exempt_zone((d.x1, d.y1, d.x2, d.y2), d.cls))  # e.g. a bus at a bus stop
        items.append((d, lane, allowed))
        if not allowed:
            key = (d.tid, lane) if hasattr(d, "tid") else lane
            restricted.setdefault(key, []).append((d.cls, d.conf))
    return items, restricted


def _label(img, text, org, color, scale, thick, center=False):
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    x, y = org
    if center:
        x -= tw // 2 + 3
    # keep the whole label inside the frame (lanes often run off the image edge)
    x = max(0, min(x, img.shape[1] - tw - 6))
    y = min(max(y, th + base + 2), img.shape[0] - 3)
    cv2.rectangle(img, (x, y - th - base - 4), (x + tw + 6, y + 2), color, -1)
    ink = (0, 0, 0) if sum(color) > 400 else (255, 255, 255)
    cv2.putText(img, text, (x + 3, y - base), cv2.FONT_HERSHEY_SIMPLEX, scale, ink, thick, cv2.LINE_AA)


def draw_frame(frame, layout, items, monitor, grace, n_events, fps_now=None, show_outside=True, lane_method="area",
               wrongway=None, speed=None, plates=None):
    """plates: optional {track id: plate text} shown under the vehicle once read."""
    h, w = frame.shape[:2]
    s = max(0.5, w / 1280)
    thick, scale = max(1, round(2 * s)), 0.55 * s

    overlay = frame.copy()
    for lane in layout.lanes:
        st = monitor.states[lane.id].state
        if st in ("grace", "violation"):
            cv2.fillPoly(overlay, [lane.polygon], COLORS[st])
    cv2.addWeighted(overlay, 0.25, frame, 0.75, 0, frame)
    for lane in layout.lanes:
        cv2.polylines(frame, [lane.polygon], True, (255, 255, 255), thick, cv2.LINE_AA)
    for z in layout.zones:  # exempt zones (e.g. bus stop): blue outline
        cv2.polylines(frame, [z.polygon], True, (255, 160, 0), thick, cv2.LINE_AA)
        _label(frame, z.name, (int(z.polygon[:, 0].min()), int(z.polygon[:, 1].min()) + int(18 * s)), (255, 160, 0),
               scale * 0.8, 1)
    for lane in layout.lanes:  # labels after all outlines so no line crosses a label
        x, y = layout.label_points()[lane.id]
        rule = "" if lane.allowed >= set(CLASSES) else " " + rule_text(lane.allowed)
        _label(frame, f"{lane.label}{rule}", (x, y - int(12 * s)), (255, 255, 255), scale * 0.9, max(1, thick - 1), center=True)
        if wrongway is not None:  # allowed direction of travel
            d = wrongway.direction(lane.id)
            if d:
                ax = wrongway.axis[lane.id] * (1 if d == "coming" else -1)
                c = (min(max(x, int(30 * s)), w - int(30 * s)), y - int(52 * s))  # keep the arrow inside the frame
                a, b = (int(c[0] - ax[0] * 18 * s), int(c[1] - ax[1] * 18 * s)), (int(c[0] + ax[0] * 18 * s), int(c[1] + ax[1] * 18 * s))
                cv2.arrowedLine(frame, a, b, (40, 40, 40), thick + 3, cv2.LINE_AA, tipLength=0.45)
                cv2.arrowedLine(frame, a, b, (255, 255, 255), thick, cv2.LINE_AA, tipLength=0.45)

    for d, lane, allowed in items:
        if lane is None and not show_outside:
            continue  # vehicle in no lane (other carriageway, pavement, parking): not part of the check
        tid = getattr(d, "tid", None)
        if allowed:
            state = "allowed"
        elif tid is not None and hasattr(monitor, "box_state"):
            state = monitor.box_state(tid, lane)  # this vehicle's own timer
        else:
            state = monitor.states[lane].state
        color = COLORS.get(state, COLORS["grace"])
        extra = ""
        if tid is not None and speed is not None:
            v = speed.speed_of(tid)
            if v is not None:
                extra += f" {v:.0f}km/h"
            if speed.is_speeding(tid):
                color = COLORS["speeding"]
        if tid is not None and wrongway is not None and wrongway.is_wrong(tid):
            color, extra = COLORS["wrong_way"], extra + " WRONG WAY"
        p1, p2 = (int(d.x1), int(d.y1)), (int(d.x2), int(d.y2))
        cv2.rectangle(frame, p1, p2, color, thick)
        if lane_method == "point":  # the point that decided the lane
            cv2.circle(frame, (int((d.x1 + d.x2) / 2), int(d.y2)), max(3, thick + 1), color, -1)
        else:  # area rule: the lower half of the box decides the lane
            ym = int(d.y2 - 0.5 * (d.y2 - d.y1))
            cv2.line(frame, (p1[0], ym), (p2[0], ym), color, max(1, thick - 1), cv2.LINE_AA)
        head = f"#{tid} {d.cls}" if tid is not None else f"{d.cls} {d.conf:.2f}"
        _label(frame, head + (f" {layout.lane(lane).label}" if lane else "") + extra, (p1[0], p1[1]), color, scale,
               max(1, thick - 1))
        if plates and tid in plates:
            _label(frame, plates[tid], (p1[0], p2[1] + int(22 * s)), (255, 255, 255), scale * 0.9, max(1, thick - 1))

    lines = []
    for lane_id, st in monitor.states.items():
        if st.state != "clear":
            lines.append((f"Lane {layout.lane(lane_id).label}: {'/'.join(sorted(st.classes))} {st.dwell_s:4.1f}s / {grace:g}s"
                          + ("  VIOLATION" if st.state == "violation" else ""), COLORS[st.state]))
    head = f"Violations: {n_events}"
    if wrongway is not None:
        head += f"   Wrong way: {len(wrongway.events)}"
    if speed is not None and speed.has_limits:
        head += f"   Speeding: {len(speed.events)}"
    head += f"   FPS: {fps_now:.1f}" if fps_now else ""
    y = int(30 * s)
    _label(frame, head, (int(10 * s), y), (40, 40, 40), scale * 1.1, thick)
    for text, color in lines:
        y += int(30 * s)
        _label(frame, text, (int(10 * s), y), color, scale, max(1, thick - 1))
    return frame


def _open_writer(path: Path, fps: float, size):
    # mp4v plays in VLC/most players; the dashboard makes an H.264 copy for browsers
    wr = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    if not wr.isOpened():
        raise RuntimeError(f"cannot open a video writer for {path}")
    return wr


def _event_row(ev: ViolationEvent, video: str) -> dict:
    return {
        "event_id": ev.event_id, "video": video, "lane": ev.lane,
        "vehicle_classes": "+".join(sorted(ev.classes)),
        "start_s": f"{ev.start_s:.2f}", "alert_s": f"{ev.alert_s:.2f}", "end_s": f"{ev.end_s:.2f}",
        "duration_s": f"{ev.duration_s:.2f}", "max_conf": f"{ev.max_conf:.3f}",
        "start_frame": ev.start_frame, "alert_frame": ev.alert_frame, "end_frame": ev.end_frame,
        "snapshot": ev.snapshot, "track_id": "" if ev.track_id is None else ev.track_id,
    }


def run_video(source, layout: LaneLayout, out_root, detector, grace=None, max_missed=None, stride=1,
              save_video=True, show=False, alarm=False, save_detections=False, progress=None,
              max_frames=0, run_name=None, show_outside=True, lane_method="area", tracker=None,
              wrong_way=False, speed=False, speed_limit=None, plates=False, challans=False,
              db_path=None, stabilize=False, stabilize_ref_sec=1.0) -> RunResult:
    """Process one video file, webcam index or stream URL.

    tracker: None (default, tracking-free lane timers) or "bytetrack" / "botsort" / "ocsort": every vehicle gets
    an ID, its class is voted over its frames, a violation is one vehicle's stay, and vehicles are counted.
    Optional features (all off by default, all need a tracker):
      wrong_way    alarm for vehicles driving against their lane's direction (wld/wrongway.py)
      speed        speed of every vehicle from the lane geometry; needs layout.calibration (wld/speed.py)
      speed_limit  km/h (or {class: km/h}): speeding alarms (switches speed on)
      plates       read the number plate of every vehicle that broke a rule (wld/plates.py)
      challans     issue an e-challan + SMS for every offence (wld/challan.py; reads plates too)
    """
    tracker = None if tracker in (None, "", "none") else str(tracker)
    if tracker and tracker not in TRACKERS:
        raise ValueError(f"unknown tracker '{tracker}' (use one of {TRACKERS} or None)")
    speed = bool(speed or speed_limit)
    plates = bool(plates or challans)
    needs = [n for n, on in (("wrong-way detection", wrong_way), ("speed estimation", speed),
                             ("plate reading / e-challans", plates)) if on]
    if needs and not tracker:
        raise ValueError(f"{' and '.join(needs)} need vehicle tracking - choose a tracker, e.g. tracker='botsort'")
    live = is_live_source(source)
    video_name = f"live_{datetime.now():%Y%m%d_%H%M%S}" if live else Path(source).name
    out_dir = Path(out_root) / (run_name or (video_name if live else Path(source).stem))
    (out_dir / "snapshots").mkdir(parents=True, exist_ok=True)
    # re-running into the same folder: remove the previous run's results so they can't be mixed up
    for old in [*(out_dir / "snapshots").glob("*.jpg"),
                *(out_dir / n for n in RESULT_FILES)]:
        try:
            old.unlink(missing_ok=True)
        except PermissionError:  # Windows: the file is open in another program (e.g. a video player)
            raise RuntimeError(f"{old} is open in another program - close it and run again") from None

    cap = cv2.VideoCapture(int(source) if str(source).isdigit() else str(source))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video source: {source}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    fps = fps if 1 < (fps or 0) < 241 else 30.0
    total = 0 if live else int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    layout = layout.scaled(w, h)
    stab = None
    if stabilize and not live:  # moving camera: warp every frame onto the frame the lanes were marked on
        from .stabilize import Stabilizer, reference_frame, to_original
        ref = reference_frame(source, stabilize_ref_sec)
        if ref is None:
            raise RuntimeError(f"cannot read the reference frame at {stabilize_ref_sec} s for stabilization")
        stab = Stabilizer(ref)
    grace = layout.grace_seconds if grace is None else float(grace)
    max_missed = layout.max_missed_frames if max_missed is None else int(max_missed)
    stride = max(1, int(stride))
    Monitor = TrackDwellMonitor if tracker else LaneDwellMonitor
    monitor = Monitor([l.id for l in layout.lanes], grace, max_gap_seconds=max_missed * stride / fps)
    sys_conf = getattr(detector, "conf", None)
    vtrack = VehicleTracker(tracker, conf=sys_conf or 0.5, fps=fps, stride=stride) if tracker else None
    det_conf = min(LOW_CONF, sys_conf or LOW_CONF) if tracker else sys_conf  # trackers also use weak boxes
    gap = max_missed * stride / fps
    ww = WrongWayMonitor(layout, max_gap_seconds=gap) if wrong_way else None
    sp = None
    if speed:
        from .speed import SpeedMonitor
        sp = SpeedMonitor(layout, max_gap_seconds=gap, limit_kmh=speed_limit)
    for old in (out_dir / "challans").glob("*.html") if (out_dir / "challans").exists() else []:
        old.unlink(missing_ok=True)
    desk = None
    if plates:
        from .offences import OffenceDesk
        desk = OffenceDesk(out_dir, video_name, True, challans, OFFENCE_FIELDS,
                           class_of=lambda tid, fb: vtrack.track_class(tid) if tid in vtrack.votes else fb,
                           db_path=db_path)
    ww_log = sp_log = None
    files = []
    if ww:
        files.append(open(out_dir / "wrong_way.csv", "w", newline="", encoding="utf-8"))
        ww_log = csv.DictWriter(files[-1], fieldnames=WW_FIELDS)
        ww_log.writeheader()
    if sp and sp.has_limits:
        files.append(open(out_dir / "speeding.csv", "w", newline="", encoding="utf-8"))
        sp_log = csv.DictWriter(files[-1], fieldnames=SPEEDING_FIELDS)
        sp_log.writeheader()
    lab = lambda lane: layout.lane(lane).label if lane in layout._by_id else str(lane)  # noqa: E731

    def closed_lane(ev):
        log.writerow(_event_row(ev, video_name))
        csv_file.flush()
        if desk and ev.track_id is not None:
            cls = vtrack.track_class(ev.track_id) if ev.track_id in vtrack.votes else "/".join(sorted(ev.classes))
            desk.add("wrong_lane", ev.event_id, ev.track_id, cls, lab(ev.lane), ev.alert_s,
                     f"{cls} in lane {lab(ev.lane)} ({rule_text(layout.lane(ev.lane).allowed)}) for "
                     f"{ev.duration_s:.1f} s", ev.snapshot)

    def closed_ww(ev):
        if ww_log:
            ww_log.writerow(_ww_row(ev, video_name, lab))
            files[0].flush()
        if desk:
            desk.add("wrong_way", ev.event_id, ev.track_id, "/".join(sorted(ev.classes)), lab(ev.lane), ev.alert_s,
                     f"moving {('away from' if ev.expected == 'coming' else 'toward')} the camera in lane "
                     f"{lab(ev.lane)}, where traffic goes {DIRECTION_TEXT.get(ev.expected, '?')}", ev.snapshot)

    def closed_sp(ev):
        if sp_log:
            sp_log.writerow(_speeding_row(ev, video_name, lab))
            files[-1].flush()
        if desk:
            desk.add("speeding", ev.event_id, ev.track_id, "/".join(sorted(ev.classes)), lab(ev.lane), ev.alert_s,
                     f"{ev.max_speed_kmh:.0f} km/h where the limit is {ev.limit_kmh:.0f} km/h", ev.snapshot)

    writer = _open_writer(out_dir / "annotated.mp4", fps / stride, (w, h)) if save_video else None
    cache = gzip.open(out_dir / "detections.jsonl.gz", "wt", encoding="utf-8") if save_detections else None
    if cache:
        cache.write(json.dumps({"video": video_name, "fps": fps, "width": w, "height": h, "stride": stride,
                                "frames": total, "classes": CLASSES, "det_conf": det_conf}) + "\n")
    csv_file = open(out_dir / "violations.csv", "w", newline="", encoding="utf-8")
    log = csv.DictWriter(csv_file, fieldnames=CSV_FIELDS)
    log.writeheader()
    bell = Alarm(enabled=alarm)

    frame_idx, processed, infer_s = -1, 0, 0.0
    t_start = time.monotonic()
    fps_now = None
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame_idx += 1
            if max_frames and frame_idx >= max_frames:
                break
            if frame_idx % stride:
                continue
            t = time.monotonic() - t_start if live else frame_idx / fps
            orig = frame
            if stab is not None:
                frame = stab.update(frame)  # detection works on the steadied view; drawing is on the original

            t0 = time.perf_counter()
            dets = detector(frame, conf=det_conf) if tracker else detector(frame)
            dt = time.perf_counter() - t0
            infer_s += dt
            processed += 1
            if dt > 0:  # smoothed inference FPS for the on-screen readout
                fps_now = 1.0 / dt if fps_now is None else 0.9 * fps_now + 0.1 / dt
            if cache:
                cache.write(json.dumps([frame_idx, [[round(d.x1, 1), round(d.y1, 1), round(d.x2, 1), round(d.y2, 1),
                                                    CLASS_ID[d.cls], round(d.conf, 3)] for d in dets]]) + "\n")

            if vtrack:
                dets = vtrack.update(dets, frame_idx)
            items, restricted = classify_detections(dets, layout, lane_method)
            if vtrack:
                for d, lane, _ in items:
                    vtrack.note_lane(d.tid, lane)
            new_events, closed = monitor.update(t, frame_idx, restricted)
            ww_new, ww_closed = ww.update(t, frame_idx, items) if ww else ([], [])
            sp_new, sp_closed = sp.update(t, frame_idx, items) if sp else ([], [])
            if desk:
                desk.observe(frame, items, t)  # clean views for the plate reader, before drawing on the frame

            annotated = None
            if writer or show or new_events or ww_new or sp_new:
                d_layout, d_items = (to_original(stab, layout, items) if stab is not None else (layout, items))
                annotated = draw_frame(orig if stab is not None else frame, d_layout, d_items, monitor, grace,
                                       len(monitor.events), fps_now,
                                       show_outside=show_outside, lane_method=lane_method, wrongway=ww, speed=sp,
                                       plates=desk.plate_labels if desk else None)
            for ev in new_events:
                snap = out_dir / "snapshots" / f"event_{ev.event_id:03d}_lane{ev.lane}.jpg"
                cv2.imwrite(str(snap), annotated)
                ev.snapshot = f"snapshots/{snap.name}"
                bell.ring()
                who = f" vehicle #{ev.track_id}" if ev.track_id is not None else ""
                print(f"  [VIOLATION #{ev.event_id}] lane {ev.lane} {'/'.join(sorted(ev.classes))}{who} "
                      f"for {ev.alert_s - ev.start_s:.1f}s (t={ev.alert_s:.1f}s)")
            for ev in ww_new:
                snap = out_dir / "snapshots" / f"wrongway_{ev.event_id:03d}_lane{ev.lane}.jpg"
                cv2.imwrite(str(snap), annotated)
                ev.snapshot = f"snapshots/{snap.name}"
                bell.ring()
                print(f"  [WRONG WAY #{ev.event_id}] {'/'.join(sorted(ev.classes))} vehicle #{ev.track_id} in lane "
                      f"{lab(ev.lane)} (t={ev.alert_s:.1f}s)")
            for ev in sp_new:
                snap = out_dir / "snapshots" / f"speeding_{ev.event_id:03d}_vehicle{ev.track_id}.jpg"
                cv2.imwrite(str(snap), annotated)
                ev.snapshot = f"snapshots/{snap.name}"
                bell.ring()
                print(f"  [SPEEDING #{ev.event_id}] vehicle #{ev.track_id} {ev.speed_kmh:.0f} km/h "
                      f"(limit {ev.limit_kmh:.0f}, t={ev.alert_s:.1f}s)")
            for ev in closed:
                closed_lane(ev)
            for ev in ww_closed:
                closed_ww(ev)
            for ev in sp_closed:
                closed_sp(ev)
            if desk:
                desk.process(t)
            if writer:
                writer.write(annotated)
            if show:
                cv2.imshow("Traffic Violation Detection & E-Challan System (q = quit)", annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            if progress:
                progress(frame_idx + 1, total)
    finally:
        for ev in monitor.finish():
            closed_lane(ev)
        for ev in ww.finish() if ww else []:
            closed_ww(ev)
        for ev in sp.finish() if sp else []:
            closed_sp(ev)
        if desk:
            desk.close()
        for f in files:
            f.close()
        if sp:
            with open(out_dir / "speeds.csv", "w", newline="", encoding="utf-8") as f:
                wr = csv.DictWriter(f, fieldnames=SPEED_FIELDS)
                wr.writeheader()
                for r in sp.vehicles():
                    wr.writerow({**r, "lane": lab(r["lane"]) if r["lane"] is not None else ""})
        csv_file.close()
        cap.release()
        if writer:
            writer.release()
        if cache:
            cache.close()
        if show:
            cv2.destroyAllWindows()

    wall = time.monotonic() - t_start
    per_lane = {}
    for ev in monitor.events:
        per_lane[str(ev.lane)] = per_lane.get(str(ev.lane), 0) + 1
    summary = {
        "video": video_name,
        "source": str(source),
        "lanes_config": layout.name,
        "fps": fps,
        "frame_size": [w, h],
        "frames_read": frame_idx + 1,
        "frames_processed": processed,
        "duration_s": round(wall if live else (frame_idx + 1) / fps, 2),
        "stride": stride,
        "grace_seconds": grace,
        "max_missed_frames": max_missed,
        "lane_method": lane_method,
        "avg_inference_ms": round(1000 * infer_s / max(processed, 1), 2),
        "inference_fps": round(processed / infer_s, 2) if infer_s else None,
        "end_to_end_fps": round(processed / wall, 2) if wall else None,
        "violations": len(monitor.events),
        "violations_per_lane": per_lane,
        # longest time a vehicle of a not-allowed class stayed in each lane (also below the grace period)
        "longest_restricted_stay": {
            layout.lane(lane).label: {"seconds": round(d, 2), "classes": sorted(c), "from_s": round(t0, 2)}
            for lane, (d, c, t0) in sorted(monitor.longest.items())},
        "finished": datetime.now().isoformat(timespec="seconds"),
    }
    if vtrack:
        summary["tracker"] = tracker
        summary["vehicle_counts"] = vtrack.counts()
        summary["vehicle_counts_per_lane"] = {layout.lane(l).label: c for l, c in vtrack.lane_counts().items()}
    if ww:
        summary["wrong_way"] = len(ww.events)
        summary["lane_directions"] = {lab(l): v for l, v in ww.directions().items()}
    if sp:
        v = sp.vehicles()
        speeds = [r["speed_kmh"] for r in v]
        summary["speed"] = {
            "calibration": dict(layout.calibration), "vehicles_measured": len(v),
            "median_kmh": round(float(sorted(speeds)[len(speeds) // 2]), 1) if speeds else None,
            "per_lane_median_kmh": {lab(l): round(float(sorted(x)[len(x) // 2]), 1) for l in sorted({r["lane"] for r in v
                                    if r["lane"] is not None}) for x in [[r["speed_kmh"] for r in v if r["lane"] == l]]},
            "limit_kmh": sp.limits or None,
            "lane_limits_kmh": {lab(l): v for l, v in sorted(sp.lane_limits.items())} or None,
            "speeding": len(sp.events)}
    if desk:
        summary["offences"] = desk.summary()
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return RunResult(out_dir, monitor.events, summary)


def _ww_row(ev, video: str, lab) -> dict:
    return {"event_id": ev.event_id, "video": video, "track_id": ev.track_id, "vehicle_class": "+".join(sorted(ev.classes)),
            "lane": lab(ev.lane), "lane_direction": ev.expected, "start_s": f"{ev.start_s:.2f}",
            "alert_s": f"{ev.alert_s:.2f}", "end_s": f"{ev.end_s:.2f}", "speed_box_heights_per_s": f"{ev.speed:.2f}",
            "travel_box_heights": f"{ev.travel:.2f}", "max_conf": f"{ev.max_conf:.3f}", "snapshot": ev.snapshot}


def _speeding_row(ev, video: str, lab) -> dict:
    return {"event_id": ev.event_id, "video": video, "track_id": ev.track_id, "vehicle_class": "+".join(sorted(ev.classes)),
            "lane": lab(ev.lane), "limit_kmh": f"{ev.limit_kmh:.0f}", "speed_kmh": f"{ev.speed_kmh:.1f}",
            "max_speed_kmh": f"{ev.max_speed_kmh:.1f}", "start_s": f"{ev.start_s:.2f}", "alert_s": f"{ev.alert_s:.2f}",
            "end_s": f"{ev.end_s:.2f}", "snapshot": ev.snapshot}


def read_detection_cache(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        meta = json.loads(f.readline())
        frames = []
        for line in f:
            idx, dets = json.loads(line)
            frames.append((idx, [Detection(x1, y1, x2, y2, CLASSES[c], conf) for x1, y1, x2, y2, c, conf in dets]))
    return meta, frames


def replay_frames(frames, layout: LaneLayout, fps: float, stride: int = 1, grace=None, max_missed=None,
                  min_conf=0.0, lane_method="area", tracker=None, vote=True, keep=None):
    """Run the lane rules on a list of (frame index, [Detection]) - cached YOLO boxes or ground-truth boxes.

    tracker None: tracking-free lane timers on boxes >= min_conf.
    tracker "bytetrack"/...: boxes go through that tracker first (min_conf = the tracker's high threshold).
    tracker "given": the boxes already carry vehicle ids (TrackedDetection, e.g. annotated ground truth).
    keep: optional function(det) -> bool to drop boxes first (e.g. inside a dataset's unlabelled regions).
    Returns (events, vehicle_tracker or None).
    """
    grace = layout.grace_seconds if grace is None else float(grace)
    max_missed = layout.max_missed_frames if max_missed is None else int(max_missed)
    Monitor = TrackDwellMonitor if tracker else LaneDwellMonitor
    monitor = Monitor([l.id for l in layout.lanes], grace, max_gap_seconds=max_missed * stride / fps)
    vtrack = VehicleTracker(tracker, conf=min_conf, fps=fps, stride=stride, vote=vote) \
        if tracker and tracker != "given" else None
    for idx, dets in frames:
        if keep is not None:
            dets = [d for d in dets if keep(d)]
        if vtrack:
            dets = vtrack.update([d for d in dets if d.conf >= LOW_CONF], idx)
        elif tracker != "given":
            dets = [d for d in dets if d.conf >= min_conf]
        _, restricted = classify_detections(dets, layout, lane_method)
        monitor.update(idx / fps, idx, restricted)
    monitor.finish()
    return monitor.events, vtrack


def replay_detections(cache_path, layout: LaneLayout, grace=None, max_missed=None, min_conf=0.0, lane_method="area",
                      tracker=None, vote=True, keep=None):
    """Re-run only the lane rules on cached detections (no video, no model).

    Used by the grace-period ablation and the system evaluation: detection runs once, rules run many times.
    Returns (events, meta).
    """
    meta, frames = read_detection_cache(cache_path)
    layout = layout.scaled(meta["width"], meta["height"])
    events, vtrack = replay_frames(frames, layout, meta["fps"], meta["stride"], grace, max_missed, min_conf,
                                   lane_method, tracker, vote, keep)
    last = frames[-1][0] if frames else 0
    meta["duration_s"] = (last + 1) / meta["fps"]
    if vtrack:
        meta["vehicle_counts"] = vtrack.counts()
    return events, meta


def event_rows(events, video) -> list[dict]:
    return [_event_row(ev, video) for ev in events]


def ffmpeg_exe() -> str | None:
    """ffmpeg on the PATH, else the copy bundled with the imageio-ffmpeg package (Windows has no ffmpeg by default)."""
    import shutil

    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def h264_copy(src: Path) -> Path | None:
    """Browser-playable H.264 copy of a video (OpenCV writes mp4v, which browsers don't play)."""
    import subprocess

    exe = ffmpeg_exe()
    if not exe:
        return None
    dst = src.with_name(src.stem + "_h264.mp4")
    cmd = [exe, "-y", "-loglevel", "error", "-i", str(src), "-c:v", "libx264",
           "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(dst)]
    try:
        return dst if subprocess.run(cmd).returncode == 0 and dst.exists() else None
    except OSError:
        return None
