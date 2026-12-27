"""Video loop: detect -> assign lane -> check rule -> timer -> draw / log / alarm.

Outputs for each video, in <out_root>/<video name>/:
    annotated.mp4         video with lanes, coloured boxes and timers (optional)
    violations.csv        one row per violation event
    snapshots/            annotated frame at the moment each alarm fired
    summary.json          settings, duration, processing speed, counts per lane
    detections.jsonl.gz   raw detections per frame (optional, for fast re-runs)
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
from .rules import LaneDwellMonitor, ViolationEvent

COLORS = {"allowed": (60, 200, 60), "grace": (0, 210, 255), "violation": (0, 0, 255)}  # BGR
CSV_FIELDS = [
    "event_id", "video", "lane", "vehicle_classes", "start_s", "alert_s", "end_s", "duration_s",
    "max_conf", "start_frame", "alert_frame", "end_frame", "snapshot",
]
RESULT_FILES = ("annotated.mp4", "annotated_h264.mp4", "violations.csv", "summary.json", "detections.jsonl.gz")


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
    method "area": the lane covering most of the box's lower half (LaneLayout.lane_for_box);
    "point": the lane containing the bottom-centre of the box (older rule, kept for comparison).
    """
    items, restricted = [], {}
    for d in dets:
        if method == "point":
            lane = layout.lane_at((d.x1 + d.x2) / 2, d.y2)
        else:
            lane = layout.lane_for_box(d.x1, d.y1, d.x2, d.y2)
        allowed = lane is None or layout.allowed(lane, d.cls) or layout.in_exempt_zone((d.x1, d.y1, d.x2, d.y2), d.cls)
        items.append((d, lane, allowed))
        if not allowed:
            restricted.setdefault(lane, []).append((d.cls, d.conf))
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


def draw_frame(frame, layout, items, monitor, grace, n_events, fps_now=None, show_outside=True, lane_method="area"):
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
        _label(frame, z.name, (int(z.polygon[:, 0].min()), int(z.polygon[:, 1].min()) + int(18 * s)), (255, 160, 0), scale * 0.8, 1)
    for lane in layout.lanes:  # labels after all outlines so no line crosses a label
        x, y = layout.label_points()[lane.id]
        rule = "" if lane.allowed >= set(CLASSES) else " " + rule_text(lane.allowed)
        _label(frame, f"{lane.label}{rule}", (x, y - int(12 * s)), (255, 255, 255), scale * 0.9, max(1, thick - 1), center=True)

    for d, lane, allowed in items:
        if lane is None and not show_outside:
            continue  # vehicle in no lane (other carriageway, pavement, parking): not part of the check
        state = "allowed" if allowed else monitor.states[lane].state
        color = COLORS.get(state, COLORS["grace"])
        p1, p2 = (int(d.x1), int(d.y1)), (int(d.x2), int(d.y2))
        cv2.rectangle(frame, p1, p2, color, thick)
        if lane_method == "point":  # the point that decided the lane
            cv2.circle(frame, (int((d.x1 + d.x2) / 2), int(d.y2)), max(3, thick + 1), color, -1)
        else:  # area rule: the lower half of the box decides the lane
            ym = int(d.y2 - 0.5 * (d.y2 - d.y1))
            cv2.line(frame, (p1[0], ym), (p2[0], ym), color, max(1, thick - 1), cv2.LINE_AA)
        _label(frame, f"{d.cls} {d.conf:.2f}" + (f" {layout.lane(lane).label}" if lane else ""), (p1[0], p1[1]), color, scale, max(1, thick - 1))

    lines = []
    for lane_id, st in monitor.states.items():
        if st.state != "clear":
            lines.append((f"Lane {layout.lane(lane_id).label}: {'/'.join(sorted(st.classes))} {st.dwell_s:4.1f}s / {grace:g}s"
                          + ("  VIOLATION" if st.state == "violation" else ""), COLORS[st.state]))
    head = f"Violations: {n_events}" + (f"   FPS: {fps_now:.1f}" if fps_now else "")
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
        "snapshot": ev.snapshot,
    }


def run_video(source, layout: LaneLayout, out_root, detector, grace=None, max_missed=None, stride=1,
              save_video=True, show=False, alarm=False, save_detections=False, progress=None,
              max_frames=0, run_name=None, show_outside=True, lane_method="area") -> RunResult:
    """Process one video file, webcam index or stream URL."""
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
    grace = layout.grace_seconds if grace is None else float(grace)
    max_missed = layout.max_missed_frames if max_missed is None else int(max_missed)
    stride = max(1, int(stride))
    monitor = LaneDwellMonitor([l.id for l in layout.lanes], grace, max_gap_seconds=max_missed * stride / fps)

    writer = _open_writer(out_dir / "annotated.mp4", fps / stride, (w, h)) if save_video else None
    cache = gzip.open(out_dir / "detections.jsonl.gz", "wt", encoding="utf-8") if save_detections else None
    if cache:
        cache.write(json.dumps({"video": video_name, "fps": fps, "width": w, "height": h, "stride": stride,
                                "frames": total, "classes": CLASSES}) + "\n")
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

            t0 = time.perf_counter()
            dets = detector(frame)
            dt = time.perf_counter() - t0
            infer_s += dt
            processed += 1
            if dt > 0:  # smoothed inference FPS for the on-screen readout
                fps_now = 1.0 / dt if fps_now is None else 0.9 * fps_now + 0.1 / dt
            if cache:
                cache.write(json.dumps([frame_idx, [[round(d.x1, 1), round(d.y1, 1), round(d.x2, 1), round(d.y2, 1),
                                                    CLASS_ID[d.cls], round(d.conf, 3)] for d in dets]]) + "\n")

            items, restricted = classify_detections(dets, layout, lane_method)
            new_events, closed = monitor.update(t, frame_idx, restricted)

            annotated = None
            if writer or show or new_events:
                annotated = draw_frame(frame, layout, items, monitor, grace, len(monitor.events), fps_now,
                                       show_outside=show_outside, lane_method=lane_method)
            for ev in new_events:
                snap = out_dir / "snapshots" / f"event_{ev.event_id:03d}_lane{ev.lane}.jpg"
                cv2.imwrite(str(snap), annotated)
                ev.snapshot = f"snapshots/{snap.name}"
                bell.ring()
                print(f"  [VIOLATION #{ev.event_id}] lane {ev.lane} {'/'.join(sorted(ev.classes))} "
                      f"for {ev.alert_s - ev.start_s:.1f}s (t={ev.alert_s:.1f}s)")
            for ev in closed:
                log.writerow(_event_row(ev, video_name))
                csv_file.flush()
            if writer:
                writer.write(annotated)
            if show:
                cv2.imshow("Wrong-lane detection (q = quit)", annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            if progress:
                progress(frame_idx + 1, total)
    finally:
        for ev in monitor.finish():
            log.writerow(_event_row(ev, video_name))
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
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return RunResult(out_dir, monitor.events, summary)


def read_detection_cache(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        meta = json.loads(f.readline())
        frames = []
        for line in f:
            idx, dets = json.loads(line)
            frames.append((idx, [Detection(x1, y1, x2, y2, CLASSES[c], conf) for x1, y1, x2, y2, c, conf in dets]))
    return meta, frames


def replay_detections(cache_path, layout: LaneLayout, grace=None, max_missed=None, min_conf=0.0, lane_method="area"):
    """Re-run only the lane rules on cached detections (no video, no model).

    Used by the grace-period ablation: detection runs once, rules run many times.
    Returns (events, meta).
    """
    meta, frames = read_detection_cache(cache_path)
    layout = layout.scaled(meta["width"], meta["height"])
    fps, stride = meta["fps"], meta["stride"]
    grace = layout.grace_seconds if grace is None else float(grace)
    max_missed = layout.max_missed_frames if max_missed is None else int(max_missed)
    monitor = LaneDwellMonitor([l.id for l in layout.lanes], grace, max_gap_seconds=max_missed * stride / fps)
    for idx, dets in frames:
        dets = [d for d in dets if d.conf >= min_conf]
        _, restricted = classify_detections(dets, layout, lane_method)
        monitor.update(idx / fps, idx, restricted)
    monitor.finish()
    last = frames[-1][0] if frames else 0
    meta["duration_s"] = (last + 1) / fps
    return monitor.events, meta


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
