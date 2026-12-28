"""Shared helpers for the evaluation scripts (17_evaluate_tracking.py, 18_evaluate_system.py).

Detection runs once per video / image sequence at the trackers' low confidence (0.1) and is cached; every
variant (tracking-free at 0.4, ByteTrack, BoT-SORT, OC-SORT, any grace period) is then replayed from the cache
in seconds. Boxes >= 0.4 after NMS at 0.1 are the same boxes NMS at 0.4 gives, so the tracking-free replay
equals a normal run of the system.
"""
from __future__ import annotations

import gzip
import json
import time
from pathlib import Path

import cv2

from .classes import CLASS_ID, CLASSES
from .metrics import match_events, prf
from .tracking import LOW_CONF


def _frames(source):
    """Yield (index, BGR frame) from a video file or a folder of img*.jpg (UA-DETRAC)."""
    src = Path(source)
    if src.is_dir():
        for i, p in enumerate(sorted(src.glob("img*.jpg"))):
            yield i, cv2.imread(str(p))
        return
    cap = cv2.VideoCapture(str(src))
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        yield i, frame
        i += 1
    cap.release()


def source_info(source) -> tuple[float, int, int, int]:
    """(fps, frames, width, height). UA-DETRAC image folders are 25 fps."""
    src = Path(source)
    if src.is_dir():
        imgs = sorted(src.glob("img*.jpg"))
        h, w = cv2.imread(str(imgs[0])).shape[:2]
        return 25.0, len(imgs), w, h
    cap = cv2.VideoCapture(str(src))
    info = (cap.get(cv2.CAP_PROP_FPS) or 25.0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
            int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    cap.release()
    return info


def cached_detections(source, detector, cache_path: Path, progress=None) -> Path:
    """Run the detector over every frame at LOW_CONF and save the boxes (engine cache format). Reuses the cache."""
    cache_path = Path(cache_path)
    if cache_path.exists():
        return cache_path
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    fps, total, w, h = source_info(source)
    tmp = cache_path.with_suffix(".tmp")
    t0, n = time.perf_counter(), 0
    with gzip.open(tmp, "wt", encoding="utf-8") as f:
        f.write(json.dumps({"video": Path(source).name, "fps": fps, "width": w, "height": h, "stride": 1,
                            "frames": total, "classes": CLASSES, "det_conf": LOW_CONF,
                            "weights": str(getattr(detector, "weights", "")), "imgsz": detector.imgsz}) + "\n")
        for idx, frame in _frames(source):
            dets = detector(frame, conf=LOW_CONF)
            f.write(json.dumps([idx, [[round(d.x1, 1), round(d.y1, 1), round(d.x2, 1), round(d.y2, 1),
                                       CLASS_ID[d.cls], round(d.conf, 3)] for d in dets]]) + "\n")
            n += 1
            if progress:
                progress(n, total)
    tmp.replace(cache_path)
    (cache_path.with_suffix(".time.json")).write_text(json.dumps(
        {"frames": n, "seconds": round(time.perf_counter() - t0, 2)}), encoding="utf-8")
    return cache_path


def event_dicts(events, video: str) -> list[dict]:
    return [{"video": video, "lane": e.lane, "start_s": e.start_s, "alert_s": e.alert_s, "end_s": e.end_s,
             "classes": "+".join(sorted(e.classes)), "track_id": e.track_id} for e in events]


def score_events(pred: list[dict], gt: list[dict], minutes: float, grace_of: dict, tolerance: float = 1.0) -> dict:
    """Event-level precision / recall / F1, false alarms per 10 minutes and alarm delay.

    grace_of: video -> grace period; delay = alarm time - (true start + grace), i.e. 0 = on time.
    """
    matches, fp, fn = match_events(pred, gt, tolerance)
    delays = [pred[i]["alert_s"] - (gt[j]["start_s"] + grace_of[pred[i]["video"]]) for i, j in matches]
    res = {"alarms": len(pred), "true_violations": len(gt), "TP": len(matches), "FP": len(fp), "FN": len(fn),
           **prf(len(matches), len(fp), len(fn)),
           "false_alarms_per_10min": round(len(fp) / (minutes / 10), 2) if minutes else None,
           "mean_delay_s": round(sum(delays) / len(delays), 2) if delays else None}
    return res, matches, fp, fn
