"""Multi-object tracking: one ID per vehicle across frames (optional; off by default).

Wraps the trackers that ship with Ultralytics (ByteTrack, BoT-SORT, OC-SORT) so they can be fed with the
project's own detections - live from VehicleDetector or replayed from a detections cache. On top of the
tracker this module adds:

  * class vote   - a vehicle's class is the class with the highest summed confidence over all its frames,
                   so a car that is misdetected as an HTV for a few frames stays an LTV
  * counting     - vehicles per class (tracks seen for at least `min_hits` frames)

How the thresholds are set (same idea as the ByteTrack paper):
  * the detector runs at LOW_CONF (0.1) so weak boxes of partly hidden vehicles can keep a track alive
  * a track starts and is matched first only from boxes >= the system's confidence (0.4 in the GUI), i.e. the
    same boxes the tracking-free system uses
"""
from __future__ import annotations

from collections import namedtuple

import numpy as np

from .classes import CLASSES, CLASS_ID

TrackedDetection = namedtuple("TrackedDetection", "x1 y1 x2 y2 cls conf tid")

TRACKERS = ("bytetrack", "botsort", "ocsort")
LOW_CONF = 0.1          # detector confidence used when tracking (second-stage ByteTrack matches)
TRACK_BUFFER_S = 1.2    # how long a lost track is kept (30 frames at 25 fps = the Ultralytics default)
MIN_HITS = 5            # a track must be seen in this many frames to be counted


class _Boxes:
    """The minimal Results-like object the Ultralytics trackers read (conf, cls, xywh, boolean indexing)."""

    def __init__(self, xywh: np.ndarray, conf: np.ndarray, cls: np.ndarray):
        self.xywh, self.conf, self.cls = xywh, conf, cls

    def __len__(self):
        return len(self.conf)

    def __getitem__(self, idx):
        return _Boxes(self.xywh[idx], self.conf[idx], self.cls[idx])

    @classmethod
    def from_detections(cls, dets) -> "_Boxes":
        if not dets:
            return cls(np.zeros((0, 4), np.float32), np.zeros(0, np.float32), np.zeros(0, np.float32))
        a = np.array([[d.x1, d.y1, d.x2, d.y2, d.conf, CLASS_ID[d.cls]] for d in dets], np.float32)
        xywh = np.stack([(a[:, 0] + a[:, 2]) / 2, (a[:, 1] + a[:, 3]) / 2, a[:, 2] - a[:, 0], a[:, 3] - a[:, 1]], 1)
        return cls(xywh, a[:, 4], a[:, 5])


def make_tracker(kind: str, conf: float, fps: float, stride: int = 1):
    """An Ultralytics tracker with the project's thresholds (see module docstring)."""
    from ultralytics.trackers.track import TRACKER_MAP
    from ultralytics.utils import YAML, IterableSimpleNamespace
    from ultralytics.utils.checks import check_yaml

    if kind not in TRACKERS:
        raise ValueError(f"unknown tracker '{kind}' (use one of {TRACKERS})")
    cfg = dict(YAML.load(check_yaml(f"{kind}.yaml")))
    cfg.update(track_high_thresh=float(conf), new_track_thresh=float(conf), track_low_thresh=LOW_CONF,
               track_buffer=max(1, round(TRACK_BUFFER_S * fps / max(1, stride))))
    if "gmc_method" in cfg:
        cfg["gmc_method"] = "none"  # detections may come from a cache without images; the test cameras are fixed
    if "with_reid" in cfg:
        cfg["with_reid"] = False
    if kind == "ocsort":
        cfg["use_byte"] = True  # use the low-confidence boxes as well, like ByteTrack
    return TRACKER_MAP[kind](args=IterableSimpleNamespace(**cfg))


class VehicleTracker:
    """Detections in, tracked vehicles out (with a stable ID and a voted class)."""

    def __init__(self, kind: str = "bytetrack", conf: float = 0.4, fps: float = 25.0, stride: int = 1,
                 vote: bool = True, min_hits: int = MIN_HITS):
        self.kind, self.conf, self.vote, self.min_hits = kind, float(conf), vote, min_hits
        self.tracker = make_tracker(kind, conf, fps, stride)
        self.votes: dict[int, np.ndarray] = {}   # track id -> summed confidence per class
        self.hits: dict[int, int] = {}           # track id -> frames in which it was matched to a box
        self.first_frame: dict[int, int] = {}
        self.lane_hits: dict[int, dict] = {}     # track id -> {lane id: frames}

    def note_lane(self, tid: int, lane) -> None:
        """Remember which lane a track was in this frame (a vehicle is counted in the lane it used most)."""
        if lane is not None:
            d = self.lane_hits.setdefault(tid, {})
            d[lane] = d.get(lane, 0) + 1

    def update(self, dets, frame_idx: int = 0) -> list:
        """dets: list of Detection (any confidence >= LOW_CONF). Returns a TrackedDetection per active track."""
        boxes = _Boxes.from_detections(dets)
        out = self.tracker.update(boxes)
        tracked = []
        for row in np.asarray(out).reshape(-1, 8):
            x1, y1, x2, y2, tid, score, _, idx = row.tolist()
            tid, det = int(tid), dets[int(idx)]
            v = self.votes.setdefault(tid, np.zeros(len(CLASSES)))
            v[CLASS_ID[det.cls]] += det.conf
            self.hits[tid] = self.hits.get(tid, 0) + 1
            self.first_frame.setdefault(tid, frame_idx)
            cls = CLASSES[int(v.argmax())] if self.vote else det.cls
            # draw / judge the detection box of this frame (the Kalman box lags behind fast vehicles)
            tracked.append(TrackedDetection(det.x1, det.y1, det.x2, det.y2, cls, det.conf, tid))
        return tracked

    def track_class(self, tid: int) -> str:
        return CLASSES[int(self.votes[tid].argmax())]

    def counts(self) -> dict:
        """Vehicles per class (voted class), counting only tracks seen in >= min_hits frames."""
        out = {c: 0 for c in CLASSES}
        for tid, n in self.hits.items():
            if n >= self.min_hits:
                out[self.track_class(tid)] += 1
        out["total"] = sum(out[c] for c in CLASSES)
        return out

    def lane_counts(self) -> dict:
        """{lane id: {class: vehicles}} - each counted track in the lane it was seen in most often."""
        out = {}
        for tid, lanes in self.lane_hits.items():
            if self.hits.get(tid, 0) < self.min_hits or not lanes:
                continue
            lane = max(lanes, key=lanes.get)
            row = out.setdefault(lane, {c: 0 for c in CLASSES})
            row[self.track_class(tid)] += 1
        return dict(sorted(out.items()))
