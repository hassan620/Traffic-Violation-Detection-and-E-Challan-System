"""Vehicle speed from the lane geometry (optional; needs tracking and a one-time calibration).

Calibration (per camera, saved in the lane config as "calibration"):
  lane_width_m   real width of one lane (Pakistan: about 3.5-3.65 m on highways, 3.0-3.5 m in cities)
  road_length_m  real length of road the marked lanes cover, from their bottom edge to their top edge
                 (measure it once, e.g. Google Maps -> right click -> Measure distance between two landmarks)

Each lane polygon is a rectangle on the road seen in perspective, so its 4 corners give a homography (a
projective map) from the image to road coordinates in metres: X across the lane (0..lane width), Y along the
road (0 at the bottom edge .. road length at the top edge). The homography undoes the perspective: one pixel near
the camera is a few centimetres of road, one pixel far away can be a metre.

Per tracked vehicle the road point under it (bottom-centre of its box) is mapped to (X, Y); its speed is the
robust slope (Theil-Sen) of Y over the last WINDOW_S seconds, in km/h. Over the whole track the vehicle's speed is
the median of those measurements. Like the wrong-way check it skips boxes cut off by the image border and starts
again after a jump (a tracker ID switch).

Speeding: a vehicle measured faster than the limit for at least MIN_TIME_S seconds. The limit is the lane's own
limit (lane config "speed_limit_kmh", set per lane in the GUI) or else the run's limit (one number or per class).
Limits: speed estimates have no ground truth in UA-DETRAC, so their accuracy is not measured here; the
evaluation (scripts/21_evaluate_speed.py) checks the geometry with a synthetic camera and checks that one
vehicle's speed stays steady along its path (pixel speeds do not).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .classes import CLASSES
from .wrongway import BORDER, lane_axis, theil_sen

LANE_WIDTH_M = 3.5
WINDOW_S = 1.0       # each speed measurement uses this much history
MIN_HISTORY_S = 1.0  # a vehicle is measured only after this long in the lanes
MIN_TIME_S = 0.5     # over the limit for this long = speeding
MAX_SPEED_KMH = 250  # faster than this between two frames = the tracker jumped to another vehicle


def lane_corners(polygon) -> np.ndarray:
    """(bottom-left, bottom-right, top-right, top-left) corners of a lane polygon, 'bottom' = near the camera."""
    p = np.asarray(polygon, float)
    axis = lane_axis(p)                      # along the lane, pointing toward the camera (down the image)
    side = np.array([-axis[1], axis[0]])     # across the lane
    along = p @ axis
    order = np.argsort(along)
    if len(p) == 4:
        top, bottom = p[order[:2]], p[order[2:]]
    else:  # more points: the 2 extreme points of the far and of the near end
        n = max(2, len(p) // 4)
        far, near = p[order[:n]], p[order[-n:]]
        top = far[np.argsort(far @ side)[[0, -1]]]
        bottom = near[np.argsort(near @ side)[[0, -1]]]
    top = top[np.argsort(top @ side)]
    bottom = bottom[np.argsort(bottom @ side)]
    # "left" = smaller `side` coordinate; for a lane pointing down the image that is the right-hand side of the
    # picture, but the mapping only needs to be consistent
    return np.array([bottom[0], bottom[1], top[1], top[0]], np.float32)


def lane_homography(polygon, lane_width_m: float, road_length_m: float) -> np.ndarray:
    src = lane_corners(polygon)
    dst = np.array([[0, 0], [lane_width_m, 0], [lane_width_m, road_length_m], [0, road_length_m]], np.float32)
    return cv2.getPerspectiveTransform(src, dst)


def to_road(H: np.ndarray, x: float, y: float) -> tuple[float, float]:
    v = H @ np.array([x, y, 1.0])
    return float(v[0] / v[2]), float(v[1] / v[2])


def calibrated(layout) -> bool:
    c = getattr(layout, "calibration", None) or {}
    return float(c.get("road_length_m") or 0) > 0


@dataclass
class SpeedingEvent:
    event_id: int
    track_id: int
    lane: int
    limit_kmh: float
    start_s: float
    alert_s: float
    end_s: float
    start_frame: int
    alert_frame: int
    end_frame: int
    classes: set = field(default_factory=set)
    max_conf: float = 0.0
    speed_kmh: float = 0.0       # speed at the alarm
    max_speed_kmh: float = 0.0
    snapshot: str = ""
    box: tuple = ()

    @property
    def duration_s(self) -> float:
        return self.end_s - self.start_s


@dataclass
class _Track:
    chain: list = field(default_factory=list)   # (t, frame, X, Y, lane)
    speeds: list = field(default_factory=list)  # windowed speed measurements (km/h)
    over_since: tuple | None = None
    event: SpeedingEvent | None = None
    cls_votes: dict = field(default_factory=dict)
    lanes: dict = field(default_factory=dict)
    last_seen: float = 0.0
    current: float | None = None


class SpeedMonitor:
    """Speed of every tracked vehicle; optional speeding alarms (limit in km/h, one number or {class: km/h};
    a lane's own speed_limit wins over it)."""

    def __init__(self, layout, max_gap_seconds: float = 0.5, limit_kmh=None, window_s: float = WINDOW_S):
        cal = layout.calibration or {}
        self.lane_width = float(cal.get("lane_width_m") or LANE_WIDTH_M)
        self.road_length = float(cal.get("road_length_m") or 0)
        if self.road_length <= 0:
            raise ValueError("speed estimation needs the road length of the marked lanes (calibration.road_length_m)")
        self.H = {l.id: lane_homography(l.polygon, self.lane_width, self.road_length) for l in layout.lanes}
        self.frame_w, self.frame_h = layout.frame_size
        self.max_gap = float(max_gap_seconds)
        self.window_s = window_s
        if isinstance(limit_kmh, dict):
            self.limits = {c: float(v) for c, v in limit_kmh.items() if v}
        elif limit_kmh:
            self.limits = {c: float(limit_kmh) for c in CLASSES}
        else:
            self.limits = {}
        self.lane_limits = {l.id: float(l.speed_limit) for l in layout.lanes if getattr(l, "speed_limit", None)}
        self.tracks: dict[int, _Track] = {}
        self.finished: dict[int, dict] = {}   # track id -> per-vehicle summary (after it left)
        self.events: list[SpeedingEvent] = []
        self._next_id = 1

    @property
    def has_limits(self) -> bool:
        """True when any speeding alarm can fire (a run limit or a lane limit)."""
        return bool(self.limits or self.lane_limits)

    def speed_of(self, tid) -> float | None:
        tr = self.tracks.get(tid)
        return None if tr is None else tr.current

    def is_speeding(self, tid) -> bool:
        tr = self.tracks.get(tid)
        return tr is not None and tr.event is not None

    def update(self, t: float, frame_idx: int, items) -> tuple[list, list]:
        """items: [(TrackedDetection, lane id or None, allowed)]. Returns (new speeding events, closed ones)."""
        new, closed, seen = [], [], set()
        for d, lane, _ in items:
            tid = getattr(d, "tid", None)
            if tid is None:
                continue
            seen.add(tid)
            tr = self.tracks.setdefault(tid, _Track())
            tr.last_seen = t
            tr.cls_votes[d.cls] = tr.cls_votes.get(d.cls, 0) + 1
            if tr.event is not None:
                tr.event.end_s, tr.event.end_frame = t, frame_idx
                tr.event.classes.add(d.cls)
                tr.event.max_conf = max(tr.event.max_conf, d.conf)
            ok = (d.x1 > BORDER and d.y1 > BORDER and d.x2 < self.frame_w - BORDER and d.y2 < self.frame_h - BORDER)
            if lane is None or not ok:
                continue
            tr.lanes[lane] = tr.lanes.get(lane, 0) + 1
            X, Y = to_road(self.H[lane], (d.x1 + d.x2) / 2, d.y2)
            if tr.chain:
                pt, _, pX, pY, _ = tr.chain[-1]
                dt = t - pt
                if dt > 0.5 or (dt > 0 and np.hypot(X - pX, Y - pY) / dt * 3.6 > MAX_SPEED_KMH):
                    tr.chain, tr.over_since = [], None
            tr.chain.append((t, frame_idx, X, Y, lane))
            while tr.chain and t - tr.chain[0][0] > max(30.0, 2 * self.window_s):
                tr.chain.pop(0)
            ev = self._measure(tid, tr, d, lane, t, frame_idx)
            if ev:
                new.append(ev)
        for tid, tr in list(self.tracks.items()):
            if tid not in seen and t - tr.last_seen > self.max_gap:
                if tr.event is not None:
                    closed.append(tr.event)
                self._retire(tid, tr)
        return new, closed

    def _measure(self, tid, tr, d, lane, t, frame_idx):
        if tr.chain[-1][0] - tr.chain[0][0] < MIN_HISTORY_S:
            return None
        win = [s for s in tr.chain if t - s[0] <= self.window_s + 1e-9]
        if len(win) < 3:
            return None
        v = theil_sen(np.array([s[0] for s in win]), np.array([s[3] for s in win]), min_dt=0.25 * self.window_s)
        if v is None:
            return None
        kmh = abs(v) * 3.6
        tr.speeds.append(kmh)
        tr.current = kmh
        cls = max(tr.cls_votes, key=tr.cls_votes.get)
        limit = self.lane_limits.get(lane, self.limits.get(cls))
        if tr.event is not None:
            tr.event.max_speed_kmh = max(tr.event.max_speed_kmh, kmh)
            return None
        if not limit or kmh <= limit:
            tr.over_since = None
            return None
        if tr.over_since is None:
            tr.over_since = (win[0][0], win[0][1])
        if t - tr.over_since[0] < MIN_TIME_S:
            return None
        tr.event = SpeedingEvent(
            event_id=self._next_id, track_id=tid, lane=lane, limit_kmh=limit, start_s=tr.over_since[0], alert_s=t,
            end_s=t, start_frame=tr.over_since[1], alert_frame=frame_idx, end_frame=frame_idx, classes={d.cls},
            max_conf=float(d.conf), speed_kmh=kmh, max_speed_kmh=kmh,
            box=(float(d.x1), float(d.y1), float(d.x2), float(d.y2)))
        self._next_id += 1
        self.events.append(tr.event)
        return tr.event

    def _retire(self, tid, tr):
        if tr.speeds:
            self.finished[tid] = {
                "track_id": tid, "class": max(tr.cls_votes, key=tr.cls_votes.get),
                "lane": max(tr.lanes, key=tr.lanes.get) if tr.lanes else None,
                "speed_kmh": round(float(np.median(tr.speeds)), 1), "max_kmh": round(float(np.max(tr.speeds)), 1),
                "measurements": len(tr.speeds),
                "speeding": tr.event is not None}
        del self.tracks[tid]

    def finish(self) -> list:
        closed = [tr.event for tr in self.tracks.values() if tr.event is not None]
        for tid, tr in list(self.tracks.items()):
            self._retire(tid, tr)
        return closed

    def vehicles(self) -> list[dict]:
        """Per-vehicle speed summary (vehicles measured at least once), sorted by track id."""
        return [self.finished[k] for k in sorted(self.finished)]
