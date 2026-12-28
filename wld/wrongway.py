"""Wrong-way driving: a vehicle moving against its lane's direction of travel (optional; needs tracking).

Direction of each lane
  "coming" (toward the camera, down the image) or "going" (away from it). It is read from the lane config:
  automatic lanes know it from the traffic they were found in, and the GUI lets you set it per lane. A lane
  without one learns it from the first LEARN_MIN vehicles that drive through it (at least LEARN_AGREE of them
  must agree; wrong-way drivers are rare, so the majority is the legal direction). Until then the lane is not
  checked.

Motion of each tracked vehicle
  * position = bottom-centre of its box (the point where it stands on the road), projected on the lane's axis
    (the long axis of the lane polygon), so changing lanes sideways is not movement along the lane
  * speed = robust slope (Theil-Sen: median of the slopes between pairs of samples) of that position over the
    last WINDOW_S seconds, divided by the vehicle's box height. In "box heights per second" a vehicle far from
    the camera and one close to it give similar numbers, so one threshold works over the whole view; in pixels
    per second far vehicles would look almost still
  * a jump of more than JUMP box heights between two samples (the tracker swapped to another vehicle) or a gap of
    more than MAX_GAP_S starts the history again; samples where the box touches the image border are skipped
    (the bottom-centre is not on the road there)

Alarm
  WRONG WAY when a vehicle keeps moving against its lane's direction at more than MIN_SPEED box heights per second
  for at least MIN_TIME_S seconds and has covered at least MIN_TRAVEL box heights that way. One alarm per vehicle,
  also when the tracker loses it and gives it a new ID: a track that STARTS within REALARM_S after an alarmed
  vehicle's track ended, within one box height of where it ended, continues that alarm instead of raising a new
  one (a vehicle that was already tracked behind it is never merged).
  The thresholds were chosen on the 4 training-set test videos and then fixed for the held-out evaluation
  (scripts/20_evaluate_wrong_way.py).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

DIRECTIONS = ("coming", "going")  # toward / away from the camera
DIRECTION_TEXT = {"coming": "toward camera", "going": "away from camera"}

WINDOW_S = 1.0      # speed is measured over this much history
MIN_SPEED = 0.3     # box heights per second against the lane direction
MIN_TIME_S = 0.5    # ... kept up for this long
MIN_TRAVEL = 1.5    # ... and this far (box heights)
REALARM_S = 2.0     # a "new" wrong-way vehicle this soon after an alarmed one was lost, close to where it was lost,
                    # is the same vehicle whose track broke: no second alarm
JUMP = 0.6          # box heights between two samples: a different vehicle, start the history again
MAX_GAP_S = 0.5     # longer without a usable sample: start the history again
LEARN_MIN = 5       # vehicles needed to learn a lane's direction
LEARN_AGREE = 0.8   # share of them that must agree
LEARN_TRAVEL = 2.0  # box heights a vehicle must move along a lane to vote for its direction
BORDER = 2          # px: boxes this close to the image edge are cut off


def lane_axis(polygon) -> np.ndarray:
    """Unit vector along the lane (principal axis of the polygon), pointing down the image = toward the camera.

    For a lane that runs across the image (side view) it points to the right."""
    p = np.asarray(polygon, float)
    # area moments of the polygon (shoelace terms), so the axis does not depend on how many points were clicked
    x, y = p[:, 0], p[:, 1]
    xn, yn = np.roll(x, -1), np.roll(y, -1)
    cr = x * yn - xn * y
    a = cr.sum() / 2
    if abs(a) < 1e-6:
        d = p.max(0) - p.min(0)
        v = np.array([0.0, 1.0]) if d[1] >= d[0] else np.array([1.0, 0.0])
        return v
    cx = ((x + xn) * cr).sum() / (6 * a)
    cy = ((y + yn) * cr).sum() / (6 * a)
    sxx = ((x * x + x * xn + xn * xn) * cr).sum() / (12 * a) - cx * cx
    syy = ((y * y + y * yn + yn * yn) * cr).sum() / (12 * a) - cy * cy
    sxy = ((x * yn + 2 * x * y + 2 * xn * yn + xn * y) * cr).sum() / (24 * a) - cx * cy
    theta = 0.5 * np.arctan2(2 * sxy, sxx - syy)
    v = np.array([np.cos(theta), np.sin(theta)])
    if v[1] < -1e-9 or (abs(v[1]) <= 1e-9 and v[0] < 0):
        v = -v
    return v


def theil_sen(t: np.ndarray, s: np.ndarray, min_dt: float = 0.0) -> float | None:
    """Median slope ds/dt over all sample pairs at least `min_dt` apart (robust to a few bad samples)."""
    i, j = np.triu_indices(len(t), 1)
    dt = t[j] - t[i]
    ok = dt > max(min_dt, 1e-9)
    if not ok.any():
        return None
    return float(np.median((s[j] - s[i])[ok] / dt[ok]))


@dataclass
class WrongWayEvent:
    event_id: int
    track_id: int
    lane: int
    expected: str            # the lane's direction ("coming" / "going")
    start_s: float           # when the vehicle started moving against the lane direction
    alert_s: float
    end_s: float             # last time the vehicle was seen
    start_frame: int
    alert_frame: int
    end_frame: int
    classes: set = field(default_factory=set)
    max_conf: float = 0.0
    speed: float = 0.0       # box heights per second against the lane direction, at the alarm
    travel: float = 0.0      # box heights covered against the lane direction (largest)
    snapshot: str = ""
    box: tuple = ()          # the vehicle's box at the alarm (x1, y1, x2, y2)

    @property
    def duration_s(self) -> float:
        return self.end_s - self.start_s


@dataclass
class _Sample:
    t: float
    frame: int
    x: float
    y: float
    h: float
    lane: int


@dataclass
class _Track:
    chain: list = field(default_factory=list)     # usable samples since the last restart
    run_start: _Sample | None = None              # first sample of the current against-the-lane run
    event: WrongWayEvent | None = None
    last_seen: float = 0.0
    last_frame: int = 0
    last_box: tuple = ()
    first_seen: float | None = None
    first_box: tuple = ()
    lane_first: dict = field(default_factory=dict)  # lane -> first sample in that lane (direction learning)
    voted: set = field(default_factory=set)         # lanes this vehicle already voted for


class WrongWayMonitor:
    """Feed it the tracked boxes of every frame; it raises one WrongWayEvent per vehicle driving against its lane."""

    def __init__(self, layout, max_gap_seconds: float = 0.5, learn: bool = True, window_s: float = WINDOW_S,
                 min_speed: float = MIN_SPEED, min_time_s: float = MIN_TIME_S, min_travel: float = MIN_TRAVEL,
                 jump: float = JUMP, normalise: bool = True, robust: bool = True, directions: dict | None = None):
        """directions: optional {lane id: "coming"/"going"} overriding the lane config (used by the evaluation).
        Ablations: normalise=False measures speed and travel in pixels (thresholds are then in px), robust=False
        uses the plain end-to-end displacement over the window instead of the Theil-Sen slope and no jump check."""
        self.layout = layout
        self.frame_w, self.frame_h = layout.frame_size
        self.max_gap = float(max_gap_seconds)
        self.learn = learn
        self.window_s, self.min_speed, self.min_time_s = window_s, min_speed, min_time_s
        self.min_travel, self.jump, self.normalise, self.robust = min_travel, jump, normalise, robust
        self.axis = {l.id: lane_axis(l.polygon) for l in layout.lanes}
        self.sign: dict[int, int | None] = {}
        self.source: dict[int, str] = {}
        for l in layout.lanes:
            d = (directions or {}).get(l.id, getattr(l, "direction", None))
            self.sign[l.id] = 1 if d == "coming" else -1 if d == "going" else None
            self.source[l.id] = "config" if d in DIRECTIONS else "not learned"
        self.votes: dict[int, list] = {l.id: [] for l in layout.lanes}
        self.learned_at: dict[int, float] = {}
        self.tracks: dict[int, _Track] = {}
        self.events: list[WrongWayEvent] = []
        self._lost: list = []   # (time lost, last box, event) of alarmed vehicles whose track ended
        self._next_id = 1

    # ------------------------------------------------------------ directions
    def direction(self, lane: int) -> str | None:
        s = self.sign.get(lane)
        return None if s is None else ("coming" if s > 0 else "going")

    def directions(self) -> dict:
        """{lane id: {"direction", "from", "votes"}} - what each lane was checked against."""
        return {lid: {"direction": self.direction(lid), "from": self.source[lid], "votes": len(self.votes[lid]),
                      **({"learned_at_s": round(self.learned_at[lid], 2)} if lid in self.learned_at else {})}
                for lid in self.sign}

    def _vote(self, lane: int, sign: int, t: float) -> None:
        if self.sign[lane] is not None or not self.learn:
            return
        v = self.votes[lane]
        v.append(sign)
        if len(v) >= LEARN_MIN:
            share = max(v.count(1), v.count(-1)) / len(v)
            if share >= LEARN_AGREE:
                self.sign[lane] = 1 if v.count(1) > v.count(-1) else -1
                self.source[lane] = "learned"
                self.learned_at[lane] = t
            else:
                self.source[lane] = "mixed traffic, not learned"

    # ------------------------------------------------------------ per frame
    def _usable(self, d) -> bool:
        return (d.x1 > BORDER and d.y1 > BORDER and d.x2 < self.frame_w - BORDER and d.y2 < self.frame_h - BORDER
                and d.y2 > d.y1)

    def _pos(self, s: _Sample, lane: int) -> float:
        return float(np.dot((s.x, s.y), self.axis[lane]))

    def update(self, t: float, frame_idx: int, items) -> tuple[list, list]:
        """items: [(TrackedDetection, lane id or None, allowed)] of this frame. Returns (new events, closed events)."""
        new, closed = [], []
        seen = set()
        for d, lane, _ in items:
            tid = getattr(d, "tid", None)
            if tid is None:
                continue
            seen.add(tid)
            tr = self.tracks.setdefault(tid, _Track())
            tr.last_seen, tr.last_frame = t, frame_idx
            tr.last_box = (d.x1, d.y1, d.x2, d.y2)
            if tr.first_seen is None:
                tr.first_seen, tr.first_box = t, tr.last_box
            if tr.event is not None:
                tr.event.end_s, tr.event.end_frame = t, frame_idx
                tr.event.classes.add(d.cls)
                tr.event.max_conf = max(tr.event.max_conf, d.conf)
            if lane is None or not self._usable(d):
                continue
            s = _Sample(t, frame_idx, (d.x1 + d.x2) / 2, d.y2, d.y2 - d.y1, lane)
            if tr.chain:
                prev = tr.chain[-1]
                step = np.hypot(s.x - prev.x, s.y - prev.y) / (min(s.h, prev.h) if self.normalise else 1.0)
                if s.t - prev.t > MAX_GAP_S or (self.robust and self.normalise and step > self.jump):
                    tr.chain, tr.run_start, tr.lane_first = [], None, {}
            tr.chain.append(s)
            while tr.chain and t - tr.chain[0].t > max(30.0, 2 * self.window_s):
                tr.chain.pop(0)
            self._learn(tr, s)
            ev = self._check(tid, tr, d)
            if ev:
                new.append(ev)

        for tid, tr in list(self.tracks.items()):
            if tid not in seen and t - tr.last_seen > self.max_gap:
                if tr.event is not None:
                    closed.append(tr.event)
                    self._lost.append((tr.last_seen, tr.last_box, tr.event))
                del self.tracks[tid]
        self._lost = [x for x in self._lost if t - x[0] <= REALARM_S]
        return new, closed

    def _learn(self, tr: _Track, s: _Sample) -> None:
        if not self.learn or self.sign[s.lane] is not None or s.lane in tr.voted:
            return
        first = tr.lane_first.setdefault(s.lane, s)
        h = np.median([first.h, s.h]) if self.normalise else 1.0
        net = (self._pos(s, s.lane) - self._pos(first, s.lane)) / h
        if abs(net) >= LEARN_TRAVEL * (1.0 if self.normalise else 40.0) and s.t - first.t >= 0.5:
            tr.voted.add(s.lane)
            self._vote(s.lane, 1 if net > 0 else -1, s.t)

    def _check(self, tid: int, tr: _Track, d) -> WrongWayEvent | None:
        now = tr.chain[-1]
        win = [s for s in tr.chain if now.t - s.t <= self.window_s + 1e-9]
        if len(win) < 3 or now.t - win[0].t < 0.6 * self.window_s:
            return None
        lanes = [s.lane for s in win]
        lane = max(set(lanes), key=lanes.count)
        sign = self.sign.get(lane)
        if sign is None:
            tr.run_start = None
            return None
        h = float(np.median([s.h for s in win])) if self.normalise else 1.0
        tt = np.array([s.t for s in win])
        pos = np.array([self._pos(s, lane) for s in win]) * sign / h   # along the allowed direction
        if self.robust:
            speed = theil_sen(tt, pos, min_dt=0.25 * self.window_s)
        else:
            speed = float((pos[-1] - pos[0]) / (tt[-1] - tt[0]))
        if speed is None:
            return None
        if speed >= -self.min_speed:  # with the traffic, standing, or too slow to tell
            tr.run_start = None
            return None
        if tr.run_start is None:
            tr.run_start = win[0]
        start = tr.run_start
        hs = float(np.median([s.h for s in tr.chain if s.t >= start.t])) if self.normalise else 1.0
        travel = -(self._pos(now, lane) - self._pos(start, lane)) * sign / hs
        if tr.event is not None:
            tr.event.travel = max(tr.event.travel, travel)
            return None
        if now.t - start.t < self.min_time_s or travel < self.min_travel:
            return None
        fb = tr.first_box
        for k, (t_lost, b, ev) in enumerate(self._lost):  # the same vehicle, its track broke: continue that alarm
            if b and fb and tr.first_seen >= t_lost - 1e-6 and tr.first_seen - t_lost <= REALARM_S and \
                    np.hypot((b[0] + b[2]) / 2 - (fb[0] + fb[2]) / 2, (b[1] + b[3]) / 2 - (fb[1] + fb[3]) / 2) \
                    <= max(b[3] - b[1], 1.0):
                tr.event = ev
                ev.end_s, ev.end_frame = now.t, now.frame
                del self._lost[k]
                return None
        tr.event = WrongWayEvent(
            event_id=self._next_id, track_id=tid, lane=lane, expected=self.direction(lane),
            start_s=start.t, alert_s=now.t, end_s=now.t, start_frame=start.frame, alert_frame=now.frame,
            end_frame=now.frame, classes={d.cls}, max_conf=float(d.conf), speed=-speed, travel=travel,
            box=(float(d.x1), float(d.y1), float(d.x2), float(d.y2)))
        self._next_id += 1
        self.events.append(tr.event)
        return tr.event

    # ------------------------------------------------------------ helpers
    def is_wrong(self, tid) -> bool:
        tr = self.tracks.get(tid)
        return tr is not None and tr.event is not None

    def finish(self) -> list:
        closed = [tr.event for tr in self.tracks.values() if tr.event is not None]
        self.tracks.clear()
        return closed


def replay(frames, layout, fps: float, tracker="botsort", conf: float = 0.4, keep=None, **params):
    """Wrong-way check on (frame index, [boxes]) without video: cached YOLO boxes (tracker = "botsort", ...) or
    boxes that already carry vehicle ids (tracker = "given", e.g. annotated ground truth).
    Returns the WrongWayMonitor (events in .events, lane directions in .directions())."""
    from .engine import classify_detections
    from .tracking import LOW_CONF, VehicleTracker

    vt = VehicleTracker(tracker, conf=conf, fps=fps) if tracker not in (None, "given") else None
    mon = WrongWayMonitor(layout, max_gap_seconds=layout.max_missed_frames / fps, **params)
    for idx, dets in frames:
        if keep is not None:
            dets = [d for d in dets if keep(d)]
        if vt is not None:
            dets = vt.update([d for d in dets if d.conf >= LOW_CONF], idx)
        items, _ = classify_detections(dets, layout)
        mon.update(idx / fps, idx, items)
    mon.finish()
    return mon
