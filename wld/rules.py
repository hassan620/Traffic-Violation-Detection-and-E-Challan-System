"""Lane rule engines: tracking-free (default) and per-vehicle (when tracking is on).

One timer per lane. A lane "holds a restricted vehicle" in a frame when any
detection whose class is not allowed in that lane has its bottom-centre point
inside the lane. The timer runs while that keeps happening; short gaps (missed
detections) up to `max_gap_seconds` are tolerated. Once the dwell reaches the
grace period, a violation event is raised for that lane.

Known trade-off (no tracking): two restricted vehicles passing one after
another in the same lane without a gap count as one longer event.

TrackDwellMonitor (used with --tracker / the GUI tracking switch) keeps one timer
per (vehicle, lane) instead, so every event belongs to one vehicle (track id).
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class ViolationEvent:
    event_id: int
    lane: int
    start_s: float
    alert_s: float
    end_s: float
    start_frame: int
    alert_frame: int
    end_frame: int
    classes: set = field(default_factory=set)
    max_conf: float = 0.0
    snapshot: str = ""
    track_id: int | None = None  # vehicle id when tracking is on

    @property
    def duration_s(self) -> float:
        return self.end_s - self.start_s


@dataclass
class LaneState:
    lane: int
    state: str = "clear"  # clear | grace | violation
    dwell_s: float = 0.0
    run_start_s: float | None = None
    run_start_frame: int = 0
    last_seen_s: float = 0.0
    last_seen_frame: int = 0
    classes: set = field(default_factory=set)
    max_conf: float = 0.0
    event: ViolationEvent | None = None


class LaneDwellMonitor:
    def __init__(self, lane_ids, grace_seconds: float, max_gap_seconds: float):
        self.grace = float(grace_seconds)
        self.max_gap = float(max_gap_seconds)
        self.states = {lane: LaneState(lane) for lane in lane_ids}
        self.events: list[ViolationEvent] = []
        self._next_id = 1
        # per lane: longest continuous stay of a not-allowed vehicle (seconds, classes, start time),
        # reported even when it stayed below the grace period - explains "why 0 violations"
        self.longest: dict = {}

    def update(self, t: float, frame_idx: int, restricted: dict) -> tuple[list, list]:
        """restricted: {lane_id: [(class_name, conf), ...]} for this frame.

        Returns (new_events, closed_events).
        """
        new, closed = [], []
        for lane, st in self.states.items():
            hits = restricted.get(lane)
            if hits:
                if st.run_start_s is None:
                    st.run_start_s, st.run_start_frame = t, frame_idx
                st.last_seen_s, st.last_seen_frame = t, frame_idx
                st.classes.update(c for c, _ in hits)
                st.max_conf = max(st.max_conf, max(conf for _, conf in hits))
            elif st.run_start_s is not None and t - st.last_seen_s > self.max_gap:
                ev = self._reset(st)
                if ev:
                    closed.append(ev)

            if st.run_start_s is None:
                st.state, st.dwell_s = "clear", 0.0
                continue
            st.dwell_s = st.last_seen_s - st.run_start_s
            if st.dwell_s >= self.longest.get(lane, (-1.0,))[0]:
                self.longest[lane] = (st.dwell_s, set(st.classes), st.run_start_s)
            if st.event is None and st.dwell_s >= self.grace:
                st.event = ViolationEvent(
                    event_id=self._next_id, lane=lane,
                    start_s=st.run_start_s, alert_s=t, end_s=st.last_seen_s,
                    start_frame=st.run_start_frame, alert_frame=frame_idx, end_frame=st.last_seen_frame,
                )
                self._next_id += 1
                self.events.append(st.event)
                new.append(st.event)
            if st.event is not None:
                st.event.end_s, st.event.end_frame = st.last_seen_s, st.last_seen_frame
                st.event.classes |= st.classes
                st.event.max_conf = max(st.event.max_conf, st.max_conf)
                st.state = "violation"
            else:
                st.state = "grace"
        return new, closed

    def finish(self) -> list:
        """Close every open run (end of video). Returns the events closed."""
        closed = [ev for ev in (self._reset(st) for st in self.states.values()) if ev]
        for st in self.states.values():
            st.state, st.dwell_s = "clear", 0.0
        return closed

    @staticmethod
    def _reset(st: LaneState):
        ev = st.event
        st.run_start_s, st.event, st.classes, st.max_conf = None, None, set(), 0.0
        return ev


class TrackDwellMonitor:
    """Per-vehicle lane timers (tracking on).

    One timer per (track id, lane): a violation is ONE vehicle of a class not allowed in a lane staying there
    for the grace period. Two restricted vehicles one after another are two events. Gaps up to
    `max_gap_seconds` (missed boxes) are tolerated, as in LaneDwellMonitor.

    `states` gives the same per-lane view as LaneDwellMonitor (worst state of the vehicles in each lane), so
    the drawing code works with both monitors.
    """

    def __init__(self, lane_ids, grace_seconds: float, max_gap_seconds: float):
        self.grace = float(grace_seconds)
        self.max_gap = float(max_gap_seconds)
        self.lane_ids = list(lane_ids)
        self.runs: dict[tuple, LaneState] = {}  # (track id, lane) -> timer
        self.states = {lane: LaneState(lane) for lane in self.lane_ids}
        self.events: list[ViolationEvent] = []
        self._next_id = 1
        self.longest: dict = {}

    def update(self, t: float, frame_idx: int, restricted: dict) -> tuple[list, list]:
        """restricted: {(track_id, lane_id): [(class_name, conf)]} for this frame. Returns (new, closed)."""
        new, closed = [], []
        for key, hits in restricted.items():
            st = self.runs.get(key)
            if st is None:
                st = self.runs[key] = LaneState(key[1])
            if st.run_start_s is None:
                st.run_start_s, st.run_start_frame = t, frame_idx
            st.last_seen_s, st.last_seen_frame = t, frame_idx
            st.classes.update(c for c, _ in hits)
            st.max_conf = max(st.max_conf, max(conf for _, conf in hits))

        for key, st in list(self.runs.items()):
            tid, lane = key
            if key not in restricted and t - st.last_seen_s > self.max_gap:
                ev = LaneDwellMonitor._reset(st)
                del self.runs[key]
                if ev:
                    closed.append(ev)
                continue
            st.dwell_s = st.last_seen_s - st.run_start_s
            if st.dwell_s >= self.longest.get(lane, (-1.0,))[0]:
                self.longest[lane] = (st.dwell_s, set(st.classes), st.run_start_s)
            if st.event is None and st.dwell_s >= self.grace:
                st.event = ViolationEvent(
                    event_id=self._next_id, lane=lane,
                    start_s=st.run_start_s, alert_s=t, end_s=st.last_seen_s,
                    start_frame=st.run_start_frame, alert_frame=frame_idx, end_frame=st.last_seen_frame,
                    track_id=tid,
                )
                self._next_id += 1
                self.events.append(st.event)
                new.append(st.event)
            if st.event is not None:
                st.event.end_s, st.event.end_frame = st.last_seen_s, st.last_seen_frame
                st.event.classes |= st.classes
                st.event.max_conf = max(st.event.max_conf, st.max_conf)
                st.state = "violation"
            else:
                st.state = "grace"

        rank = {"clear": 0, "grace": 1, "violation": 2}
        self.states = {lane: LaneState(lane) for lane in self.lane_ids}
        for (_, lane), st in self.runs.items():
            view = self.states.get(lane)
            if view is None:
                continue
            if rank[st.state] > rank[view.state] or (st.state == view.state and st.dwell_s > view.dwell_s):
                view.state, view.dwell_s = st.state, st.dwell_s
            view.classes |= st.classes
        return new, closed

    def box_state(self, tid: int, lane: int) -> str:
        st = self.runs.get((tid, lane))
        return st.state if st is not None and st.state != "clear" else "grace"

    def finish(self) -> list:
        closed = [ev for ev in (LaneDwellMonitor._reset(st) for st in self.runs.values()) if ev]
        self.runs.clear()
        self.states = {lane: LaneState(lane) for lane in self.lane_ids}
        return closed
