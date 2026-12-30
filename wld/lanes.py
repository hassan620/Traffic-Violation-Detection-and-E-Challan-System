"""Lane polygons and per-lane rules, loaded from a JSON config.

Config format (see configs/lanes_example.json):
{
  "name": "footbridge_cam1",
  "frame_size": [1920, 1080],          # size of the frame the polygons were drawn on
  "grace_seconds": 10,                  # how long a restricted vehicle may stay
  "max_missed_frames": 5,               # missed detections tolerated before a timer resets
  "lanes": [
    {"id": 1, "polygon": [[x, y], ...], "allowed": ["Bike", "LTV", "HTV"]},
    {"id": 3, "polygon": [[x, y], ...], "allowed": ["LTV"], "direction": "coming", "speed_limit_kmh": 60}
  ],
  "calibration": {"lane_width_m": 3.5, "road_length_m": 40}   # optional, for speed estimation
}
"direction" (optional) is the lane's direction of travel for wrong-way detection: "coming" (toward the camera)
or "going" (away from it). Lanes without one learn it from the traffic (wld/wrongway.py).
"speed_limit_kmh" (optional) is the lane's own speed limit; lanes without one use the limit given for the run.
"exempt_zones" (optional, next to "lanes") are areas where some classes are always allowed, e.g. a bus stop:
  "exempt_zones": [{"name": "bus stop", "polygon": [[x, y], ...], "allowed": ["HTV"]}]
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .classes import CLASSES

# Lane of a vehicle = the lane that covers the largest part of its box (not just one point).
# Coverage = (box area inside the lane) / (box area). Plain IoU is not used on purpose: a lane polygon is many
# times bigger than a box, so IoU would mostly measure the lane's size and favour narrow lanes.
LANE_FOOTPRINT = 0.5   # use the bottom half of the box: the part standing on the road (the roof/top of tall
                       # vehicles leans over the next lane in perspective)
LANE_MIN_COVER = 0.5   # at least half of that part must lie on marked lanes, else the vehicle is in no lane
                       # (parked cars, pavement, other carriageway touching a lane edge)


def rule_text(allowed) -> str:
    """'all', 'LTV only', 'LTV+HTV only', ... for a lane's allowed classes."""
    allowed = set(allowed)
    if allowed >= set(CLASSES):
        return "all"
    return "+".join(c for c in CLASSES if c in allowed) + " only"


@dataclass
class Lane:
    id: int
    polygon: np.ndarray  # (N, 2) int32 pixel coordinates
    allowed: set
    name: str = ""  # optional display name, e.g. "C1" for auto-detected lanes
    direction: str | None = None  # "coming" / "going" / None (wrong-way check learns it from the traffic)
    speed_limit: float | None = None  # km/h for this lane; None = the run's speed limit

    @property
    def label(self) -> str:
        return self.name or f"L{self.id}"

    @property
    def label_point(self) -> tuple[int, int]:
        """Middle of the lane's near (bottom) edge, where lanes are widest."""
        ys = self.polygon[:, 1]
        near = self.polygon[ys >= ys.max() - 0.15 * (ys.max() - ys.min())]
        return int(near[:, 0].mean()), int(ys.max())


@dataclass
class ExemptZone:
    """Area where some classes are always allowed, e.g. a bus stop: {"name": "bus stop", "polygon": [...], "allowed": ["HTV"]}."""
    name: str
    polygon: np.ndarray
    allowed: set


@dataclass
class LaneLayout:
    lanes: list
    frame_size: tuple  # (width, height)
    grace_seconds: float = 10.0
    max_missed_frames: int = 5
    name: str = "camera"
    calibration: dict = field(default_factory=dict)  # {"lane_width_m", "road_length_m"} for speed estimation
    zones: list = field(default_factory=list)  # ExemptZone list (optional "exempt_zones" in the JSON)
    _by_id: dict = field(default_factory=dict, repr=False)
    _labels: dict = field(default_factory=dict, repr=False)
    _integrals: dict = field(default_factory=dict, repr=False)

    def __post_init__(self):
        self._by_id = {lane.id: lane for lane in self.lanes}

    def label_points(self) -> dict:
        """Lane id -> bottom-middle of the part of the lane that is inside the frame.

        Lanes often run off the image edge; labelling the visible part keeps
        each label on its own lane instead of piling up in a corner.
        """
        if not self._labels:
            w, h = self.frame_size
            for lane in self.lanes:
                mask = np.zeros((h, w), np.uint8)
                cv2.fillPoly(mask, [lane.polygon], 1)
                ys, xs = np.nonzero(mask)
                if not len(ys):
                    self._labels[lane.id] = lane.label_point
                    continue
                near = ys >= ys.max() - max(2, int(0.1 * (ys.max() - ys.min())))
                self._labels[lane.id] = (int(xs[near].mean()), int(ys.max()))
        return self._labels

    @classmethod
    def load(cls, path) -> "LaneLayout":
        cfg = json.loads(Path(path).read_text(encoding="utf-8"))
        canon = {c.lower(): c for c in CLASSES}
        lanes = []
        # older automatic-lane configs keep each lane's direction only in the "auto" section
        auto_dir = {int(l["id"]): l.get("direction") for l in cfg.get("auto", {}).get("lanes", []) if "id" in l}
        for item in cfg["lanes"]:
            poly = np.asarray(item["polygon"], dtype=np.float64).round().astype(np.int32)
            if poly.ndim != 2 or len(poly) < 3:
                raise ValueError(f"lane {item.get('id')}: polygon needs at least 3 points")
            allowed = set()
            for name in item.get("allowed", CLASSES):
                if name.lower() not in canon:
                    raise ValueError(f"lane {item['id']}: unknown class '{name}' (use {CLASSES})")
                allowed.add(canon[name.lower()])
            direction = item.get("direction", auto_dir.get(int(item["id"])))
            direction = direction if direction in ("coming", "going") else None
            limit = item.get("speed_limit_kmh")
            limit = float(limit) if limit not in (None, "", 0) and float(limit) > 0 else None
            lanes.append(Lane(int(item["id"]), poly, allowed, str(item.get("name", "")), direction, limit))
        if not lanes:
            raise ValueError("config has no lanes")
        zones = []
        for z in cfg.get("exempt_zones") or []:
            zp = np.asarray(z["polygon"], dtype=np.float64).round().astype(np.int32)
            if zp.ndim != 2 or len(zp) < 3:
                raise ValueError("exempt zone: polygon needs at least 3 points")
            za = {canon[n.lower()] for n in z.get("allowed", ["HTV"]) if n.lower() in canon}
            zones.append(ExemptZone(str(z.get("name", "zone")), zp, za))
        return cls(
            zones=zones,
            lanes=lanes,
            frame_size=tuple(int(v) for v in cfg["frame_size"]),
            grace_seconds=float(cfg.get("grace_seconds", 10.0)),
            max_missed_frames=int(cfg.get("max_missed_frames", 5)),
            name=str(cfg.get("name", Path(path).stem)),
            calibration=dict(cfg.get("calibration") or {}),
        )

    def to_dict(self) -> dict:
        out = {
            "name": self.name,
            "frame_size": list(self.frame_size),
            "grace_seconds": self.grace_seconds,
            "max_missed_frames": self.max_missed_frames,
            "lanes": [
                {"id": l.id, **({"name": l.name} if l.name else {}), "polygon": l.polygon.tolist(),
                 "allowed": [c for c in CLASSES if c in l.allowed], **({"direction": l.direction} if l.direction else {}),
                 **({"speed_limit_kmh": l.speed_limit} if l.speed_limit else {})}
                for l in self.lanes
            ],
        }
        if self.calibration:
            out["calibration"] = dict(self.calibration)
        if self.zones:
            out["exempt_zones"] = [{"name": z.name, "polygon": z.polygon.tolist(),
                                    "allowed": [c for c in CLASSES if c in z.allowed]} for z in self.zones]
        return out

    def save(self, path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    def scaled(self, width: int, height: int) -> "LaneLayout":
        """Same camera view at another resolution: scale the polygons."""
        w0, h0 = self.frame_size
        if (w0, h0) == (width, height):
            return self
        sx, sy = width / w0, height / h0
        lanes = [
            Lane(l.id, (l.polygon * [sx, sy]).round().astype(np.int32), set(l.allowed), l.name, l.direction,
                 l.speed_limit)
            for l in self.lanes
        ]
        zones = [ExemptZone(z.name, (z.polygon * [sx, sy]).round().astype(np.int32), set(z.allowed)) for z in self.zones]
        return LaneLayout(lanes, (width, height), self.grace_seconds, self.max_missed_frames, self.name,
                          dict(self.calibration), zones)

    def _lane_integrals(self) -> dict:
        """Lane id -> integral image of the lane mask: pixel area inside any rectangle in O(1)."""
        if not self._integrals:
            w, h = self.frame_size
            for lane in self.lanes:
                mask = np.zeros((h, w), np.uint8)
                cv2.fillPoly(mask, [lane.polygon], 1)
                self._integrals[lane.id] = cv2.integral(mask)
        return self._integrals

    def lane_coverage(self, x1, y1, x2, y2, footprint: float = LANE_FOOTPRINT) -> dict:
        """Lane id -> fraction (0..1) of the box's bottom `footprint` part that lies inside that lane."""
        w, h = self.frame_size
        ya = y2 - footprint * (y2 - y1)
        xa, xb = int(np.clip(np.floor(x1), 0, w)), int(np.clip(np.ceil(x2), 0, w))
        ya, yb = int(np.clip(np.floor(ya), 0, h)), int(np.clip(np.ceil(y2), 0, h))
        area = (xb - xa) * (yb - ya)
        if area <= 0:
            return {}
        cover = {}
        for lid, ii in self._lane_integrals().items():
            inside = int(ii[yb, xb]) - int(ii[ya, xb]) - int(ii[yb, xa]) + int(ii[ya, xa])
            if inside > 0:
                cover[lid] = inside / area
        return cover

    def lane_for_box(self, x1, y1, x2, y2, footprint: float = LANE_FOOTPRINT,
                     min_cover: float = LANE_MIN_COVER) -> int | None:
        """The lane covering the largest part of the box (bottom `footprint` of it).

        A vehicle that only touches a neighbouring lane with a small part of its box stays in the lane holding most
        of it. None when less than `min_cover` of it is on marked lanes at all.
        """
        cover = self.lane_coverage(x1, y1, x2, y2, footprint)
        if not cover:
            return self.lane_at((x1 + x2) / 2, y2) if (x2 - x1) * (y2 - y1) <= 0 else None
        if sum(cover.values()) < min_cover:
            return None
        return max(cover, key=cover.get)

    def lane_at(self, x: float, y: float) -> int | None:
        y = min(y, self.frame_size[1] - 1)  # a box cut off by the image bottom stands on the last row
        for lane in self.lanes:
            if cv2.pointPolygonTest(lane.polygon, (float(x), float(y)), False) >= 0:
                return lane.id
        return None

    def in_exempt_zone(self, box, cls_name: str) -> bool:
        """True when the vehicle's bottom-centre stands in a zone that allows its class (e.g. a bus stop)."""
        if not self.zones:
            return False
        x, y = (box[0] + box[2]) / 2, min(box[3], self.frame_size[1] - 1)
        return any(cls_name in z.allowed and cv2.pointPolygonTest(z.polygon, (float(x), float(y)), False) >= 0
                   for z in self.zones)

    def allowed(self, lane_id: int, cls_name: str) -> bool:
        return cls_name in self._by_id[lane_id].allowed

    def lane(self, lane_id: int) -> Lane:
        return self._by_id[lane_id]
