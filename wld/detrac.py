"""UA-DETRAC annotations as ground truth for tracking, counting and violation evaluation.

Every UA-DETRAC sequence XML gives, for every frame, each vehicle's box, its id (the same vehicle keeps its id
through the whole sequence) and its type, plus the weather and the "ignored regions" (areas nobody labelled).
That is enough to evaluate the system without labelling anything by hand:

  * tracking  - predicted tracks vs annotated ids (MOTA, IDF1, ID switches)
  * counting  - predicted vehicles vs annotated vehicles per class
  * violations - running the same lane rules on the annotated boxes gives the violations a perfect detector and
                 tracker would raise ("oracle" ground truth)

Limits: UA-DETRAC labels no motorbikes (so Bike results cannot be checked this way), and the parts of the image
inside ignored regions are not labelled, so predictions there are dropped before scoring.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .classes import UADETRAC_MAP, map_name
from .tracking import TrackedDetection


@dataclass
class DetracSequence:
    name: str
    weather: str
    camera_state: str
    ignored: np.ndarray                  # (K, 4) x1 y1 x2 y2
    frames: dict = field(default_factory=dict)  # 0-based frame index -> [TrackedDetection] (conf 1.0)
    n_frames: int = 0

    def in_ignored(self, x: float, y: float) -> bool:
        ig = self.ignored
        return bool(len(ig) and ((ig[:, 0] <= x) & (x <= ig[:, 2]) & (ig[:, 1] <= y) & (y <= ig[:, 3])).any())

    def keep(self, d) -> bool:
        """False for a box whose centre lies in an ignored (unlabelled) region."""
        return not self.in_ignored((d.x1 + d.x2) / 2, (d.y1 + d.y2) / 2)

    def frame_list(self) -> list:
        """[(frame index, [TrackedDetection])] for every frame, also the empty ones."""
        return [(i, self.frames.get(i, [])) for i in range(self.n_frames)]

    def vehicles(self) -> dict:
        """Annotated vehicle id -> project class (most frequent type over its frames)."""
        votes: dict = {}
        for dets in self.frames.values():
            for d in dets:
                v = votes.setdefault(d.tid, {})
                v[d.cls] = v.get(d.cls, 0) + 1
        return {tid: max(v, key=v.get) for tid, v in votes.items()}


def load_sequence(xml_path, n_frames: int | None = None) -> DetracSequence:
    """Parse one UA-DETRAC sequence XML. Frame numbers in the XML start at 1; here they start at 0
    (frame i = img{i+1:05d}.jpg = frame i of the video made from the images)."""
    root = ET.parse(xml_path).getroot()
    attr = root.find("sequence_attribute")
    ignored = []
    reg = root.find("ignored_region")
    if reg is not None:
        for b in reg.iter("box"):
            l, t, w, h = (float(b.get(k)) for k in ("left", "top", "width", "height"))
            ignored.append([l, t, l + w, t + h])
    frames, last = {}, 0
    for fr in root.iter("frame"):
        idx = int(fr.get("num")) - 1
        last = max(last, idx + 1)
        dets = []
        for tg in fr.iter("target"):
            b, a = tg.find("box"), tg.find("attribute")
            if b is None:
                continue
            cls = map_name(a.get("vehicle_type") if a is not None else "", UADETRAC_MAP)
            if cls is None:
                continue
            l, t, w, h = (float(b.get(k)) for k in ("left", "top", "width", "height"))
            dets.append(TrackedDetection(l, t, l + w, t + h, cls, 1.0, int(tg.get("id"))))
        frames[idx] = dets
    return DetracSequence(
        name=root.get("name", Path(xml_path).stem),
        weather=attr.get("sence_weather", "unknown") if attr is not None else "unknown",  # sic: "sence" in the XML
        camera_state=attr.get("camera_state", "unknown") if attr is not None else "unknown",
        ignored=np.asarray(ignored, float).reshape(-1, 4),
        frames=frames,
        n_frames=max(last, n_frames or 0),
    )


def find_xmls(root) -> dict:
    """Sequence name -> XML path, for every UA-DETRAC annotation file under `root`."""
    return {p.stem: p for p in Path(root).rglob("MVI_*.xml")}


def find_image_dir(root, name: str) -> Path | None:
    for d in Path(root).rglob(name):
        if d.is_dir() and any(d.glob("img*.jpg")):
            return d
    return None
