"""Number-plate reading (ANPR) for the vehicles that broke a rule (optional; needs tracking).

No training on this machine: two small pretrained ONNX models (open-source, run on the CPU with onnxruntime)
are shipped in models/plates/:
  * plate detector  yolo-v9-t-384-license-plates-end2end.onnx  (open-image-models) - finds the plate in a vehicle crop
  * plate OCR       cct_xs_v2_global.onnx (fast-plate-ocr)      - reads up to 10 characters (0-9, A-Z) from the plate
Pakistani plates use the same Latin letters and digits; the OCR was trained on plates of 65 countries, not on
Pakistani ones, so local footage is needed to know its real accuracy (see reports/EVALUATION.md).

How a vehicle's plate is read
  1. While a tracked vehicle is visible, the KEEP largest views of it are kept (a plate is only readable when
     the vehicle is close and big in the picture).
  2. When the vehicle gets a challan, the plate detector runs on each kept view and the OCR reads every plate it
     finds.
  3. Vote: every read gives its text a score (confidence of its least sure character, halved when the text is not
     shaped like a plate); the text with the highest total wins. Confidence = winner's share of all scores x the
     winner's mean read confidence.
  4. Below MIN_CONF, or not shaped like a Pakistani plate (2-4 letters then 1-4 digits, e.g. LEA1234, ABC123),
     the challan is marked "manual review" instead of being sent.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

MODELS_DIR = Path(__file__).resolve().parents[1] / "models" / "plates"
DETECTOR_FILE = "yolo-v9-t-384-license-plates-end2end.onnx"
OCR_FILE = "cct_xs_v2_global.onnx"
OCR_CONFIG = "cct_xs_v2_global_plate_config.yaml"
KEEP = 6            # views kept per vehicle
MIN_BOX_H = 40      # px: smaller vehicles are too far away to read a plate
MIN_CONF = 0.7      # plate confidence needed to send a challan without manual review
PLATE_RE = re.compile(r"^[A-Z]{2,4}\d{1,4}$")


def available() -> tuple[bool, str]:
    """(True, "") when the plate models and libraries are installed, else (False, reason)."""
    missing = [f for f in (DETECTOR_FILE, OCR_FILE, OCR_CONFIG) if not (MODELS_DIR / f).exists()]
    if missing:
        return False, f"plate models missing in {MODELS_DIR}: {', '.join(missing)}"
    try:
        import fast_plate_ocr  # noqa: F401
        import onnxruntime  # noqa: F401
        import open_image_models  # noqa: F401
    except ImportError as e:
        return False, f"plate reading needs the packages in requirements.txt ({e.name} is not installed)"
    return True, ""


def clean(text: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", (text or "").upper())


def pretty(plate: str) -> str:
    """LEA1234 -> LEA-1234 (letters, dash, digits) for display."""
    m = re.match(r"^([A-Z]+)(\d+)$", plate or "")
    return f"{m.group(1)}-{m.group(2)}" if m else (plate or "")


def looks_pakistani(plate: str) -> bool:
    return bool(PLATE_RE.match(plate or ""))


@dataclass
class PlateRead:
    text: str            # cleaned, e.g. "LEA1234" ("" = nothing readable)
    confidence: float    # 0..1
    valid_format: bool
    reads: int           # plate reads that went into the vote
    image: np.ndarray | None = None  # best plate crop (BGR)
    votes: dict = field(default_factory=dict)

    @property
    def status(self) -> str:
        return "read" if self.text and self.valid_format and self.confidence >= MIN_CONF else "manual review"


class PlateReader:
    """Plate detector + OCR on vehicle crops (CPU, onnxruntime)."""

    def __init__(self, models_dir: Path = MODELS_DIR, det_conf: float = 0.3):
        ok, why = available() if Path(models_dir) == MODELS_DIR else (True, "")
        if not ok:
            raise RuntimeError(why)
        from fast_plate_ocr import LicensePlateRecognizer
        from open_image_models.detection.core.yolo_v9.inference import YoloV9Detector

        md = Path(models_dir)
        self.det = YoloV9Detector(md / DETECTOR_FILE, class_labels=["License Plate"], conf_thresh=det_conf,
                                  providers=["CPUExecutionProvider"])
        self.ocr = LicensePlateRecognizer(onnx_model_path=md / OCR_FILE, plate_config_path=md / OCR_CONFIG,
                                          device="cpu")

    def read_plate(self, plate_bgr: np.ndarray) -> tuple[str, float]:
        """OCR of one plate crop -> (cleaned text, confidence of its LEAST sure character).

        The weakest character, not the average: a plate with one misread character still has a high average
        (synthetic test: 7 % of reads above 0.7 average confidence were wrong, 0.3 % above 0.7 minimum)."""
        if plate_bgr is None or plate_bgr.size == 0:
            return "", 0.0
        rgb = cv2.cvtColor(plate_bgr, cv2.COLOR_BGR2RGB)
        pred = self.ocr.run_one(rgb, return_confidence=True)
        text = clean(pred.plate)
        probs = np.asarray(pred.char_probs if pred.char_probs is not None else [0.0], float).ravel()
        conf = float(probs[: max(1, len(text))].min()) if len(probs) else 0.0
        return text, conf

    def find_plates(self, vehicle_bgr: np.ndarray) -> list[tuple[np.ndarray, float]]:
        """Plate crops (with detector confidence) inside one vehicle crop."""
        out = []
        for r in self.det.predict(vehicle_bgr):
            b = r.bounding_box
            x1, y1 = max(int(b.x1), 0), max(int(b.y1), 0)
            x2, y2 = min(int(b.x2), vehicle_bgr.shape[1]), min(int(b.y2), vehicle_bgr.shape[0])
            if x2 - x1 >= 8 and y2 - y1 >= 4:
                out.append((vehicle_bgr[y1:y2, x1:x2].copy(), float(r.confidence)))
        return out

    def read_vehicle(self, crops: list[np.ndarray]) -> PlateRead:
        """Vote over all plates found in the given views of one vehicle."""
        scores, confs, best_img, best = {}, {}, None, -1.0
        n = 0
        for crop in crops:
            for plate, dconf in self.find_plates(crop):
                text, conf = self.read_plate(plate)
                if not text:
                    continue
                n += 1
                s = conf * (1.0 if looks_pakistani(text) else 0.5)  # plate-shaped reads count double
                scores[text] = scores.get(text, 0.0) + s
                confs.setdefault(text, []).append(conf)
                if s * dconf > best:
                    best, best_img = s * dconf, plate
        if not scores:
            return PlateRead("", 0.0, False, 0)
        text = max(scores, key=scores.get)
        share = scores[text] / sum(scores.values())
        return PlateRead(text, round(share * float(np.mean(confs[text])), 3), looks_pakistani(text), n, best_img,
                         {k: round(v, 3) for k, v in scores.items()})


class PlateCollector:
    """Keeps the KEEP largest views of every tracked vehicle (cheap: plates are only read for offenders)."""

    def __init__(self, keep: int = KEEP, min_box_h: int = MIN_BOX_H, pad: float = 0.06, max_side: int = 720):
        self.keep, self.min_box_h, self.pad, self.max_side = keep, min_box_h, pad, max_side
        self.views: dict[int, list] = {}   # tid -> [(area, crop)]

    def offer(self, frame: np.ndarray, d) -> None:
        tid = getattr(d, "tid", None)
        h = d.y2 - d.y1
        if tid is None or h < self.min_box_h:
            return
        area = (d.x2 - d.x1) * h
        kept = self.views.setdefault(tid, [])
        if len(kept) >= self.keep and area <= kept[-1][0]:
            return
        H, W = frame.shape[:2]
        px, py = self.pad * (d.x2 - d.x1), self.pad * h
        x1, y1 = int(max(0, d.x1 - px)), int(max(0, d.y1 - py))
        x2, y2 = int(min(W, d.x2 + px)), int(min(H, d.y2 + py))
        crop = frame[y1:y2, x1:x2]
        s = self.max_side / max(crop.shape[:2])
        crop = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else crop.copy()
        kept.append((area, crop))
        kept.sort(key=lambda a: -a[0])
        del kept[self.keep:]

    def crops(self, tid) -> list:
        return [c for _, c in self.views.get(tid, [])]

    def drop(self, tid) -> None:
        self.views.pop(tid, None)
