"""YOLO wrapper that returns detections in project classes (Bike, LTV, HTV).

Works with the fine-tuned model (predicts Bike/LTV/HTV directly) and with a
COCO-pretrained model (baseline: motorcycle/car/bus/truck mapped).
Weights ending in .onnx run with ONNX Runtime on the CPU, without PyTorch (light web version).
"""
from __future__ import annotations

import ast
from collections import namedtuple

import numpy as np

from .classes import CLASSES, model_class_lookup

Detection = namedtuple("Detection", "x1 y1 x2 y2 cls conf")


class OnnxYolo:
    """YOLOv8 exported to ONNX, run with ONNX Runtime (CPU). No PyTorch needed: used for free web hosting."""

    def __init__(self, path, threads=2):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        self.sess = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
        self.input_name = self.sess.get_inputs()[0].name
        meta = self.sess.get_modelmeta().custom_metadata_map
        names = ast.literal_eval(meta["names"]) if "names" in meta else dict(enumerate(CLASSES))
        self.names = dict(names)
        shape = self.sess.get_inputs()[0].shape  # [1, 3, H, W]; H/W are numbers for a fixed size, text if dynamic
        self.fixed = shape[2] if isinstance(shape[2], int) else None

    def detect(self, frame, conf, iou, imgsz):
        """frame: BGR uint8. Returns xyxy (N,4), class ids (N,), scores (N,) in frame pixels."""
        import cv2

        size = self.fixed or imgsz
        h, w = frame.shape[:2]
        r = size / max(h, w)
        nw, nh = int(round(w * r)), int(round(h * r))
        img = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR) if (nw, nh) != (w, h) else frame
        if self.fixed:  # fixed-size model: pad to a square
            pw, ph = size - nw, size - nh
        else:  # dynamic model: pad only up to a multiple of 32
            pw, ph = (-nw) % 32, (-nh) % 32
        left, top = pw // 2, ph // 2
        img = cv2.copyMakeBorder(img, top, ph - top, left, pw - left, cv2.BORDER_CONSTANT, value=(114, 114, 114))
        blob = np.ascontiguousarray(img[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32) / 255.0
        out = self.sess.run(None, {self.input_name: blob})[0]  # (1, 4 + nc, N)
        p = out[0].T  # (N, 4 + nc)
        scores_all = p[:, 4:]
        cls = scores_all.argmax(1)
        sc = scores_all[np.arange(len(p)), cls]
        keep = sc >= conf
        if not keep.any():
            return np.zeros((0, 4)), np.zeros(0, int), np.zeros(0)
        p, cls, sc = p[keep], cls[keep], sc[keep]
        cx, cy, bw, bh = p[:, 0], p[:, 1], p[:, 2], p[:, 3]
        x1 = (cx - bw / 2 - left) / r
        y1 = (cy - bh / 2 - top) / r
        x2 = (cx + bw / 2 - left) / r
        y2 = (cy + bh / 2 - top) / r
        xyxy = np.stack([x1, y1, x2, y2], 1)
        xyxy[:, [0, 2]] = xyxy[:, [0, 2]].clip(0, w)
        xyxy[:, [1, 3]] = xyxy[:, [1, 3]].clip(0, h)
        wh = np.stack([xyxy[:, 0], xyxy[:, 1], xyxy[:, 2] - xyxy[:, 0], xyxy[:, 3] - xyxy[:, 1]], 1)
        idx = cv2.dnn.NMSBoxes(wh.tolist(), sc.tolist(), float(conf), float(iou))  # class-agnostic: one box per vehicle
        idx = np.array(idx, int).reshape(-1)
        return xyxy[idx], cls[idx], sc[idx]


def _iou(a, b) -> float:
    iw = min(a.x2, b.x2) - max(a.x1, b.x1)
    ih = min(a.y2, b.y2) - max(a.y1, b.y1)
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    return inter / ((a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - inter)


class VehicleDetector:
    def __init__(self, weights, conf=0.5, iou=0.5, imgsz=640, device=None, agnostic_nms=True,
                 bike_assist=None, bike_conf=0.25):
        self.onnx = str(weights).lower().endswith(".onnx")
        if self.onnx:
            self.model = OnnxYolo(weights)
        else:
            from ultralytics import YOLO

            self.model = YOLO(str(weights))
        self.weights = str(weights)
        self.lookup = model_class_lookup(self.model.names)
        if not self.lookup:
            raise ValueError(f"{weights}: model classes {self.model.names} map to none of {CLASSES}")
        self.is_baseline = not any(str(n) in CLASSES for n in self.model.names.values())
        self.conf, self.iou, self.imgsz, self.device = conf, iou, imgsz, device
        # one box per vehicle even if two classes both fire (e.g. LTV vs HTV on a pickup)
        self.agnostic_nms = agnostic_nms
        self._classes = sorted(self.lookup)
        # Bike assist: the stock COCO model (class 3 = motorcycle) adds Bike boxes the fine-tuned model misses
        # on new cameras (Bike has few training examples). Only for .pt models that are not the COCO baseline.
        self.assist, self.bike_conf = None, bike_conf
        if bike_assist and not self.onnx and not self.is_baseline:
            from ultralytics import YOLO

            self.assist = YOLO(str(bike_assist))

    cpu_fallback = False  # True once the GPU ran out of memory and detection moved to the CPU

    def predict_raw(self, frame, conf=None):
        if self.onnx:
            raise NotImplementedError("predict_raw is only for .pt models (used by the training/evaluation scripts)")
        kw = dict(conf=self.conf if conf is None else conf, iou=self.iou, imgsz=self.imgsz, classes=self._classes,
                  agnostic_nms=self.agnostic_nms, verbose=False)
        try:
            return self.model.predict(frame, device=self.device, **kw)[0]
        except RuntimeError as e:  # torch.OutOfMemoryError is a RuntimeError
            if "out of memory" not in str(e).lower() or str(self.device) == "cpu":
                raise
            # another program holds the GPU memory (e.g. a local LLM server): keep working on the CPU, slower
            import torch

            torch.cuda.empty_cache()
            print("WARNING: the GPU is out of memory (another program is using it) - detection continues on the CPU.")
            self.device, self.cpu_fallback = "cpu", True
            return self.model.predict(frame, device="cpu", **kw)[0]

    def __call__(self, frame, conf=None) -> list:
        if self.onnx:
            xyxy, cls, confs = self.model.detect(frame, self.conf if conf is None else conf, self.iou, self.imgsz)
            return [
                Detection(float(b[0]), float(b[1]), float(b[2]), float(b[3]), self.lookup[int(c)], float(p))
                for b, c, p in zip(xyxy, cls, confs)
                if int(c) in self.lookup
            ]
        boxes = self.predict_raw(frame, conf).boxes
        dets = []
        if boxes is not None and len(boxes):
            xyxy = boxes.xyxy.cpu().numpy()
            cls = boxes.cls.cpu().numpy().astype(int)
            confs = boxes.conf.cpu().numpy()
            dets = [
                Detection(float(b[0]), float(b[1]), float(b[2]), float(b[3]), self.lookup[c], float(p))
                for b, c, p in zip(xyxy, cls, confs)
                if c in self.lookup
            ]
        return self._add_bikes(frame, dets) if self.assist is not None else dets

    def _add_bikes(self, frame, dets):
        """Add COCO motorcycle boxes as Bike; they replace any overlapping box of our own model (IoU > 0.5)."""
        r = self.assist.predict(frame, conf=self.bike_conf, iou=self.iou, imgsz=max(self.imgsz, 1600), classes=[3],
                                device=self.device, verbose=False)[0].boxes
        if r is None or len(r) == 0:
            return dets
        out = list(dets)
        for b, p in zip(r.xyxy.cpu().numpy(), r.conf.cpu().numpy()):
            m = Detection(float(b[0]), float(b[1]), float(b[2]), float(b[3]), "Bike", float(p))
            same = [d for d in out if _iou(d, m) > 0.5]
            if any(d.cls == "Bike" and d.conf >= m.conf for d in same):
                continue  # our model already has this Bike
            out = [d for d in out if d not in same] + [m]
        return out
