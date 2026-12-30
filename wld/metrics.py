"""Metrics: detection AP / precision / recall / confusion matrix, and
violation-event matching for the system-level evaluation."""
from __future__ import annotations

import numpy as np

_trapz = getattr(np, "trapezoid", None) or np.trapz
IOU_THRESHOLDS = np.round(np.arange(0.5, 0.96, 0.05), 2)


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU between boxes a (N,4) and b (M,4) in xyxy pixels."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    tl = np.maximum(a[:, None, :2], b[None, :, :2])
    br = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(br - tl, 0, None).prod(axis=2)
    area_a = (a[:, 2:] - a[:, :2]).prod(axis=1)
    area_b = (b[:, 2:] - b[:, :2]).prod(axis=1)
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


def ap_from_pr(recall: np.ndarray, precision: np.ndarray) -> float:
    """101-point interpolated AP (same method as COCO / Ultralytics)."""
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([1.0], precision, [0.0]))
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    x = np.linspace(0, 1, 101)
    return float(_trapz(np.interp(x, mrec, mpre), x))


def evaluate_detections(gt: dict, preds: dict, num_classes: int, conf_thr: float = 0.5) -> dict:
    """gt:    {image: (classes (n,), boxes (n,4))}
    preds: {image: (classes (m,), confs (m,), boxes (m,4))}  -- use a low conf (0.001) for AP

    Returns per-class AP50, AP50-95 and precision/recall/F1 at `conf_thr` (IoU 0.5).
    """
    nt = len(IOU_THRESHOLDS)
    confs = [[] for _ in range(num_classes)]
    tps = [[] for _ in range(num_classes)]
    n_gt = np.zeros(num_classes, int)
    for img in set(gt) | set(preds):
        gc, gb = gt.get(img, (np.zeros(0, int), np.zeros((0, 4))))
        pc, pconf, pb = preds.get(img, (np.zeros(0, int), np.zeros(0), np.zeros((0, 4))))
        for c in range(num_classes):
            gbc = gb[gc == c]
            n_gt[c] += len(gbc)
            m = pc == c
            if not m.any():
                continue
            order = np.argsort(-pconf[m])
            pbc, cc = pb[m][order], pconf[m][order]
            ious = box_iou(pbc, gbc)
            tp = np.zeros((len(pbc), nt), bool)
            if ious.shape[1]:
                for ti, thr in enumerate(IOU_THRESHOLDS):
                    taken = np.zeros(len(gbc), bool)
                    for i in range(len(pbc)):
                        cand = np.where((ious[i] >= thr) & ~taken)[0]
                        if cand.size:
                            j = cand[np.argmax(ious[i, cand])]
                            taken[j], tp[i, ti] = True, True
            confs[c].append(cc)
            tps[c].append(tp)

    per_class = []
    for c in range(num_classes):
        res = {"n_gt": int(n_gt[c]), "AP50": 0.0, "AP50_95": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0}
        if confs[c] and n_gt[c]:
            cc = np.concatenate(confs[c])
            tp = np.vstack(tps[c])
            order = np.argsort(-cc)
            cc, tp = cc[order], tp[order]
            tpc = np.cumsum(tp, axis=0)
            fpc = np.cumsum(~tp, axis=0)
            recall = tpc / n_gt[c]
            precision = tpc / (tpc + fpc)
            aps = [ap_from_pr(recall[:, i], precision[:, i]) for i in range(nt)]
            res["AP50"], res["AP50_95"] = aps[0], float(np.mean(aps))
            k = int((cc >= conf_thr).sum())
            if k:
                p, r = tpc[k - 1, 0] / k, tpc[k - 1, 0] / n_gt[c]
                res.update(precision=float(p), recall=float(r), f1=float(2 * p * r / (p + r + 1e-9)))
        per_class.append(res)
    valid = [r for r in per_class if r["n_gt"]]
    mean = lambda key: float(np.mean([r[key] for r in valid])) if valid else 0.0  # noqa: E731
    return {
        "per_class": per_class,
        "mAP50": mean("AP50"), "mAP50_95": mean("AP50_95"),
        "precision": mean("precision"), "recall": mean("recall"), "f1": mean("f1"),
        "conf_thr": conf_thr,
    }


def confusion_matrix(gt: dict, preds: dict, num_classes: int, conf_thr=0.5, iou_thr=0.5) -> np.ndarray:
    """Rows = true class (+ 'background' = false detections), cols = predicted class (+ 'missed').

    Boxes are matched ignoring class, so LTV<->HTV mix-ups show up off the diagonal.
    """
    bg = num_classes
    cm = np.zeros((num_classes + 1, num_classes + 1), int)
    for img in set(gt) | set(preds):
        gc, gb = gt.get(img, (np.zeros(0, int), np.zeros((0, 4))))
        pc, pconf, pb = preds.get(img, (np.zeros(0, int), np.zeros(0), np.zeros((0, 4))))
        keep = pconf >= conf_thr
        pc, pb = pc[keep], pb[keep]
        ious = box_iou(gb, pb)
        g_used, p_used = set(), set()
        if ious.size:
            pairs = np.argwhere(ious >= iou_thr)
            for gi, pi in sorted(pairs, key=lambda x: -ious[x[0], x[1]]):
                if gi in g_used or pi in p_used:
                    continue
                g_used.add(gi)
                p_used.add(pi)
                cm[gc[gi], pc[pi]] += 1
        for gi in range(len(gc)):
            if gi not in g_used:
                cm[gc[gi], bg] += 1
        for pi in range(len(pc)):
            if pi not in p_used:
                cm[bg, pc[pi]] += 1
    return cm


def match_events(pred: list, gt: list, tolerance_s: float = 2.0):
    """One-to-one matching of predicted violation events to ground-truth violations.

    Each item: dict with video, lane, start_s, end_s. A pair can match when the
    video and lane agree and the time intervals overlap (gt widened by tolerance).
    Returns (matches [(pred_i, gt_j)], unmatched_pred, unmatched_gt).
    """
    cands = []
    for i, p in enumerate(pred):
        for j, g in enumerate(gt):
            if str(p["video"]) != str(g["video"]) or int(p["lane"]) != int(g["lane"]):
                continue
            overlap = min(float(p["end_s"]), float(g["end_s"]) + tolerance_s) - max(float(p["start_s"]), float(g["start_s"]) - tolerance_s)
            if overlap >= 0:
                cands.append((overlap, i, j))
    used_p, used_g, matches = set(), set(), []
    for _, i, j in sorted(cands, reverse=True):
        if i not in used_p and j not in used_g:
            used_p.add(i)
            used_g.add(j)
            matches.append((i, j))
    return (matches,
            [i for i in range(len(pred)) if i not in used_p],
            [j for j in range(len(gt)) if j not in used_g])


def prf(tp: int, fp: int, fn: int) -> dict:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {"precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0}
