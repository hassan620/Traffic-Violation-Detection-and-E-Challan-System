"""Multi-object tracking metrics: CLEAR-MOT (MOTA, ID switches, MT/ML, fragments) and identity metrics (IDF1).

Follows the definitions used by the MOTChallenge / py-motmetrics tools:
  * Bernardin & Stiefelhagen 2008, "Evaluating multiple object tracking performance: the CLEAR MOT metrics"
  * Ristani et al. 2016, "Performance measures and a data set for multi-target, multi-camera tracking" (IDF1)
It is written out here (about 100 lines) because py-motmetrics does not run with NumPy 2 / pandas 3.

A predicted box matches an annotated box when IoU >= 0.5 (the UA-DETRAC / MOTChallenge threshold).
"""
from __future__ import annotations

import numpy as np

from .metrics import box_iou


def _assign(cost: np.ndarray):
    from ultralytics.utils.ops import linear_sum_assignment  # SciPy-compatible, works without SciPy

    if cost.size == 0:
        return np.zeros(0, int), np.zeros(0, int)
    return linear_sum_assignment(cost)


def _frame_arrays(items):
    """[(id, (x1, y1, x2, y2))] -> (ids (n,), boxes (n, 4))."""
    if not items:
        return np.zeros(0, int), np.zeros((0, 4))
    ids = np.array([i for i, _ in items], int)
    boxes = np.array([b for _, b in items], float).reshape(-1, 4)
    return ids, boxes


def evaluate_mot(gt: dict, pred: dict, iou_thr: float = 0.5) -> dict:
    """gt / pred: {frame index: [(object id, (x1, y1, x2, y2))]}. Returns a dict of metrics."""
    frames = sorted(set(gt) | set(pred))
    last_match: dict = {}              # gt id -> pred id it was last matched to (CLEAR-MOT mapping)
    tp = fp = fn = idsw = 0
    iou_sum = 0.0
    gt_len: dict = {}                  # gt id -> frames present
    gt_hit: dict = {}                  # gt id -> frames matched
    gt_seq: dict = {}                  # gt id -> list of matched flags over its frames (for fragments)
    pr_len: dict = {}
    pair_frames: dict = {}             # (gt id, pred id) -> frames with IoU >= thr (identity metrics)

    for f in frames:
        gids, gb = _frame_arrays(gt.get(f, []))
        pids, pb = _frame_arrays(pred.get(f, []))
        iou = box_iou(gb, pb)
        valid = iou >= iou_thr
        for g in gids:
            gt_len[g] = gt_len.get(g, 0) + 1
        for p in pids:
            pr_len[p] = pr_len.get(p, 0) + 1
        for gi, pj in zip(*np.nonzero(valid)):
            key = (gids[gi], pids[pj])
            pair_frames[key] = pair_frames.get(key, 0) + 1

        g_used = np.zeros(len(gids), bool)
        p_used = np.zeros(len(pids), bool)
        matches = []
        # 1) keep last frame's correspondences that are still valid
        pos = {p: j for j, p in enumerate(pids)}
        for gi, g in enumerate(gids):
            j = pos.get(last_match.get(g))
            if j is not None and not p_used[j] and valid[gi, j]:
                g_used[gi] = p_used[j] = True
                matches.append((gi, j, False))
        # 2) optimal assignment (max IoU) for the rest
        gi_free, pj_free = np.nonzero(~g_used)[0], np.nonzero(~p_used)[0]
        if len(gi_free) and len(pj_free):
            sub = iou[np.ix_(gi_free, pj_free)]
            cost = np.where(sub >= iou_thr, 1.0 - sub, 1e6)
            rows, cols = _assign(cost)
            for r, c in zip(rows, cols):
                if sub[r, c] >= iou_thr:
                    gi, j = gi_free[r], pj_free[c]
                    g_used[gi] = p_used[j] = True
                    g = gids[gi]
                    switch = g in last_match and last_match[g] != pids[j]
                    matches.append((gi, j, switch))
        for gi, j, switch in matches:
            g = gids[gi]
            last_match[g] = pids[j]
            tp += 1
            idsw += int(switch)
            iou_sum += iou[gi, j]
            gt_hit[g] = gt_hit.get(g, 0) + 1
        for gi, g in enumerate(gids):
            gt_seq.setdefault(g, []).append(bool(g_used[gi]))
        fn += int((~g_used).sum())
        fp += int((~p_used).sum())

    n_gt = tp + fn
    n_pred = tp + fp
    # identity metrics: best one-to-one assignment of whole trajectories (maximises frames matched with the same id)
    gid_list, pid_list = sorted(gt_len), sorted(pr_len)
    gi_of = {g: i for i, g in enumerate(gid_list)}
    pj_of = {p: j for j, p in enumerate(pid_list)}
    overlap = np.zeros((len(gid_list), len(pid_list)))
    for (g, p), n in pair_frames.items():
        overlap[gi_of[g], pj_of[p]] = n
    rows, cols = _assign(-overlap)
    idtp = float(overlap[rows, cols].sum()) if len(rows) else 0.0

    ratios = {g: gt_hit.get(g, 0) / n for g, n in gt_len.items()}
    frag = 0
    for seq in gt_seq.values():
        tracked = [i for i, s in enumerate(seq) if s]
        if tracked:
            seq = seq[tracked[0]:tracked[-1] + 1]
            frag += sum(1 for a, b in zip(seq, seq[1:]) if a and not b)
    safe = lambda a, b: a / b if b else 0.0  # noqa: E731
    return {
        "MOTA": 1.0 - safe(fn + fp + idsw, n_gt),
        "IDF1": safe(2 * idtp, n_gt + n_pred),
        "IDP": safe(idtp, n_pred),
        "IDR": safe(idtp, n_gt),
        "MOTP_iou": safe(iou_sum, tp),
        "precision": safe(tp, n_pred),
        "recall": safe(tp, n_gt),
        "ID_switches": idsw,
        "fragments": frag,
        "FP": fp, "FN": fn, "TP": tp,
        "gt_boxes": n_gt, "pred_boxes": n_pred,
        "gt_tracks": len(gt_len), "pred_tracks": len(pr_len),
        "mostly_tracked": sum(r >= 0.8 for r in ratios.values()),
        "mostly_lost": sum(r < 0.2 for r in ratios.values()),
    }


def summarise(results: list[dict]) -> dict:
    """Combine per-sequence results the way MOTChallenge does: add up the counts, then recompute the ratios."""
    keys = ("FP", "FN", "TP", "ID_switches", "fragments", "gt_boxes", "pred_boxes", "gt_tracks", "pred_tracks",
            "mostly_tracked", "mostly_lost")
    tot = {k: sum(r[k] for r in results) for k in keys}
    idtp = sum(r["IDF1"] * (r["gt_boxes"] + r["pred_boxes"]) / 2 for r in results)
    iou_sum = sum(r["MOTP_iou"] * r["TP"] for r in results)
    safe = lambda a, b: a / b if b else 0.0  # noqa: E731
    tot.update(
        MOTA=1.0 - safe(tot["FN"] + tot["FP"] + tot["ID_switches"], tot["gt_boxes"]),
        IDF1=safe(2 * idtp, tot["gt_boxes"] + tot["pred_boxes"]),
        IDP=safe(idtp, tot["pred_boxes"]),
        IDR=safe(idtp, tot["gt_boxes"]),
        MOTP_iou=safe(iou_sum, tot["TP"]),
        precision=safe(tot["TP"], tot["pred_boxes"]),
        recall=safe(tot["TP"], tot["gt_boxes"]),
    )
    return tot
