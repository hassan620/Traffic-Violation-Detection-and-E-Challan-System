"""Automatic lane detection for a fixed camera, learnt from the traffic itself.

How it works
  1. Watch the video: detect vehicles and follow each one for a few frames
     (simple IoU matching; only used here, the violation logic stays tracking-free).
  2. Each followed vehicle draws a short straight path. On a straight road all
     these paths point at one vanishing point (VP); it is found by robust
     least squares.
  3. Seen from the VP, every lane is a wedge. Each vehicle's anchor (bottom-centre
     of its box, the same point the violation check uses) is projected along its
     ray from the VP down to the bottom image row: vehicles of one lane land on
     the same spot, whatever their distance from the camera.
  4. Paths are split by direction (coming toward / going away from the camera).
     For each direction the projected positions are clustered (kernel density
     peaks, with the lane width learnt from vehicle widths); boundaries are put
     midway between neighbouring lane centres, and empty lanes between busy
     ones are filled in.
  5. Lanes are numbered from the kerb (lane 1 = slow lane) using the driving side,
     and the first `open_lanes` lanes allow every class, the rest LTV only.

Needs enough moving traffic (about 30+ followed vehicles per direction gives
stable lanes) and a roughly straight road.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .classes import CLASSES
from .lanes import Lane, LaneLayout, rule_text
from .metrics import box_iou

DIRECTIONS = {"coming": "C", "going": "G"}  # toward / away from the camera
# which traffic gets lanes: one way (lanes L1..LN of that direction only, the other carriageway is ignored) or both
DIRECTION_MODES = ("coming", "going", "both")
DIRECTION_LABEL = {"coming": "coming toward the camera", "going": "going away from the camera", "both": "both directions"}


@dataclass
class Track:
    frames: list = field(default_factory=list)
    anchors: list = field(default_factory=list)  # (x, y) bottom-centre
    boxes: list = field(default_factory=list)  # (x1, y1, x2, y2)
    classes: list = field(default_factory=list)  # Bike / LTV / HTV per detection
    box: np.ndarray | None = None
    miss: int = 0


@dataclass
class AutoLaneResult:
    layout: LaneLayout
    meta: dict
    tracks: list
    frame: np.ndarray  # reference frame for the preview


# ---------------------------------------------------------------- 1. tracks
def collect_tracks(video, detector, max_seconds=120.0, stride=2, iou_thr=0.3, max_miss=2, progress=None):
    """Detect vehicles on every `stride`-th frame and link them into short tracks."""
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {video}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    fps = fps if 1 < (fps or 0) < 241 else 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    last = min(total, int(max_seconds * fps)) if total else int(max_seconds * fps)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    active, done, ref, samples = [], [], None, []
    # ~25 frames spread over the clip; their median is the empty road (vehicles move, the road doesn't)
    bg_idx = {int(i) // stride * stride for i in np.linspace(0, max(last - 1, 0), 25)}
    idx = -1
    while idx + 1 < last:
        ok = cap.grab()
        if not ok:
            break
        idx += 1
        if idx % stride:
            continue
        ok, frame = cap.retrieve()
        if not ok:
            break
        if idx in bg_idx:
            samples.append(frame)
        dets = detector(frame)
        boxes = np.array([[d.x1, d.y1, d.x2, d.y2] for d in dets], float).reshape(-1, 4)
        matched_t, matched_d = set(), set()
        if active and len(boxes):
            ious = box_iou(np.array([t.box for t in active]), boxes)
            for ti, di in sorted(np.argwhere(ious >= iou_thr), key=lambda p: -ious[p[0], p[1]]):
                if ti in matched_t or di in matched_d:
                    continue
                matched_t.add(ti)
                matched_d.add(di)
                _extend(active[ti], idx, boxes[di], dets[di].cls)
        still = []
        for ti, t in enumerate(active):
            if ti not in matched_t:
                t.miss += 1
            (done if t.miss > max_miss else still).append(t)
        active = still
        for di in range(len(boxes)):
            if di not in matched_d:
                t = Track()
                _extend(t, idx, boxes[di], dets[di].cls)
                active.append(t)
        if progress:
            progress(idx + 1, last)
    cap.release()
    done += active
    background = np.median(np.stack(samples), axis=0).astype(np.uint8) if samples else None
    return [t for t in done if len(t.anchors) >= 5], background, (w, h), fps


def _extend(t: Track, idx, box, cls="LTV"):
    t.box, t.miss = box, 0
    t.frames.append(idx)
    t.anchors.append(((box[0] + box[2]) / 2, box[3]))
    t.boxes.append(tuple(box))
    t.classes.append(cls)


# ---------------------------------------------------------------- 2. geometry
def _track_lines(tracks, h):
    """Direction, centroid and extent of each track that really moves in a straight line."""
    lines = []
    for t in tracks:
        p = np.asarray(t.anchors, float)
        c = p.mean(axis=0)
        _, s, vt = np.linalg.svd(p - c, full_matrices=False)
        d = vt[0]
        proj = (p - c) @ d
        extent = proj.max() - proj.min()
        resid = np.sqrt(np.mean(((p - c) @ np.array([-d[1], d[0]])) ** 2))
        if extent < max(15.0, 0.03 * h) or resid > max(4.0, 0.08 * extent):
            continue
        if (p[-1] - p[0]) @ d < 0:  # orient along the motion
            d = -d
        lines.append({"track": t, "dir": d, "centroid": c, "extent": extent, "pts": p})
    return lines


def _vanishing_point(lines):
    """Robust least-squares point closest to all track lines (Huber IRLS)."""
    n = np.array([[-l["dir"][1], l["dir"][0]] for l in lines])
    c = np.einsum("ij,ij->i", n, np.array([l["centroid"] for l in lines]))
    base_w = np.array([l["extent"] for l in lines])
    w = base_w.copy()
    v = None
    for _ in range(15):
        a = (n * w[:, None]).T @ n
        b = (n * w[:, None]).T @ c
        ev = np.linalg.eigvalsh(a)
        if ev[0] <= 1e-9 * ev[1]:
            return None, ev
        v = np.linalg.solve(a, b)
        r = np.abs(n @ v - c)
        s = 1.4826 * np.median(r) + 1e-6
        w = base_w * np.minimum(1.0, 1.5 * s / np.maximum(r, 1e-9))
    return v, np.linalg.eigvalsh((n * w[:, None]).T @ n)


class _Geometry:
    """Maps image points to the lateral coordinate u = x where the point's lane line meets the bottom row."""

    def __init__(self, vp, road_dir, h):
        self.vp, self.t, self.h = vp, road_dir, float(h)

    def u(self, x, y):
        if self.vp is not None:
            vx, vy = self.vp
            return vx + (x - vx) * (self.h - vy) / np.maximum(y - vy, 1e-3)
        return x + (self.h - y) * self.t[0] / self.t[1]

    def x_at(self, u, y):
        if self.vp is not None:
            vx, vy = self.vp
            return vx + (u - vx) * (y - vy) / (self.h - vy)
        return u - (self.h - y) * self.t[0] / self.t[1]

    def scale(self, y):
        """Pixels at row y per pixel at the bottom row (for box widths)."""
        if self.vp is not None:
            return (y - self.vp[1]) / (self.h - self.vp[1])
        return 1.0


# ---------------------------------------------------------------- 3. clustering
def _kde_peaks(u, wts, bw, rel=0.06):
    lo, hi = u.min() - 3 * bw, u.max() + 3 * bw
    grid = np.linspace(lo, hi, 3000)
    dens = (wts[None, :] * np.exp(-0.5 * ((grid[:, None] - u[None, :]) / bw) ** 2)).sum(axis=1)
    i = np.where((dens[1:-1] > dens[:-2]) & (dens[1:-1] >= dens[2:]) & (dens[1:-1] >= rel * dens.max()))[0] + 1
    return grid[i], dens[i]


LANE_PER_BOX = 1.35  # lane width / median vehicle box width (measured 1.2-1.7 on the test videos)


def _width_prior(lines, geo, near=0.2):
    """Expected lane width at the bottom row, from the vehicles' box widths (near ones only)."""
    bw = [(b[2] - b[0]) / geo.scale(b[3]) for l in lines for b in l["track"].boxes if geo.scale(b[3]) >= near]
    if not bw:
        bw = [(b[2] - b[0]) / max(geo.scale(b[3]), 0.05) for l in lines for b in l["track"].boxes]
    return LANE_PER_BOX * float(np.median(bw))


def _lane_period(u, wts, prior):
    """Lane spacing from the data: positions of equally spaced lanes repeat every `w`.

    Score(w) = |weighted mean of exp(2*pi*i*u/w)| is high at the true spacing (and
    at w/2, w/3 ...). It is multiplied by how plausible w is for the vehicle size
    (log-normal around `prior`), which rules out those fractions and multiples.
    """
    cand = np.linspace(0.4 * prior, 2.0 * prior, 800)
    score = np.abs((wts[None, :] * np.exp(2j * np.pi * u[None, :] / cand[:, None])).sum(axis=1)) / wts.sum()
    plaus = np.exp(-0.5 * (np.log(cand / prior) / 0.25) ** 2)
    return float(cand[np.argmax(score * plaus)])


def _lane_centres(u, wts, width_prior):
    width = _lane_period(u, wts, width_prior) if len(u) >= 4 else width_prior
    peaks, dens = _kde_peaks(u, wts, 0.22 * width)
    order = np.argsort(-dens)  # strongest first; drop peaks too close to a stronger one
    keep = []
    for i in order:
        if all(abs(peaks[i] - peaks[k]) >= 0.6 * width for k in keep):
            keep.append(i)
    centres = np.sort(peaks[keep])
    if len(centres) >= 2:
        spacing = float(np.median(np.diff(centres)))
        if 0.75 * width <= spacing <= 1.33 * width:  # refine only when the clusters agree
            width = spacing
    if len(centres) >= 2:
        # a gap wider than ~2.5 lanes is a separator (green belt, service road), not empty lanes:
        # keep the busiest connected block of lanes = the main carriageway
        blocks, cur = [], [centres[0]]
        for a, b in zip(centres[:-1], centres[1:]):
            if b - a > 2.6 * width:
                blocks.append(cur)
                cur = []
            cur.append(b)
        blocks.append(cur)
        support = [sum(wts[np.abs(u - c) < width / 2].sum() for c in blk) for blk in blocks]
        centres = np.array(blocks[int(np.argmax(support))])
    filled = [centres[0]] if len(centres) else []
    for a, b in zip(centres[:-1], centres[1:]):  # lanes nobody used in between
        k = int(round((b - a) / width))
        filled += [a + (b - a) * j / k for j in range(1, k)] + [b]
    return np.array(filled), width


# ---------------------------------------------------------------- 4. lanes
def _kerb_order(centres, tdir, geo, y_mid, driving_side):
    """Indices of `centres` from the kerb (slow lane) outwards for traffic moving along tdir."""
    kerb = np.array([-tdir[1], tdir[0]]) if driving_side == "right" else np.array([tdir[1], -tdir[0]])
    return np.argsort([-(geo.x_at(c, y_mid) * kerb[0] + y_mid * kerb[1]) for c in centres])


def _lanes_from_markings(bg, geo, lines, groups, driving_side, w, h):
    """Sparse traffic: lane boundaries = painted lines pointing at the vanishing point."""
    ys = np.concatenate([l["pts"][:, 1] for l in lines])
    y_top = float(np.percentile(ys, 5))
    if geo.vp is not None:
        y_top = max(y_top, geo.vp[1] + 0.06 * h)
    track_u = {g: np.array([np.median(geo.u(l["pts"][:, 0], l["pts"][:, 1])) for l in gl]) for g, gl in groups.items()}
    all_u = np.concatenate([v for v in track_u.values() if len(v)])
    # bright thin lines on the road (contrast-boosted, so faint paint on a hazy day still shows)
    gray = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(cv2.cvtColor(bg, cv2.COLOR_BGR2GRAY))
    k = max(9, (w // 60) | 1)
    top = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    yy, xx = np.mgrid[0:h, 0:w]
    uu = geo.u(xx.astype(float), yy.astype(float))
    road = (yy > y_top) & (uu > all_u.min() - 0.12 * w) & (uu < all_u.max() + 0.12 * w)  # where vehicles drove, a bit wider
    thr = float(np.percentile(top[road], 92))
    mask = ((top > thr) & road).astype(np.uint8) * 255
    segs = cv2.HoughLinesP(mask, 1, np.pi / 180, 12, minLineLength=max(8, h // 60), maxLineGap=max(8, h // 30))
    us, ws = [], []
    for x1, y1, x2, y2 in (segs.reshape(-1, 4) if segs is not None else []):  # OpenCV 4: (N,1,4), 5: (N,4)
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        d = np.array([x2 - x1, y2 - y1], float)
        ray = np.array([mx, my]) - geo.vp if geo.vp is not None else geo.t
        L = np.linalg.norm(d)
        if L < 1 or abs(d @ ray) / (L * np.linalg.norm(ray) + 1e-9) < np.cos(np.radians(4)):
            continue  # not along the road
        us.append(float(geo.u(mx, my)))
        ws.append(L / max(float(geo.scale(my)), 0.05))
    if len(us) < 3:
        return [], {}
    us, ws = np.array(us), np.array(ws)
    peaks, dens = _kde_peaks(us, ws, 0.012 * w, rel=0.08)
    if len(peaks) < 2:
        return [], {}
    # lane width: from vehicle widths, refined by the regular spacing of the painted lines
    width = _lane_period(us, ws, _width_prior(lines, geo))

    def chain(cands, start, step):
        """From `start`, keep the painted line about one lane width further out, then the next..."""
        out, cur = [start], start
        while True:
            nxt = [p for p in cands if 0.7 * width <= (p - cur) * step <= 1.35 * width]
            nxt2 = [p for p in cands if 1.7 * width <= (p - cur) * step <= 2.3 * width]  # one faded line
            if nxt:
                cur = min(nxt, key=lambda p: abs(abs(p - cur) - width))
            elif nxt2:
                cur = min(nxt2, key=lambda p: abs(abs(p - cur) - 2 * width))
                out.append((out[-1] + cur) / 2)
            else:
                return sorted(out)
            out.append(cur)

    busy = [g for g in track_u if len(track_u[g])]
    if len(busy) == 2:  # two carriageways: start at the median, work outwards on each side
        lo_g, hi_g = sorted(busy, key=lambda g: np.median(track_u[g]))
        split = (np.percentile(track_u[lo_g], 90) + np.percentile(track_u[hi_g], 10)) / 2
        left = [p for p in peaks if p < split]
        right = [p for p in peaks if p >= split]
        bounds_sets = []
        if left:
            bounds_sets.append(chain(left, max(left), -1))
        if right:
            bounds_sets.append(chain(right, min(right), +1))
    else:
        strongest = peaks[int(np.argmax(dens))]
        bounds_sets = [sorted(set(chain(list(peaks), strongest, -1)) | set(chain(list(peaks), strongest, +1)))]
    intervals = [(a, b) for bs in bounds_sets for a, b in zip(bs[:-1], bs[1:])]
    if not intervals:
        return [], {}

    # direction of each lane from the few vehicles that did pass
    votes = np.zeros(len(intervals))
    for gname, gl in groups.items():
        for l in gl:
            u = np.median(geo.u(l["pts"][:, 0], l["pts"][:, 1]))
            for i, (a, b) in enumerate(intervals):
                if a <= u < b:
                    votes[i] += 1 if gname == "coming" else -1
    centres = np.array([(a + b) / 2 for a, b in intervals])
    split_scores = [(votes[:s] > 0).sum() + (votes[s:] < 0).sum() for s in range(len(intervals) + 1)]
    split_rev = [(votes[:s] < 0).sum() + (votes[s:] > 0).sum() for s in range(len(intervals) + 1)]
    if max(split_scores) >= max(split_rev):
        s = int(np.argmax(split_scores))
        dirs = ["coming"] * s + ["going"] * (len(intervals) - s)
    else:
        s = int(np.argmax(split_rev))
        dirs = ["going"] * s + ["coming"] * (len(intervals) - s)

    lanes_out, meta = [], {}
    for gname in ("coming", "going"):
        idx = [i for i, d in enumerate(dirs) if d == gname]
        if not idx:
            continue
        gl = groups[gname] or groups["going" if gname == "coming" else "coming"]
        tdir = np.median([l["dir"] for l in gl], axis=0)
        tdir = tdir / np.linalg.norm(tdir) * (1 if groups[gname] else -1)
        order = _kerb_order(centres[idx], tdir, geo, (y_top + h) / 2, driving_side)
        for rank, j in enumerate(order, start=1):
            i = idx[j]
            lanes_out.append({"dir": gname, "rank": rank, "u": intervals[i], "y_top": y_top, "tracks": int(abs(votes[i]))})
        meta[gname] = {"vehicles_followed": len(groups[gname]), "lanes": len(idx), "lane_width_px_bottom_row": round(width, 1)}
    return lanes_out, meta


def _traffic_only(gl, geo, near=0.2, slow=0.35):
    """Keep vehicles that drive with the traffic, and give each one lane position u.

    - u comes only from points not too close to the vanishing point (there a pixel
      of box jitter becomes a large error at the bottom row);
    - vehicles much slower than the others in their direction (parked cars,
      service road, bicycles on the pavement) are dropped.
    """
    out = []
    for l in gl:
        cls = l["track"].classes
        if cls and max(set(cls), key=cls.count) == "Bike":
            continue  # bikes ride at road edges / on the pavement: they don't mark lanes
        p = l["pts"]
        s = np.asarray(geo.scale(p[:, 1]), float) * np.ones(len(p))
        ok = s >= near
        if ok.sum() < 3:
            continue
        frames = np.asarray(l["track"].frames, float)
        dist = np.linalg.norm(np.diff(p, axis=0), axis=1) / np.maximum(s[1:], 0.05)  # ground-plane-ish distance
        l = dict(l, u=float(np.median(geo.u(p[ok, 0], p[ok, 1]))), speed=dist.sum() / max(frames[-1] - frames[0], 1))
        out.append(l)
    if len(out) >= 4:
        v = np.median([l["speed"] for l in out])
        out = [l for l in out if l["speed"] >= slow * v]
    return out


def estimate_lanes(tracks, frame_size, driving_side="right", open_lanes=2, grace_seconds=10.0,
                   min_tracks=8, name="auto", background=None, direction="both") -> tuple[LaneLayout, dict]:
    """Lanes from traffic; falls back to painted lane markings when traffic is too sparse.

    direction = "coming" / "going": one-way - only lanes of that direction, named L1.. from the kerb; vehicles on
    the other carriageway still help to find the road's vanishing point but get no lanes. "both" = C1.. and G1..
    """
    if direction not in DIRECTION_MODES:
        raise ValueError(f"direction must be one of {DIRECTION_MODES}")
    w, h = frame_size
    lines = _track_lines(tracks, h)
    if len(lines) < 4:
        raise ValueError(f"only {len(lines)} moving vehicles could be followed - need at least 4 to find the road "
                         "direction. Use a longer/busier video, lower the confidence, or draw lanes by hand "
                         "(scripts/10_draw_lanes.py).")
    vp, ev = _vanishing_point(lines)
    anchors_y = np.concatenate([l["pts"][:, 1] for l in lines])
    mode = "vanishing-point"
    if vp is None or np.mean(anchors_y > vp[1] + 0.02 * h) < 0.95:
        vp, mode = None, "parallel"
    road = np.median([l["dir"] * np.sign(l["dir"][1] or 1) for l in lines], axis=0)
    road /= np.linalg.norm(road)
    if mode == "parallel" and abs(road[1]) < 0.2:
        raise ValueError("traffic moves sideways across the image - automatic lanes need a view along the road")
    geo = _Geometry(vp, road, h)

    groups = {"coming": [], "going": []}
    for l in lines:
        p = l["pts"]
        if vp is not None:
            coming = np.linalg.norm(p[-1] - vp) > np.linalg.norm(p[0] - vp)
        else:
            coming = p[-1, 1] > p[0, 1]
        groups["coming" if coming else "going"].append(l)
    groups = {g: _traffic_only(gl, geo) for g, gl in groups.items()}
    wanted = ("coming", "going") if direction == "both" else (direction,)

    lanes_out = []  # {"dir", "rank" (1 = kerb lane), "u": (left, right) at the bottom row, "y_top", "tracks"}
    meta_groups = {}
    source = "traffic"
    for gname, gl in groups.items():
        if gname not in wanted or len(gl) < min_tracks:
            continue
        u = np.array([l["u"] for l in gl])
        wts = np.array([len(l["pts"]) for l in gl], float)
        centres, width = _lane_centres(u, wts, _width_prior(gl, geo))
        if not len(centres):
            continue
        edges = np.concatenate(([centres[0] - width / 2], (centres[:-1] + centres[1:]) / 2, [centres[-1] + width / 2]))
        ys = np.concatenate([l["pts"][:, 1] for l in gl])
        y_top = float(np.percentile(ys, 8))
        if vp is not None:
            y_top = max(y_top, vp[1] + 0.06 * h)
        tdir = np.median([l["dir"] for l in gl], axis=0)
        tdir /= np.linalg.norm(tdir)
        order = _kerb_order(centres, tdir, geo, (y_top + h) / 2, driving_side)
        counts = np.histogram(u, bins=edges)[0]
        for rank, i in enumerate(order, start=1):
            lanes_out.append({"dir": gname, "rank": rank, "u": (edges[i], edges[i + 1]), "y_top": y_top,
                              "tracks": int(counts[i])})
        meta_groups[gname] = {"vehicles_followed": len(gl), "lanes": len(centres), "lane_width_px_bottom_row": round(width, 1)}

    if not lanes_out and background is not None:
        source = "lane markings (too little traffic to learn lanes from vehicles)"
        lanes_out, meta_groups = _lanes_from_markings(background, geo, lines, groups, driving_side, w, h)
        lanes_out = [l for l in lanes_out if l["dir"] in wanted]
        meta_groups = {g: v for g, v in meta_groups.items() if g in wanted}

    # geometry + direction of travel per side: lets the click tool build lanes later without re-watching
    dirs = {}
    for gname, gl in groups.items():
        if gl:
            td = np.median([l["dir"] for l in gl], axis=0)
            td /= np.linalg.norm(td)
            dirs[gname] = {"tdir": [float(td[0]), float(td[1])], "u_median": float(np.median([l["u"] for l in gl]))}
    y_top = float(np.percentile(anchors_y, 8))
    if vp is not None:
        y_top = max(y_top, float(vp[1]) + 0.06 * h)
    geom = {"vp": None if vp is None else [float(vp[0]), float(vp[1])], "road_dir": [float(road[0]), float(road[1])],
            "y_top": y_top, "frame_size": [w, h], "dirs": dirs}
    # confident only when lanes come from plenty of main-road traffic
    confident = source == "traffic" and all(g["vehicles_followed"] >= 50 and g["lanes"] <= 6 for g in meta_groups.values())
    meta = {"lanes_from": source, "confidence": "high" if confident else "low", "geometry": mode,
            "vanishing_point": geom["vp"] and [round(v, 1) for v in geom["vp"]],
            "driving_side": driving_side, "open_lanes": open_lanes, "directions": meta_groups,
            "direction_mode": direction,
            "moving_vehicles_used": len(lines), "typical_lane_time_s": None, "geom": geom}
    if not lanes_out:
        if direction != "both":
            other = "going" if direction == "coming" else "coming"
            raise LanesNotFound(
                f"could not find lanes for traffic {DIRECTION_LABEL[direction]}: only {len(groups[direction])} such "
                f"vehicles could be followed ({len(groups[other])} {DIRECTION_LABEL[other]}). Choose the other "
                "direction in the settings, or mark the lanes by hand.", meta)
        raise LanesNotFound("could not find lanes: too little traffic and no clear lane markings. "
                            "Mark the lane lines by clicking (GUI) or draw lanes with scripts/10_draw_lanes.py.", meta)
    layout, meta["lanes"] = _build_layout(lanes_out, geo, w, h, open_lanes, grace_seconds, name,
                                          one_way=direction != "both")
    return layout, meta


def geometry(geom) -> "_Geometry":
    """Image <-> lane-position mapping from a saved `geom` dict (used by the click tool)."""
    vp = None if geom["vp"] is None else np.array(geom["vp"])
    return _Geometry(vp, np.array(geom["road_dir"]), geom["frame_size"][1])


class LanesNotFound(ValueError):
    """Automatic lanes failed; `meta` still holds the geometry for the click tool."""

    def __init__(self, msg, meta):
        super().__init__(msg)
        self.meta = meta


def _build_layout(lanes_out, geo, w, h, open_lanes, grace_seconds, name, one_way=False):
    """Lane wedges (u-intervals at the bottom row, cut at y_top) -> LaneLayout with names and rules.

    one_way: a single direction -> ids 1..N and names L1..LN (no C/G prefix)."""
    _fix_overlaps(lanes_out)
    lanes, lane_meta = [], []
    for item in lanes_out:
        lid = item["rank"] if one_way else (0 if item["dir"] == "coming" else 10) + item["rank"]
        (ua, ub), yt = item["u"], item["y_top"]
        poly = np.array([[geo.x_at(ua, yt), yt], [geo.x_at(ub, yt), yt], [geo.x_at(ub, h - 1), h - 1], [geo.x_at(ua, h - 1), h - 1]])
        allowed = set(CLASSES) if item["rank"] <= open_lanes else {"LTV"}
        lname = f"L{item['rank']}" if one_way else f"{DIRECTIONS[item['dir']]}{item['rank']}"
        lanes.append(Lane(lid, poly.round().astype(np.int32), allowed, lname, item["dir"]))
        lane_meta.append({"id": lid, "name": lname, "direction": item["dir"],
                          "rule": rule_text(allowed), "vehicles_seen": item["tracks"]})
    return LaneLayout(lanes, (w, h), grace_seconds=grace_seconds, max_missed_frames=5, name=name), lane_meta


def layout_from_clicks(geom, carriageways, driving_side="right", open_lanes=2, grace_seconds=10.0, name="clicked"):
    """Lanes from lane lines clicked by the user (one click per painted line, any height).

    Each click becomes the line through it and the vanishing point; neighbouring
    lines bound one lane. Directions, kerb numbering and rules stay automatic.
    carriageways: list of click lists [[(x, y), ...], ...] (one list per carriageway).
    """
    w, h = geom["frame_size"]
    geo = _Geometry(None if geom["vp"] is None else np.array(geom["vp"]), np.array(geom["road_dir"]), h)
    dirs = geom.get("dirs", {})
    cws = []
    for clicks in carriageways:
        if len(clicks) >= 2:
            us = sorted(float(geo.u(x, y)) for x, y in clicks)
            cws.append((us, (us[0] + us[-1]) / 2))
    if not cws:
        raise ValueError("click at least 2 lines (the two edges of one lane)")
    # which direction does each carriageway carry?
    mids = [mid for _, mid in cws]
    if len(cws) == 2 and len(dirs) == 2:  # left-to-right order of the carriageways = order of the traffic seen
        by_u = sorted(dirs, key=lambda g: dirs[g]["u_median"])
        names = [by_u[0], by_u[1]] if mids[0] < mids[1] else [by_u[1], by_u[0]]
    else:  # nearest observed traffic; a second carriageway gets the other direction
        names = [min(dirs, key=lambda g: abs(dirs[g]["u_median"] - m)) if dirs else "coming" for m in mids]
        if len(cws) == 2 and names[0] == names[1]:
            far = int(np.argmax([abs(dirs[names[0]]["u_median"] - m) if dirs else 0 for m in mids]))
            names[far] = "going" if names[0] == "coming" else "coming"
    lanes_out = []
    for (us, _), gname in zip(cws, names):
        if gname in dirs:
            tdir = np.array(dirs[gname]["tdir"])
        else:  # direction never seen moving: opposite of the other one
            other = dirs.get("going" if gname == "coming" else "coming", {"tdir": geom["road_dir"]})
            tdir = -np.array(other["tdir"])
        centres = np.array([(a + b) / 2 for a, b in zip(us[:-1], us[1:])])
        order = _kerb_order(centres, tdir, geo, (geom["y_top"] + h) / 2, driving_side)
        for rank, i in enumerate(order, start=1):
            lanes_out.append({"dir": gname, "rank": rank, "u": (us[i], us[i + 1]), "y_top": geom["y_top"], "tracks": None})
    return _build_layout(lanes_out, geo, w, h, open_lanes, grace_seconds, name)


def _fix_overlaps(lanes_out):
    """Lanes of opposite directions must not overlap (undivided roads)."""
    lanes_out.sort(key=lambda it: it["u"][0])
    for a, b in zip(lanes_out[:-1], lanes_out[1:]):
        if a["u"][1] > b["u"][0]:
            mid = (a["u"][1] + b["u"][0]) / 2
            a["u"], b["u"] = (a["u"][0], mid), (mid, b["u"][1])


def lane_dwell_times(tracks, layout: LaneLayout, fps: float):
    """Longest continuous time each followed vehicle spent inside one lane area."""
    out = []
    for t in tracks:
        best = run = 0
        prev = None
        for (x, y), f0, f1 in zip(t.anchors, [t.frames[0]] + t.frames[:-1], t.frames):
            lane = layout.lane_at(x, y)
            if lane is not None and lane == prev:
                run += f1 - f0
            else:
                run = 0
            prev = lane
            best = max(best, run)
        if best:
            out.append(best / fps)
    return np.array(out)


# ---------------------------------------------------------------- 5. all in one
def auto_lanes(video, detector, driving_side="right", open_lanes=2, grace_seconds=10.0,
               max_seconds=120.0, stride=2, progress=None, direction="both") -> AutoLaneResult:
    tracks, background, size, fps = collect_tracks(video, detector, max_seconds, stride, progress=progress)
    try:
        layout, meta = estimate_lanes(tracks, size, driving_side, open_lanes, grace_seconds,
                                      name=Path(str(video)).stem + "_auto", background=background,
                                      direction=direction)
    except LanesNotFound as e:
        e.background = background  # the click tool still needs the empty-road picture
        raise
    dwell = lane_dwell_times(tracks, layout, fps)
    if len(dwell) >= 5:
        meta["typical_lane_time_s"] = {"median": round(float(np.median(dwell)), 2),
                                       "p90": round(float(np.percentile(dwell, 90)), 2)}
        # staying in a restricted lane for a good part (40%) of the time a vehicle is seen in one lane
        # is more than overtaking (tuned on the test videos: catches the HTVs, ignores short visits)
        meta["suggested_grace_s"] = round(max(0.5, 0.4 * float(np.median(dwell))), 1)
    meta.update(video=Path(str(video)).name, fps=fps, frames_used_up_to_s=max_seconds, stride=stride, tracks_total=len(tracks))
    return AutoLaneResult(layout, meta, tracks, background)


def save_result(res: AutoLaneResult, json_path: Path) -> Path:
    """Write the lane config (+ an 'auto' section with how it was found) and a preview image."""
    json_path = Path(json_path)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    cfg = res.layout.to_dict()
    cfg["auto"] = res.meta
    json_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    preview = json_path.with_name(json_path.stem + "_preview.jpg")
    cv2.imwrite(str(preview), draw_preview(res))
    cv2.imwrite(str(json_path.with_name(json_path.stem + "_background.jpg")), res.frame)  # for the click tool
    return preview


def draw_preview(res: AutoLaneResult) -> np.ndarray:
    img = res.frame.copy()
    layout, h, w = res.layout, *res.frame.shape[:2]
    overlay = img.copy()
    for lane in layout.lanes:  # green = all, red = LTV only, orange = any other mix
        color = (60, 200, 60) if lane.allowed >= set(CLASSES) else (40, 40, 230) if lane.allowed == {"LTV"} else (0, 150, 255)
        cv2.fillPoly(overlay, [lane.polygon], color)
    cv2.addWeighted(overlay, 0.28, img, 0.72, 0, img)
    one_way = res.meta.get("direction_mode", "both") != "both"
    for t in res.tracks:  # the evidence: where vehicles actually drove
        for x, y in t.anchors[:: max(1, len(t.anchors) // 6)]:
            if one_way and layout.lane_at(x, y) is None:
                continue  # one-way: the other carriageway is not shown
            cv2.circle(img, (int(x), int(y)), 2, (0, 255, 255), -1)
    for lane in layout.lanes:
        cv2.polylines(img, [lane.polygon], True, (255, 255, 255), 2, cv2.LINE_AA)
    s = max(0.45, w / 1600)
    for z in layout.zones:  # exempt zones (e.g. bus stop): blue outline, as in the result video
        cv2.polylines(img, [z.polygon], True, (255, 160, 0), 2, cv2.LINE_AA)
        cv2.putText(img, z.name, (int(z.polygon[:, 0].min()) + 4, int(z.polygon[:, 1].min()) + int(34 * s)),
                    cv2.FONT_HERSHEY_SIMPLEX, s, (255, 160, 0), 2, cv2.LINE_AA)
    for lane in layout.lanes:
        x, y = layout.label_points()[lane.id]
        text = f"{lane.label} {rule_text(lane.allowed)}"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, s, 1)
        x = int(min(max(x - tw // 2, 2), w - tw - 4))
        y = int(min(y - 10, h - 30))  # above the legend bar
        cv2.rectangle(img, (x - 2, y - th - 4), (x + tw + 2, y + 3), (255, 255, 255), -1)
        cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, s, (0, 0, 0), 1, cv2.LINE_AA)
    vp = res.meta.get("vanishing_point")
    if vp and 0 <= vp[0] < w and 0 <= vp[1] < h:
        cv2.drawMarker(img, (int(vp[0]), int(vp[1])), (0, 255, 255), cv2.MARKER_CROSS, 18, 2)
    legend = ("green = all, red = LTV only, orange = other mix, yellow dots = vehicles seen, "
              + (f"one way: traffic {DIRECTION_LABEL[res.meta['direction_mode']]}" if one_way else "C = coming, G = going"))
    cv2.rectangle(img, (0, h - 22), (w, h), (0, 0, 0), -1)
    cv2.putText(img, legend, (6, h - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.42 * w / 960, (255, 255, 255), 1, cv2.LINE_AA)
    return img
