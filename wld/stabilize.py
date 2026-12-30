"""Camera-motion compensation: keep the marked lanes on the road when the camera shakes or pans.

Lanes are marked once, on one frame. If the camera moves afterwards the polygons no longer fit the road.
Stabilizer matches every frame to that reference frame (ORB features + RANSAC homography, so moving vehicles
are ignored as outliers) and warps the frame back onto the reference view. Everything after that (detector,
tracker, lane timers, speed, drawing) then works on a steady picture and the lanes stay where they were marked.
Output frames have the same size as the input; a thin black border can appear where the camera moved away.
"""
from __future__ import annotations

import cv2
import numpy as np

WORK_WIDTH = 640        # features are found on a downscaled grey copy (speed)
MIN_INLIERS = 20
MAX_SHIFT = 0.45        # reject a match that moves the picture by more than 45% of its width (wrong match)


class Stabilizer:
    def __init__(self, reference_bgr: np.ndarray):
        h, w = reference_bgr.shape[:2]
        self.size = (w, h)
        self.scale = min(1.0, WORK_WIDTH / w)
        self.orb = cv2.ORB_create(nfeatures=2500, fastThreshold=10)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        self.ref_kp, self.ref_des = self._features(reference_bgr)
        self.H = np.eye(3)       # current frame -> reference frame (full resolution)
        self.last_inliers = 0
        self.lost = 0            # consecutive frames without a good match

    def _features(self, bgr):
        g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        if self.scale < 1.0:
            g = cv2.resize(g, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA)
        g = cv2.createCLAHE(2.0, (8, 8)).apply(g)
        return self.orb.detectAndCompute(g, None)

    def _estimate(self, frame):
        kp, des = self._features(frame)
        if des is None or self.ref_des is None or len(kp) < MIN_INLIERS:
            return None, 0
        matches = self.matcher.match(des, self.ref_des)
        if len(matches) < MIN_INLIERS:
            return None, 0
        src = np.float32([kp[m.queryIdx].pt for m in matches])
        dst = np.float32([self.ref_kp[m.trainIdx].pt for m in matches])
        H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 3.0)
        if H is None:
            return None, 0
        n = int(mask.sum())
        s = self.scale
        S, Si = np.diag([s, s, 1.0]), np.diag([1 / s, 1 / s, 1.0])
        Hf = Si @ H @ S
        w, h = self.size
        corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
        moved = cv2.perspectiveTransform(corners, Hf).reshape(-1, 2)
        if n < MIN_INLIERS or np.abs(moved - corners.reshape(-1, 2)).max() > MAX_SHIFT * w \
                or not (0.6 < np.linalg.det(Hf[:2, :2]) < 1.6):
            return None, n
        return Hf, n

    def update(self, frame: np.ndarray) -> np.ndarray:
        """Return the frame warped onto the reference view."""
        H, n = self._estimate(frame)
        self.last_inliers = n
        if H is None:
            self.lost += 1  # keep the last good transform
        else:
            self.lost = 0
            self.H = H
        if np.allclose(self.H, np.eye(3), atol=1e-6):
            return frame
        return cv2.warpPerspective(frame, self.H, self.size, flags=cv2.INTER_LINEAR,
                                   borderMode=cv2.BORDER_REPLICATE)


def _map_points(pts, M):
    return cv2.perspectiveTransform(np.asarray(pts, np.float32).reshape(-1, 1, 2), M).reshape(-1, 2)


def to_original(stab: "Stabilizer", layout, items):
    """Lanes and boxes (in the steadied view) -> the original frame, to draw on the untouched video.

    The picture itself is not warped, so it does not wiggle; the lane outlines and boxes move with the road.
    """
    from .lanes import ExemptZone, Lane, LaneLayout

    inv = np.linalg.inv(stab.H)
    lanes = [Lane(l.id, _map_points(l.polygon, inv).round().astype(np.int32), set(l.allowed), l.name, l.direction,
                  l.speed_limit) for l in layout.lanes]
    zones = [ExemptZone(z.name, _map_points(z.polygon, inv).round().astype(np.int32), set(z.allowed))
             for z in layout.zones]
    lay = LaneLayout(lanes, layout.frame_size, layout.grace_seconds, layout.max_missed_frames, layout.name,
                     dict(layout.calibration), zones)
    out = []
    for d, lane, allowed in items:
        c = _map_points([(d.x1, d.y1), (d.x2, d.y1), (d.x2, d.y2), (d.x1, d.y2)], inv)
        out.append((d._replace(x1=float(c[:, 0].min()), y1=float(c[:, 1].min()),
                               x2=float(c[:, 0].max()), y2=float(c[:, 1].max())), lane, allowed))
    return lay, out


def reference_frame(source, at_sec: float):
    cap = cv2.VideoCapture(str(source))
    cap.set(cv2.CAP_PROP_POS_MSEC, at_sec * 1000)
    ok, f = cap.read()
    cap.release()
    return f if ok else None
