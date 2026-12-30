"""Estimate background motion in original frame coordinates."""

import cv2
import numpy as np

from . import parameters as params


class Stabilizer:
    """Return a current-to-previous homography, or None for unreliable motion."""

    def __init__(self):
        self.previous = None

    def update(self, frame, boxes=()):
        height, width = frame.shape[:2]
        scale = min(1, params.MOTION_MAX_SIDE / max(height, width))
        size = (max(1, round(width * scale)), max(1, round(height * scale)))
        image = cv2.resize(frame, size, interpolation=cv2.INTER_AREA) if scale < 1 else frame
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        previous, self.previous = self.previous, (gray, (height, width), None, 0)
        if previous is None or previous[1] != (height, width):
            return None
        old, _, points, age = previous
        sx, sy = size[0] / width, size[1] / height
        mask = np.full(old.shape, 255, np.uint8)
        for x, y, w, h in boxes:
            cv2.rectangle(mask, (int(x * sx), int(y * sy)),
                          (int((x + w) * sx), int((y + h) * sy)), 0, cv2.FILLED)
        if age >= params.MOTION_CORNER_REFRESH_INTERVAL:
            points = None
        if points is not None:
            x, y = points[:, 0].astype(int).T
            points = points[mask[y, x] != 0]
        if points is None or len(points) < params.MOTION_MIN_CACHED_CORNERS:
            points = cv2.goodFeaturesToTrack(old, params.MOTION_MAX_CORNERS, params.MOTION_CORNER_QUALITY,
                                             params.MOTION_CORNER_SPACING, mask=mask)
            age = 0
        if points is None or len(points) < params.MOTION_MIN_INLIERS:
            return None
        moved, status, _ = cv2.calcOpticalFlowPyrLK(
            old, gray, points, None, winSize=params.MOTION_FLOW_WINDOW, maxLevel=params.MOTION_FLOW_MAX_LEVEL,
            criteria=(cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, params.MOTION_FLOW_ITERATIONS, params.MOTION_FLOW_EPSILON))
        if moved is None or status is None:
            return None
        valid = status.ravel().astype(bool) & np.isfinite(moved).all(axis=(1, 2))
        if valid.sum() < params.MOTION_MIN_INLIERS:
            return None
        matrix, inliers = cv2.findHomography(moved[valid], points[valid], cv2.RANSAC, params.MOTION_RANSAC_THRESHOLD,
                                             maxIters=params.MOTION_RANSAC_ITERATIONS)
        if matrix is None or inliers is None or inliers.sum() < max(params.MOTION_MIN_INLIERS, valid.sum() * params.MOTION_MIN_INLIER_FRACTION):
            return None
        # OpenCV resize maps pixel centers with a half-pixel offset.
        resize = np.array([[sx, 0, (sx - 1) / 2], [0, sy, (sy - 1) / 2], [0, 0, 1]])
        matrix = np.linalg.inv(resize) @ matrix @ resize
        if not np.isfinite(matrix).all() or abs(np.linalg.det(matrix)) <= params.MOTION_DETERMINANT_EPSILON:
            return None
        if params.MOTION_CORNER_REFRESH_INTERVAL > 1:
            tracked = moved[valid][inliers.ravel().astype(bool)]
            inside = ((tracked >= 0) & (tracked < np.array(size))).all(axis=(1, 2))
            self.previous = (gray, (height, width), tracked[inside], age + 1)
        return matrix


def project_center(center, matrix):
    """Map a previous-frame center to the current frame, or return None."""
    try:
        matrix = np.asarray(matrix, dtype=np.float64)
        if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
            return None
        projected = np.linalg.solve(matrix, [*center, 1])
    except (TypeError, ValueError, np.linalg.LinAlgError):
        return None
    if not np.isfinite(projected).all() or abs(projected[2]) < params.MOTION_DEPTH_EPSILON:
        return None
    point = projected[:2] / projected[2]
    return point if np.isfinite(point).all() else None
