"""Estimate background motion in original frame coordinates."""

import cv2
import numpy as np


class Stabilizer:
    """Return a current-to-previous homography, or None for unreliable motion."""

    def __init__(self):
        self.previous = None

    def update(self, frame, boxes=()):
        height, width = frame.shape[:2]
        scale = min(1, 640 / max(height, width))
        size = (max(1, round(width * scale)), max(1, round(height * scale)))
        image = cv2.resize(frame, size, interpolation=cv2.INTER_AREA) if scale < 1 else frame
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        previous, self.previous = self.previous, (gray, (height, width))
        if previous is None or previous[1] != (height, width):
            return None
        old = previous[0]
        sx, sy = size[0] / width, size[1] / height
        mask = np.full(old.shape, 255, np.uint8)
        for x, y, w, h in boxes:
            cv2.rectangle(mask, (int(x * sx), int(y * sy)),
                          (int((x + w) * sx), int((y + h) * sy)), 0, cv2.FILLED)
        points = cv2.goodFeaturesToTrack(old, 250, .01, 7, mask=mask)
        if points is None or len(points) < 12:
            return None
        moved, status, _ = cv2.calcOpticalFlowPyrLK(
            old, gray, points, None, winSize=(15, 15), maxLevel=2,
            criteria=(cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 12, .03))
        if moved is None or status is None:
            return None
        valid = status.ravel().astype(bool) & np.isfinite(moved).all(axis=(1, 2))
        if valid.sum() < 12:
            return None
        matrix, inliers = cv2.findHomography(moved[valid], points[valid], cv2.RANSAC, 2, maxIters=300)
        if matrix is None or inliers is None or inliers.sum() < max(12, valid.sum() * .5):
            return None
        # OpenCV resize maps pixel centers with a half-pixel offset.
        resize = np.array([[sx, 0, (sx - 1) / 2], [0, sy, (sy - 1) / 2], [0, 0, 1]])
        matrix = np.linalg.inv(resize) @ matrix @ resize
        return matrix if np.isfinite(matrix).all() and abs(np.linalg.det(matrix)) > 1e-9 else None


def project_box(box, matrix):
    """Project all corners and return their axis-aligned bounds, or None."""
    x, y, w, h = box
    corners = np.array([[x, y, 1], [x+w, y, 1], [x+w, y+h, 1], [x, y+h, 1]])
    projected = corners @ matrix.T
    depth = projected[:, 2]
    if not (np.all(depth > 1e-9) or np.all(depth < -1e-9)):
        return None
    points = projected[:, :2] / depth[:, None]
    if not np.isfinite(points).all() or cv2.contourArea(points.astype(np.float32), oriented=True) <= 0:
        return None
    low, high = points.min(axis=0), points.max(axis=0)
    return low, high - low
