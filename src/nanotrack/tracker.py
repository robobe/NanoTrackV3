"""NanoTrack V3 inference and tracking, ported from HonglinChu/SiamTrackers.

Algorithm/config source is pinned in models/provenance.json. No TrackerNano API.
"""
from time import perf_counter
from copy import copy
from collections.abc import Sequence
from os import PathLike
from typing import NamedTuple

import cv2
import numpy as np

from . import parameters as params
from .backend import create_backend
from .parameters import MODELS  # Kept available through nanotrack.tracker.
from .stabilizer import Stabilizer, project_center

_ESTIMATE_MOTION = object()


class BBox(NamedTuple):
    """An axis-aligned bounding box in ``x, y, width, height`` form."""

    x: float
    y: float
    width: float
    height: float


class TrackingResult(NamedTuple):
    """The result of one tracker update."""

    success: bool
    bbox: BBox
    confidence: float | None


class NanoTrackORT:
    TEMPLATE_SIZE = params.TEMPLATE_SIZE
    SEARCH_SIZE = params.SEARCH_SIZE
    SCORE_SIZE = params.SCORE_SIZE
    STRIDE = params.STRIDE
    CONTEXT = params.CONTEXT
    PENALTY_K = params.PENALTY_K
    WINDOW_INFLUENCE = params.WINDOW_INFLUENCE
    LR = params.LR

    def __init__(self, backbone_path: str | PathLike[str] = params.BACKBONE_PATH,
                 head_path: str | PathLike[str] = params.HEAD_PATH, *,
                 providers: Sequence[str | tuple[str, dict[str, str]]] | None = None,
                 threads: int = params.ORT_THREADS,
                 confidence_threshold: float = params.CONFIDENCE_THRESHOLD,
                 debug: bool = params.DEBUG,
                 auto_update_template: bool = params.AUTO_UPDATE_TEMPLATE,
                 template_fc_hz: float = params.TEMPLATE_FC_HZ,
                 cuda_graphs: bool = params.CUDA_GRAPHS,
                 stabilize: bool = params.STABILIZE) -> None:
        if threads < 0 or not 0 <= confidence_threshold <= 1:
            raise ValueError("threads must be >= 0; confidence_threshold must be in [0, 1]")
        self.cuda_graphs = bool(cuda_graphs)
        self._backend = create_backend(backbone_path, head_path, providers=providers,
                                       threads=threads, cuda_graphs=self.cuda_graphs)
        self.backbone = self._backend.backbone
        self.head = self._backend.head
        self.template_backbone = self._backend.template_backbone
        self.feature_device, self.device_id = self._backend.feature_device, self._backend.device_id
        self.input_name, self.output_name = self._backend.input_name, self._backend.output_name
        self.z_name, self.x_name = self._backend.z_name, self._backend.x_name
        self.cls_name, self.loc_name = self._backend.cls_name, self._backend.loc_name
        self.stabilize = stabilize
        self._stabilizer = Stabilizer()
        self.geometry_frame = None
        self.debug = debug
        self.auto_update_template = auto_update_template
        self.template_fc_hz = template_fc_hz
        self.template_pixels = None
        self._last_update_time = self._last_template_time = None
        self.confidence_threshold = confidence_threshold
        self.template_image = self.search_image = None
        self.template_features = None
        self.last_tracking_ms = 0.0
        self.confidence = 0.0
        axis = (np.arange(self.SCORE_SIZE) - self.SCORE_SIZE // 2) * self.STRIDE
        x, y = np.meshgrid(axis, axis)
        self.points = np.stack((x.ravel(), y.ravel()), axis=1).astype(np.float32)
        self.window = np.outer(np.hanning(self.SCORE_SIZE), np.hanning(self.SCORE_SIZE)).ravel()

    def new_target(self) -> "NanoTrackORT":
        """Create uninitialized target state sharing these validated ORT sessions.

        Templates, geometry and debug crops remain independent. Use init() on the
        returned tracker. Sessions and read-only grid/window arrays are shared.
        """
        target = copy(self)
        target._stabilizer = Stabilizer()
        target.geometry_frame = None
        target._backend = self._backend.new_target()
        target.template_features = None
        target.template_pixels = None
        target._last_update_time = target._last_template_time = None
        target.template_image = target.search_image = None
        target.confidence = target.last_tracking_ms = 0.0
        for name in ("center_pos", "size", "channel_average"):
            target.__dict__.pop(name, None)
        return target

    @property
    def template_fc_hz(self) -> float:
        return self._template_fc_hz

    @template_fc_hz.setter
    def template_fc_hz(self, value: float) -> None:
        value = float(value)
        if not np.isfinite(value) or value < 0:
            raise ValueError("template_fc_hz must be finite and >= 0 (0 bypasses filtering)")
        self._template_fc_hz = value

    def _features(self, tensor):
        return self._backend.features(tensor)

    def _run_head(self, template, search):
        return self._backend.run_head(template, search)

    @staticmethod
    def _validate_frame(frame):
        if not isinstance(frame, np.ndarray) or frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != params.IMAGE_CHANNELS or min(frame.shape[:2]) < params.MIN_FRAME_SIDE:
            raise ValueError("frame must be a uint8 BGR image at least 10x10")

    @staticmethod
    def _crop(frame, center, model_size, original_size, average):
        # Same rounding and uint8 mean-padding as upstream get_subwindow.
        side = max(1, int(original_size))
        x, y = np.floor(center - (side + 1) / 2 + 0.5).astype(int)
        h, w = frame.shape[:2]
        x0, y0, x1, y1 = max(0, x), max(0, y), min(w, x + side), min(h, y + side)
        if x >= 0 and y >= 0 and x + side <= w and y + side <= h:
            patch = frame[y:y + side, x:x + side]
        else:
            # Allocate just the crop, rather than a padded copy of the whole frame.
            patch = np.empty((side, side, 3), np.uint8)
            patch[:] = average
            if x1 > x0 and y1 > y0:
                patch[y0-y:y1-y, x0-x:x1-x] = frame[y0:y1, x0:x1]
        if side != model_size:
            patch = cv2.resize(patch, (model_size, model_size), interpolation=cv2.INTER_LINEAR)
        tensor = np.ascontiguousarray(patch.transpose(2, 0, 1)[None], dtype=np.float32)
        return tensor, patch

    def init(self, frame: np.ndarray, bbox: Sequence[float] | np.ndarray) -> None:
        """Select a positive-area xywh ROI overlapping the image; compute template once."""
        self._validate_frame(frame)
        box = np.asarray(bbox, dtype=np.float64)
        if box.shape != (4,) or not np.isfinite(box).all():
            raise ValueError("bbox must contain four finite xywh coordinates")
        x, y, w, h = box
        # Predicted upstream boxes may extend past the image; allow overlap for reseed.
        if w < 1 or h < 1 or w > frame.shape[1] or h > frame.shape[0] or x+w <= 0 or y+h <= 0 or x >= frame.shape[1] or y >= frame.shape[0]:
            raise ValueError("bbox must overlap the image and have valid positive dimensions")
        center = np.array([x + (w-1)/2, y + (h-1)/2])
        size = np.array([w, h])
        average = np.asarray(cv2.mean(frame)[:3])
        side = round(np.sqrt(np.prod(size + self.CONTEXT * size.sum())))
        crop, image = self._crop(frame, center, self.TEMPLATE_SIZE, side, average)
        features = self._features(crop)
        self.center_pos, self.size, self.channel_average = center, size, average
        self.template_features = features
        self.geometry_frame = None
        self._stabilizer.previous = None
        if self.stabilize:
            self._stabilizer.update(frame)
        self.template_pixels = crop
        self._last_update_time = self._last_template_time = perf_counter()
        self.template_image = image if self.debug else None
        self.search_image = None
        self.confidence = 0.0

    def reseed(self, frame: np.ndarray, bbox: Sequence[float] | np.ndarray) -> None:
        """Reset target geometry and template; keep both inference sessions alive."""
        self.init(frame, bbox)

    def refresh_template(self, frame: np.ndarray, *, dt: float | None = None) -> None:
        """Refresh pixels at current geometry, optionally low-pass filtering in time.

        dt is seconds between samples; omitted means monotonic wall time.
        Filtering is per BGR pixel on resized 127x127 crops, before the backbone.
        """
        self._validate_frame(frame)
        if self.template_features is None:
            raise RuntimeError("Call init() before refreshing the template")
        now = perf_counter()
        dt = now - self._last_template_time if dt is None else float(dt)
        if not np.isfinite(dt) or dt < 0:
            raise ValueError("dt must be finite and >= 0 seconds")
        average = np.asarray(cv2.mean(frame)[:3])
        side = round(np.sqrt(np.prod(self.size + self.CONTEXT * self.size.sum())))
        crop, image = self._crop(frame, self.center_pos, self.TEMPLATE_SIZE, side, average)
        if self.template_fc_hz > 0:
            alpha = float(-np.expm1(-2 * np.pi * self.template_fc_hz * dt))
            crop = self.template_pixels + np.float32(alpha) * (crop - self.template_pixels)
            if self.debug:
                image = np.rint(crop[0].transpose(1, 2, 0)).clip(0, 255).astype(np.uint8)
        features = self._features(crop)
        self.template_pixels = crop
        self._last_template_time = now
        self.template_features = features
        self.channel_average = average
        self.template_image = image if self.debug else None

    @property
    def bbox(self) -> BBox:
        if self.template_features is None:
            raise RuntimeError("Call init() first")
        return BBox(*(float(v) for v in np.concatenate((self.center_pos - self.size / 2, self.size))))

    def _get_homography(self, frame: np.ndarray, homography: np.ndarray | None | object,
                        frame_no: int | None) -> tuple[np.ndarray | None, object]:
        """Get the frame homography, retaining state needed for failure rollback."""
        previous = self._stabilizer.previous
        if not self.stabilize:
            return None, previous
        if homography is _ESTIMATE_MOTION:
            # Estimate motion here only when the caller did not provide a shared matrix.
            return self._stabilizer.update(frame, (self.bbox,)), previous
        if frame_no is None or self.geometry_frame == frame_no - 1:
            return homography, previous
        return None, previous

    @staticmethod
    def _calculate_search_center(center: np.ndarray, homography: np.ndarray | None,
                                 boundary: np.ndarray) -> np.ndarray:
        """Project one target center into the current frame, or retain it on failure."""
        if homography is not None:
            # Only the center is transformed; the frame and target box are not warped.
            projected = project_center(center, homography)
            if projected is not None and np.all((projected >= 0) & (projected < boundary)):
                return projected
        return center

    def update(self, frame: np.ndarray, *, dt: float | None = None,
               homography: np.ndarray | None | object = _ESTIMATE_MOTION,
               frame_no: int | None = None) -> TrackingResult:
        """Track the initialized target in one frame.

        The update follows this sequence:

        1. Validate the BGR frame and calculate the elapsed sample time.
        2. Derive the search-crop size from the current target geometry.
        3. Obtain a current-to-previous homography from the stabilizer, or use the
           externally supplied matrix. The matrix is solved to project only the
           previous target center into the current frame. The image is never warped.
        4. Crop the search region around that center and run the backbone and head
           inference models.
        5. Convert the head's classification logits and LTRB distances into candidate
           boxes, rank them with the scale, aspect-ratio, and Hann-window penalties,
           and select the best candidate.
        6. Smooth and clip the selected center and size, optionally refresh the
           template, and return a :class:`TrackingResult`.

        ``success`` reports whether the selected foreground score meets
        ``confidence_threshold``. It is not a lost-target detector: a finite model
        prediction can still be returned with ``success=False``. Invalid model
        output returns the previous bounding box with zero confidence and restores
        the stabilizer state so a failed frame does not corrupt the next estimate.

        Args:
            frame: Current uint8 BGR image. Both dimensions must be at least 10 pixels.
            dt: Time since the previous sample in seconds. If omitted, monotonic wall
                time is used. It affects template low-pass filtering only.
            homography: A shared current-to-previous homography, ``None`` to disable
                motion compensation for this update, or the default sentinel to let
                this target estimate motion itself. A supplied matrix is used only
                when ``frame_no`` follows the target's previous geometry frame.
            frame_no: Optional sequential frame number used to validate externally
                supplied homographies and record the target geometry frame.

        Returns:
            A ``TrackingResult`` containing ``success``, the predicted ``bbox`` in
            original-image ``x, y, width, height`` pixels, and the raw foreground
            ``confidence`` in the range ``[0, 1]``.

        Raises:
            RuntimeError: If :meth:`init` has not been called.
            ValueError: If the frame, elapsed time, or confidence configuration is
                invalid.
        """
        # Validate the input and ensure a template has already been initialized.
        self._validate_frame(frame)
        if self.template_features is None:
            raise RuntimeError("Call init() before update()")

        # Measure this update and derive the elapsed time used by template filtering.
        start = perf_counter()
        dt = start - self._last_update_time if dt is None else float(dt)
        if not np.isfinite(dt) or dt < 0:
            raise ValueError("dt must be finite and >= 0 seconds")
        self._last_update_time = start

        # Compute the search crop size from the current target geometry.
        side = np.sqrt(np.prod(self.size + self.CONTEXT * self.size.sum()))
        scale = self.TEMPLATE_SIZE / side
        search_side = round(side * self.SEARCH_SIZE / self.TEMPLATE_SIZE)

        # Estimate or accept the shared homography, then move only the target center.
        boundary = np.array(frame.shape[1::-1])
        matrix, previous = self._get_homography(frame, homography, frame_no)
        search_center = self._calculate_search_center(self.center_pos, matrix, boundary)

        # Crop the search region, encode it with the backbone, and run the matching head.
        crop, image = self._crop(frame, search_center, self.SEARCH_SIZE, search_side,
                                 self.channel_average)
        if self.debug:
            self.search_image = image
        search = self._features(crop)
        cls, loc = self._run_head(self.template_features, search)

        # Reject invalid model output while restoring motion state for the next frame.
        if not np.isfinite(cls).all() or not np.isfinite(loc).all() or np.any(loc <= 0):
            self.last_tracking_ms = (perf_counter() - start) * 1000
            self.confidence = 0.0
            self._stabilizer.previous = previous
            return TrackingResult(False, self.bbox, 0.0)

        # Convert logits and LTRB distances into candidate boxes in search coordinates.
        logits = cls[0].reshape(2, -1)
        exps = np.exp(logits - logits.max(axis=0))
        scores = exps[1] / exps.sum(axis=0)
        left, top, right, bottom = loc[0].reshape(4, -1)
        x1, y1 = self.points[:, 0] - left, self.points[:, 1] - top
        x2, y2 = self.points[:, 0] + right, self.points[:, 1] + bottom
        boxes = np.stack(((x1+x2)/2, (y1+y2)/2, x2-x1, y2-y1))

        # Penalize implausible scale/aspect changes and rank candidates with the Hann window.
        def change(r):
            return np.maximum(r, 1. / r)

        def sz(w, h):
            pad = (w+h) * params.PENALTY_CONTEXT
            return np.sqrt((w+pad) * (h+pad))

        scale_penalty = change(sz(boxes[2], boxes[3]) / sz(*(self.size * scale)))
        ratio_penalty = change((self.size[0]/self.size[1]) / (boxes[2]/boxes[3]))
        penalty = np.exp(-(ratio_penalty * scale_penalty - 1) * self.PENALTY_K)
        ranked = penalty * scores * (1-self.WINDOW_INFLUENCE) + self.window * self.WINDOW_INFLUENCE
        best = int(np.argmax(ranked))

        # Smooth the selected candidate into the target geometry in frame coordinates.
        selected = boxes[:, best] / scale
        lr = penalty[best] * scores[best] * self.LR
        center = search_center + selected[:2]
        size = self.size * (1-lr) + selected[2:] * lr
        self.geometry_frame = frame_no
        # Faithful upstream clipping: center and size, NOT four corners.
        self.center_pos = np.clip(center, 0, boundary)
        self.size = np.maximum(params.MIN_TARGET_SIDE, np.minimum(size, boundary))
        self.confidence = float(scores[best])

        # Optionally refresh the template using this prediction for the next frame.
        if self.auto_update_template:
            # Use this frame's predicted location for the NEXT frame's search.
            # Deliberately no confidence gating, blending or update interval.
            self.refresh_template(frame, dt=dt)

        # Record timing and return the named public result.
        self.last_tracking_ms = (perf_counter() - start) * 1000
        return TrackingResult(self.confidence >= self.confidence_threshold, self.bbox, self.confidence)
