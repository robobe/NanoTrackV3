"""Annotated MJPEG recording plus one JSON record per video frame."""
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from uuid import uuid4

import cv2

from nanotrack import parameters as params


class Recorder:
    def __init__(self, directory, frame_shape, fps, source):
        self.size = (frame_shape[1], frame_shape[0])
        self.fps = fps if math.isfinite(fps) and fps > 0 else params.RECORD_FALLBACK_FPS
        self.folder = Path(directory) / (datetime.now().strftime(params.RECORD_TIMESTAMP_FORMAT) + "_" + uuid4().hex[:params.RECORD_SUFFIX_LENGTH])
        self.folder.mkdir(parents=True, exist_ok=False)
        self.writer = cv2.VideoWriter(str(self.folder / "video.avi"),
                                      cv2.VideoWriter_fourcc(*params.VIDEO_CODEC), self.fps, self.size)
        self.log = None
        self.frames = 0
        try:
            if not self.writer.isOpened():
                raise RuntimeError(f"Cannot open recording: {self.folder}")
            self.log = (self.folder / "tracking.jsonl").open("w", encoding="utf-8")
            (self.folder / "metadata.json").write_text(json.dumps({
                "source": source, "started_utc": datetime.now(timezone.utc).isoformat(),
                "video_fps": self.fps, "width": self.size[0], "height": self.size[1],
                "bbox_format": "xywh in original image pixels",
                "timing": "Video is constant-FPS; tracking.jsonl preserves capture receipt times and source position.",
            }, indent=2), encoding="utf-8")
        except Exception:
            self.close()
            raise
        print(f"Recording: {self.folder.resolve()}")

    def write(self, image, *, source_frame, captured_utc, elapsed_s, source_ms, predictions, tracking_ms,
              auto_template=params.AUTO_UPDATE_TEMPLATE, template_fc_hz=params.TEMPLATE_FC_HZ, template_dt_s=None):
        if (image.shape[1], image.shape[0]) != self.size:
            raise RuntimeError("Frame size changed during recording; stop and start a new recording")
        record = {"recording_frame": self.frames, "source_frame": source_frame,
                  "captured_utc": captured_utc, "elapsed_s": elapsed_s,
                  "source_ms": source_ms, "tracking_ms": tracking_ms,
                  "auto_template": bool(auto_template),
                  "template_fc_hz": float(template_fc_hz), "template_dt_s": template_dt_s,
                  "targets": [{"id": identity, "success": bool(result.success),
                               "bbox": list(result.bbox),
                               "confidence": None if result.confidence is None else float(result.confidence)}
                              for identity, result in predictions.items()]}
        line = json.dumps(record, allow_nan=False)
        self.writer.write(image)
        self.log.write(line + "\n")
        self.frames += 1
        if self.frames % params.RECORD_LOG_FLUSH_FRAMES == 0:
            self.log.flush()

    def close(self):
        self.writer.release()
        if self.log is not None:
            self.log.close()
        print(f"Recording saved: {self.folder.resolve()} ({self.frames} frames)")
