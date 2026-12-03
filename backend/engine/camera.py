"""OpenCV camera and video file capture wrapper."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np

from backend.config import CameraConfig


class CameraSource:
    """Managed wrapper around cv2.VideoCapture for webcams and video files."""

    def __init__(self, config: CameraConfig | None = None) -> None:
        self.config = config or CameraConfig()
        source = self.config.source
        if isinstance(source, Path):
            source = str(source)

        self._cap = cv2.VideoCapture(source)
        if not self._cap.isOpened():
            raise RuntimeError(f"Could not open video source: {source!r}")

        if self.config.width is not None:
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.width)
        if self.config.height is not None:
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.height)
        if self.config.fps is not None:
            self._cap.set(cv2.CAP_PROP_FPS, self.config.fps)

    def read(self) -> np.ndarray | None:
        """Read the next BGR frame, or return None if the stream ended."""
        if not self._cap.isOpened():
            return None
        ok, frame = self._cap.read()
        return frame if ok else None

    def frames(self) -> Iterator[np.ndarray]:
        """Yield BGR frames until the stream ends or is closed."""
        while True:
            frame = self.read()
            if frame is None:
                break
            yield frame

    def close(self) -> None:
        """Release the underlying VideoCapture."""
        if getattr(self, "_cap", None) is not None:
            self._cap.release()
            self._cap = None

    def __enter__(self) -> CameraSource:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
