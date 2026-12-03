"""MediaPipe BlazePose wrapper producing 2D normalized and 3D world landmarks."""

from __future__ import annotations

from dataclasses import dataclass
import logging
import time
from typing import Any

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
import numpy as np

from backend.config import PoseConfig, ensure_pose_model

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Landmark:
    """Single 3D pose landmark with visibility and presence scores."""

    x: float
    y: float
    z: float
    visibility: float = 0.0
    presence: float = 0.0


@dataclass(frozen=True)
class PoseResult:
    """Structured output from a single pose estimation pass."""

    detected: bool
    landmarks_2d: list[Landmark]
    landmarks_3d: list[Landmark]
    latency_ms: float

    @property
    def mean_visibility(self) -> float:
        """Average visibility across all 2D landmarks, or 0.0 if undetected."""
        if not self.landmarks_2d:
            return 0.0
        return float(np.mean([lm.visibility for lm in self.landmarks_2d]))


def _convert_landmarks(raw_landmarks: list[Any] | None) -> list[Landmark]:
    if not raw_landmarks:
        return []
    return [
        Landmark(
            x=float(lm.x),
            y=float(lm.y),
            z=float(lm.z),
            visibility=float(getattr(lm, "visibility", 0.0) or 0.0),
            presence=float(getattr(lm, "presence", 0.0) or 0.0),
        )
        for lm in raw_landmarks
    ]


class PoseEstimator:
    """BlazePose landmarker wrapper with GPU-to-CPU fallback and timing."""

    def __init__(self, config: PoseConfig | None = None) -> None:
        self.config = config or PoseConfig()
        self._model_path = ensure_pose_model(self.config.model_path, self.config.model_url)
        self._delegate_used: str = ""
        self._landmarker = self._init_landmarker()

    @property
    def delegate_used(self) -> str:
        """Return the active MediaPipe delegate ('gpu' or 'cpu')."""
        return self._delegate_used

    def _running_mode(self) -> vision.RunningMode:
        mode = self.config.running_mode.lower()
        if mode == "video":
            return vision.RunningMode.VIDEO
        if mode == "image":
            return vision.RunningMode.IMAGE
        raise ValueError(f"Unsupported running_mode: {self.config.running_mode!r}")

    def _create_landmarker(self, delegate: mp_python.BaseOptions.Delegate) -> vision.PoseLandmarker:
        options = vision.PoseLandmarkerOptions(
            base_options=mp_python.BaseOptions(
                model_asset_path=str(self._model_path),
                delegate=delegate,
            ),
            running_mode=self._running_mode(),
            num_poses=self.config.num_poses,
            min_pose_detection_confidence=self.config.min_pose_detection_confidence,
            min_pose_presence_confidence=self.config.min_pose_presence_confidence,
            min_tracking_confidence=self.config.min_tracking_confidence,
        )
        return vision.PoseLandmarker.create_from_options(options)

    def _init_landmarker(self) -> vision.PoseLandmarker:
        pref = self.config.delegate.lower()
        if pref == "cpu":
            self._delegate_used = "cpu"
            return self._create_landmarker(mp_python.BaseOptions.Delegate.CPU)
        if pref == "gpu":
            self._delegate_used = "gpu"
            return self._create_landmarker(mp_python.BaseOptions.Delegate.GPU)
        if pref != "auto":
            raise ValueError(f"Unsupported delegate: {self.config.delegate!r}")

        try:
            landmarker = self._create_landmarker(mp_python.BaseOptions.Delegate.GPU)
            self._delegate_used = "gpu"
            logger.info("BlazePose loaded on GPU delegate")
            return landmarker
        except Exception as exc:
            logger.info("GPU delegate unavailable (%s); falling back to CPU", exc)
            self._delegate_used = "cpu"
            return self._create_landmarker(mp_python.BaseOptions.Delegate.CPU)

    def estimate(
        self,
        frame: np.ndarray,
        *,
        is_bgr: bool = True,
        timestamp_ms: int | None = None,
    ) -> PoseResult:
        """Run pose estimation on a single image frame."""
        if frame is None or frame.size == 0:
            raise ValueError("Input frame is empty")

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) if is_bgr else frame
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        t0 = time.perf_counter()
        if self._running_mode() == vision.RunningMode.VIDEO:
            if timestamp_ms is None:
                raise ValueError("timestamp_ms is required when running_mode='video'")
            result = self._landmarker.detect_for_video(mp_image, timestamp_ms)
        else:
            result = self._landmarker.detect(mp_image)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        landmarks_2d = _convert_landmarks(
            result.pose_landmarks[0] if result.pose_landmarks else None
        )
        landmarks_3d = _convert_landmarks(
            result.pose_world_landmarks[0] if result.pose_world_landmarks else None
        )

        return PoseResult(
            detected=bool(landmarks_2d),
            landmarks_2d=landmarks_2d,
            landmarks_3d=landmarks_3d,
            latency_ms=latency_ms,
        )

    def close(self) -> None:
        """Release MediaPipe landmarker resources."""
        if getattr(self, "_landmarker", None) is not None:
            self._landmarker.close()
            self._landmarker = None

    def __enter__(self) -> PoseEstimator:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
