"""Configuration settings and model management for the Align backend."""

from dataclasses import dataclass, field
from pathlib import Path
import urllib.request

BACKEND_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BACKEND_DIR.parent
MODELS_DIR = BACKEND_DIR / "models"

DEFAULT_POSE_MODEL_FILENAME = "pose_landmarker_lite.task"
DEFAULT_POSE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
)


@dataclass(frozen=True)
class PoseConfig:
    """Configuration for MediaPipe BlazePose landmarker."""

    model_path: Path = field(default_factory=lambda: MODELS_DIR / DEFAULT_POSE_MODEL_FILENAME)
    model_url: str = DEFAULT_POSE_MODEL_URL
    num_poses: int = 1
    delegate: str = "auto"  # "auto" (GPU -> CPU fallback), "gpu", or "cpu"
    running_mode: str = "image"  # "image" or "video"
    min_pose_detection_confidence: float = 0.5
    min_pose_presence_confidence: float = 0.5
    min_tracking_confidence: float = 0.5


@dataclass(frozen=True)
class CameraConfig:
    """Configuration for webcam or video file capture."""

    source: int | str = 0
    width: int | None = None
    height: int | None = None
    fps: int | None = None


def ensure_pose_model(
    model_path: Path = MODELS_DIR / DEFAULT_POSE_MODEL_FILENAME,
    model_url: str = DEFAULT_POSE_MODEL_URL,
) -> Path:
    """Ensure the BlazePose .task model file exists locally, downloading if missing."""
    model_path = Path(model_path)
    if not model_path.exists():
        model_path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(model_url, str(model_path))
    return model_path
