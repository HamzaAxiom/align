"""Streaming BlazePose latency, FPS, and landmark visibility benchmark."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

# Allow running directly via `python training/experiments/benchmark_pose.py`
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.config import CameraConfig, PoseConfig
from backend.engine.camera import CameraSource
from backend.engine.pose_estimator import PoseEstimator


def benchmark_video(
    source: int | str,
    *,
    warmup_frames: int = 5,
    delegate: str = "auto",
) -> dict[str, float]:
    """Stream frames from a video file or camera and report pose estimation metrics."""
    latencies_ms: list[float] = []
    det_counts: list[int] = []
    visibilities: list[float] = []

    pose_cfg = PoseConfig(delegate=delegate)
    cam_cfg = CameraConfig(source=source)

    with PoseEstimator(pose_cfg) as estimator, CameraSource(cam_cfg) as camera:
        print(f"BlazePose delegate: {estimator.delegate_used}")
        for frame_idx, frame in enumerate(camera.frames()):
            result = estimator.estimate(frame, is_bgr=True)
            if frame_idx < warmup_frames:
                continue

            latencies_ms.append(result.latency_ms)
            det_counts.append(1 if result.detected else 0)
            if result.detected:
                visibilities.append(result.mean_visibility)

    if not latencies_ms:
        raise RuntimeError("No frames evaluated after warmup.")

    lat = np.array(latencies_ms, dtype=np.float64)
    metrics = {
        "frames": float(len(lat)),
        "fps": float(1000.0 / lat.mean()),
        "mean_latency_ms": float(lat.mean()),
        "p95_latency_ms": float(np.percentile(lat, 95)),
        "detection_rate": float(np.mean(det_counts)),
        "mean_visibility": float(np.mean(visibilities)) if visibilities else 0.0,
    }

    print(f"Frames tested : {int(metrics['frames'])} (+{warmup_frames} warmup)")
    print(f"FPS           : {metrics['fps']:.2f}")
    print(
        f"Mean latency  : {metrics['mean_latency_ms']:.2f} ms "
        f"(p95: {metrics['p95_latency_ms']:.2f} ms)"
    )
    print(f"Detection rate: {metrics['detection_rate']:.2%}")
    print(f"Avg visibility: {metrics['mean_visibility']:.3f}")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark BlazePose on a video or webcam.")
    parser.add_argument(
        "--source",
        default="0",
        help="Video file path or webcam index (default: 0).",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=5,
        help="Number of warmup frames to exclude from stats (default: 5).",
    )
    parser.add_argument(
        "--delegate",
        choices=("auto", "gpu", "cpu"),
        default="auto",
        help="MediaPipe delegate preference (default: auto).",
    )
    args = parser.parse_args()

    source: int | str = int(args.source) if args.source.isdigit() else args.source
    benchmark_video(source, warmup_frames=args.warmup, delegate=args.delegate)


if __name__ == "__main__":
    main()
