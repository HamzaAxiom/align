"""Skeleton drawing and 3D coordinate helpers for debugging and evaluation."""

from __future__ import annotations

from typing import Sequence

import cv2
import numpy as np

from backend.engine.pose_estimator import Landmark

# BlazePose 33-landmark body connections
POSE_CONNECTIONS: tuple[tuple[int, int], ...] = (
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),  # Arms & shoulders
    (11, 23), (12, 24), (23, 24),                      # Torso
    (23, 25), (25, 27), (27, 29), (29, 31),            # Left leg & foot
    (24, 26), (26, 28), (28, 30), (30, 32),            # Right leg & foot
)


def draw_pose(
    image: np.ndarray,
    landmarks_2d: Sequence[Landmark],
    *,
    is_bgr: bool = False,
) -> np.ndarray:
    """Draw BlazePose 2D landmarks and skeleton connections on a copy of the image."""
    out = image.copy()
    if not landmarks_2d:
        return out

    h, w = out.shape[:2]
    radius = max(4, min(h, w) // 150)
    thickness = max(2, radius // 2)

    line_color = (0, 255, 0)
    point_color = (0, 0, 255) if is_bgr else (255, 0, 0)

    pts = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks_2d]
    for i, j in POSE_CONNECTIONS:
        if i < len(pts) and j < len(pts):
            cv2.line(out, pts[i], pts[j], line_color, thickness)
    for x, y in pts:
        cv2.circle(out, (x, y), radius, point_color, -1)

    return out


def to_world_plot_coords(
    landmarks_3d: Sequence[Landmark],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert 3D world landmarks (meters) to (X, Z_depth, -Y_height) arrays for plotting."""
    xs = np.array([lm.x for lm in landmarks_3d], dtype=np.float64)
    ys = np.array([lm.z for lm in landmarks_3d], dtype=np.float64)   # depth (front/back)
    zs = np.array([-lm.y for lm in landmarks_3d], dtype=np.float64)  # flip y so head is up
    return xs, ys, zs
