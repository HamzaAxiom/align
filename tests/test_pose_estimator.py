"""Unit tests for PoseEstimator and visualization helpers."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from backend.config import PoseConfig
from backend.engine.pose_estimator import Landmark, PoseEstimator, PoseResult
from backend.engine.visualization import draw_pose, to_world_plot_coords


def _fake_raw_landmarks(count: int = 33) -> list[SimpleNamespace]:
    return [
        SimpleNamespace(
            x=0.5,
            y=0.4,
            z=-0.1,
            visibility=0.9,
            presence=0.95,
        )
        for _ in range(count)
    ]


class TestPoseEstimator(unittest.TestCase):
    def test_pose_result_mean_visibility(self) -> None:
        empty = PoseResult(detected=False, landmarks_2d=[], landmarks_3d=[], latency_ms=1.0)
        self.assertEqual(empty.mean_visibility, 0.0)

        lms = [Landmark(0.1, 0.2, 0.3, visibility=0.8), Landmark(0.2, 0.3, 0.4, visibility=0.6)]
        res = PoseResult(detected=True, landmarks_2d=lms, landmarks_3d=lms, latency_ms=2.0)
        self.assertAlmostEqual(res.mean_visibility, 0.7)

    @patch("backend.engine.pose_estimator.ensure_pose_model", return_value=Path("fake.task"))
    @patch("backend.engine.pose_estimator.vision.PoseLandmarker.create_from_options")
    def test_auto_delegate_falls_back_to_cpu(
        self,
        mock_create: MagicMock,
        _mock_ensure: MagicMock,
    ) -> None:
        cpu_landmarker = MagicMock()
        mock_create.side_effect = [RuntimeError("GPU unavailable"), cpu_landmarker]

        with PoseEstimator(PoseConfig(delegate="auto")) as estimator:
            self.assertEqual(estimator.delegate_used, "cpu")
            self.assertEqual(mock_create.call_count, 2)

        cpu_landmarker.close.assert_called_once()

    @patch("backend.engine.pose_estimator.ensure_pose_model", return_value=Path("fake.task"))
    @patch("backend.engine.pose_estimator.vision.PoseLandmarker.create_from_options")
    def test_estimate_returns_2d_and_3d_landmarks(
        self,
        mock_create: MagicMock,
        _mock_ensure: MagicMock,
    ) -> None:
        fake_landmarker = MagicMock()
        fake_landmarker.detect.return_value = SimpleNamespace(
            pose_landmarks=[_fake_raw_landmarks()],
            pose_world_landmarks=[_fake_raw_landmarks()],
        )
        mock_create.return_value = fake_landmarker

        frame = np.zeros((120, 160, 3), dtype=np.uint8)
        with PoseEstimator(PoseConfig(delegate="cpu")) as estimator:
            res = estimator.estimate(frame, is_bgr=True)

        self.assertTrue(res.detected)
        self.assertEqual(len(res.landmarks_2d), 33)
        self.assertEqual(len(res.landmarks_3d), 33)
        self.assertGreaterEqual(res.latency_ms, 0.0)
        self.assertAlmostEqual(res.mean_visibility, 0.9)

    def test_draw_pose_and_world_plot_coords(self) -> None:
        img = np.zeros((100, 100, 3), dtype=np.uint8)
        lms = [Landmark(x=0.5, y=0.5, z=-0.2, visibility=1.0) for _ in range(33)]
        annotated = draw_pose(img, lms)
        self.assertEqual(annotated.shape, img.shape)
        self.assertGreater(int(annotated.sum()), 0)

        xs, ys, zs = to_world_plot_coords(lms)
        self.assertEqual(len(xs), 33)
        self.assertAlmostEqual(float(ys[0]), -0.2)
        self.assertAlmostEqual(float(zs[0]), -0.5)


if __name__ == "__main__":
    unittest.main()
