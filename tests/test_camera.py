"""Unit tests for CameraSource."""

from __future__ import annotations

import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from backend.config import CameraConfig
from backend.engine.camera import CameraSource


class TestCameraSource(unittest.TestCase):
    @patch("backend.engine.camera.cv2.VideoCapture")
    def test_raises_when_source_cannot_be_opened(self, mock_vc: MagicMock) -> None:
        cap = MagicMock()
        cap.isOpened.return_value = False
        mock_vc.return_value = cap

        with self.assertRaises(RuntimeError):
            CameraSource(CameraConfig(source="missing.mp4"))

    @patch("backend.engine.camera.cv2.VideoCapture")
    def test_frames_yields_until_eof_and_releases(self, mock_vc: MagicMock) -> None:
        frame1 = np.zeros((10, 10, 3), dtype=np.uint8)
        frame2 = np.ones((10, 10, 3), dtype=np.uint8)
        cap = MagicMock()
        cap.isOpened.return_value = True
        cap.read.side_effect = [(True, frame1), (True, frame2), (False, None)]
        mock_vc.return_value = cap

        with CameraSource(CameraConfig(source=0)) as cam:
            frames = list(cam.frames())

        self.assertEqual(len(frames), 2)
        cap.release.assert_called_once()


if __name__ == "__main__":
    unittest.main()
