"""Confere as mensagens da tecla A (ajuste automático) no tuner."""

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

from scripts import homography_tuner
from scripts.homography_tuner import HomographyTuner
from src.homography.line_fit import LineFitResult, RefinementResult
from tests.test_line_fit import CAMERA_TO_TEMPLATE, synthetic_camera_frame


ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "assets/court_3x3_template_right.png"


def fake_result(median_m: float) -> LineFitResult:
    points = np.zeros((100, 2))
    return LineFitResult(points, np.full(100, median_m), median_m, median_m, 1.0)


class AutoFitMessageTest(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        camera = Path(self.directory.name) / "camera.png"
        cv2.imwrite(str(camera), synthetic_camera_frame())
        self.tuner = HomographyTuner(
            camera, TEMPLATE, None, Path(self.directory.name) / "out.json"
        )

    def tearDown(self) -> None:
        self.directory.cleanup()

    def run_auto_fit(self, after_m: float) -> str:
        refined = RefinementResult(CAMERA_TO_TEMPLATE, fake_result(0.6), fake_result(after_m), True)
        with mock.patch.object(homography_tuner, "refine_homography", return_value=refined):
            self.tuner.auto_fit()
        return self.tuner.status_message

    def test_good_result_asks_to_check_and_save(self) -> None:
        message = self.run_auto_fit(0.14)
        self.assertIn("60 -> 14 cm", message)
        self.assertNotIn("AINDA LONGE", message)

    def test_result_still_bad_warns_to_move_closer(self) -> None:
        message = self.run_auto_fit(0.45)
        self.assertIn("AINDA LONGE", message)
        self.assertIn("1 m", message)

    def test_real_refinement_recovers_synthetic_court(self) -> None:
        shift = np.array([[1, 0, 30.0], [0, 1, 0], [0, 0, 1.0]])  # 1 m
        self.assertTrue(self.tuner._set_projection(np.linalg.inv(shift @ CAMERA_TO_TEMPLATE)))
        self.tuner.auto_fit()
        self.assertNotIn("AINDA LONGE", self.tuner.status_message)
        self.assertIn("Ajuste automatico", self.tuner.status_message)


if __name__ == "__main__":
    unittest.main()
