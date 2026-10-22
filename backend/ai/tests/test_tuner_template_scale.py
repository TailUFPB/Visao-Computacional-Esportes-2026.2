"""Confere a escala em metros do tuner com o template de meia quadra 3x3."""

import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from scripts.homography_tuner import HomographyTuner, ascii_text, load_template_scale


ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "assets/court_3x3_template.png"


class TemplateScaleTest(unittest.TestCase):
    def test_reads_scale_from_template_json(self) -> None:
        scale = load_template_scale(TEMPLATE)
        self.assertIsNotNone(scale)
        self.assertEqual(scale["pixels_per_meter"], 30.0)
        self.assertEqual(scale["margin_px"], 20)

    def test_template_without_json_has_no_scale(self) -> None:
        self.assertIsNone(load_template_scale(ROOT / "assets/Background_2.png"))

    def test_fresh_calibration_starts_on_court_corners_in_meters(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            camera = Path(directory) / "camera.png"
            cv2.imwrite(str(camera), np.zeros((360, 640, 3), dtype=np.uint8))

            tuner = HomographyTuner(camera, TEMPLATE, None, Path(directory) / "out.json")

            self.assertEqual(tuner.meters_per_px, (1 / 30.0, 1 / 30.0))
            np.testing.assert_allclose(
                tuner.target_points,
                [[20, 20], [470, 20], [470, 350], [20, 350]],
            )
            # 30 px de erro no template valem 1 m.
            tuner.target_points[0] += [30.0, 0.0]
            tuner._update_metrics(np.eye(3))
            projected_error_m = tuner.errors_m[0]
            self.assertGreater(projected_error_m, 0)
            self.assertAlmostEqual(
                projected_error_m, tuner.errors[0] / 30.0, places=6
            )

    def test_lpb_template_has_basket_on_the_right(self) -> None:
        template = ROOT / "assets/court_3x3_template_right.png"
        scale = load_template_scale(template)
        self.assertEqual(scale["basket_side"], "right")
        self.assertEqual(scale["pixels_per_meter"], 30.0)
        # Cesta à direita: os cantos da linha de fundo têm o maior x.
        corners = np.asarray(scale["court_corners_px"])
        self.assertTrue(np.all(corners[:2, 0] > corners[2:, 0]))
        # Mesma quadra em metros: 15 m de fundo, 11 m de profundidade.
        np.testing.assert_allclose(np.linalg.norm(corners[1] - corners[0]), 15 * 30)
        np.testing.assert_allclose(np.linalg.norm(corners[2] - corners[1]), 11 * 30)

        with tempfile.TemporaryDirectory() as directory:
            camera = Path(directory) / "camera.png"
            cv2.imwrite(str(camera), np.zeros((360, 640, 3), dtype=np.uint8))
            tuner = HomographyTuner(camera, template, None, Path(directory) / "out.json")
            # Moldura na ordem da tela: sup. esq., sup. dir., inf. dir., inf. esq.
            np.testing.assert_allclose(
                tuner.target_points,
                [[19, 20], [349, 20], [349, 470], [19, 470]],
            )

    def test_ascii_text_removes_accents(self) -> None:
        self.assertEqual(ascii_text("Jogo12_MANÍACOS.json"), "Jogo12_MANIACOS.json")


if __name__ == "__main__":
    unittest.main()
