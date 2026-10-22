"""Confere a nota de encaixe pelas linhas com uma câmera sintética de H conhecida."""

import unittest
from pathlib import Path

import cv2
import numpy as np

from src.homography.line_fit import LineFitScorer, refine_homography


ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = cv2.imread(str(ROOT / "assets/court_3x3_template_right.png"))
PIXELS_PER_METER = 30.0

# Template -> câmera: perspectiva de uma câmera lateral, 960x540.
TEMPLATE_TO_CAMERA = cv2.getPerspectiveTransform(
    np.float32([[19, 20], [349, 20], [349, 470], [19, 470]]),
    np.float32([[300, 120], [880, 150], [940, 520], [40, 460]]),
)
CAMERA_TO_TEMPLATE = np.linalg.inv(TEMPLATE_TO_CAMERA)


def synthetic_camera_frame() -> np.ndarray:
    """Piso vermelho com as linhas do template pintadas pela H conhecida."""
    floor = np.full((540, 960, 3), (40, 40, 190), dtype=np.uint8)
    lines = cv2.warpPerspective(TEMPLATE, TEMPLATE_TO_CAMERA, (960, 540))
    lines = cv2.dilate(lines, np.ones((2, 2), np.uint8))
    white = np.all(lines > 150, axis=2)
    floor[white] = (245, 245, 245)
    return floor


class LineFitScorerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.scorer = LineFitScorer(synthetic_camera_frame(), TEMPLATE, PIXELS_PER_METER)

    def test_correct_homography_fits_lines(self) -> None:
        result = self.scorer.score(CAMERA_TO_TEMPLATE)
        self.assertLess(result.median_m, 0.05)
        self.assertGreater(result.found_fraction, 0.9)
        self.assertEqual(result.verdict, "EXCELENTE")

    def test_error_grows_when_court_is_shifted(self) -> None:
        errors = []
        for shift_m in (0.0, 0.2, 0.5):
            shift = np.array([[1, 0, shift_m * PIXELS_PER_METER], [0, 1, 0], [0, 0, 1.0]])
            errors.append(self.scorer.score(shift @ CAMERA_TO_TEMPLATE).median_m)
        self.assertLess(errors[0], errors[1])
        self.assertLess(errors[1], errors[2])
        self.assertNotEqual(
            self.scorer.score(
                np.array([[1, 0, 15.0], [0, 1, 0], [0, 0, 1.0]]) @ CAMERA_TO_TEMPLATE
            ).verdict,
            "EXCELENTE",
        )

    def test_four_point_fit_is_not_mistaken_for_precision(self) -> None:
        # Com os 4 cantos deslocados 1 m, a H passa exatamente pelos 4 pontos
        # (erro de ajuste zero), mas o encaixe nas linhas denuncia o erro.
        wrong_target = np.float32([[19, 50], [349, 50], [349, 500], [19, 500]])
        camera_corners = cv2.perspectiveTransform(
            np.float32([[19, 20], [349, 20], [349, 470], [19, 470]]).reshape(-1, 1, 2),
            TEMPLATE_TO_CAMERA,
        ).reshape(-1, 2)
        fitted = cv2.getPerspectiveTransform(camera_corners, wrong_target)
        self.assertEqual(self.scorer.score(fitted).verdict, "REVISAR")


def textured_frame() -> np.ndarray:
    """Folhagem/pedra: manchas claras pequenas espalhadas por todo o frame."""
    rng = np.random.default_rng(0)
    frame = np.full((540, 960, 3), 70, dtype=np.uint8)
    for _ in range(9000):
        x, y = rng.integers(0, 960), rng.integers(0, 540)
        angle = rng.uniform(0, np.pi)
        length = rng.integers(4, 14)
        end = (int(x + length * np.cos(angle)), int(y + length * np.sin(angle)))
        cv2.line(frame, (int(x), int(y)), end, (235, 235, 235), 2)
    return frame


class TexturedFrameTest(unittest.TestCase):
    def test_texture_is_not_mistaken_for_a_good_fit(self) -> None:
        # Sem quadra nenhuma no frame: nenhuma homografia pode sair EXCELENTE/BOM.
        scorer = LineFitScorer(textured_frame(), TEMPLATE, PIXELS_PER_METER)
        stretched = cv2.getPerspectiveTransform(
            np.float32([[0, 0], [960, 0], [960, 540], [0, 540]]),
            np.float32([[19, 20], [349, 20], [349, 470], [19, 470]]),
        )
        for homography in (CAMERA_TO_TEMPLATE, stretched):
            self.assertNotIn(scorer.score(homography).verdict, ("EXCELENTE", "BOM"))

    def test_true_fit_is_sharp(self) -> None:
        scorer = LineFitScorer(synthetic_camera_frame(), TEMPLATE, PIXELS_PER_METER)
        self.assertGreater(scorer.score(CAMERA_TO_TEMPLATE).sharpness, 3.0)

    def test_4k_frame_gives_the_same_score(self) -> None:
        # Frames grandes são reduzidos na detecção; a nota não pode depender disso.
        big = cv2.resize(synthetic_camera_frame(), None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST)
        scale = np.diag([4.0, 4.0, 1.0])
        scorer = LineFitScorer(big, TEMPLATE, PIXELS_PER_METER)
        result = scorer.score(CAMERA_TO_TEMPLATE @ np.linalg.inv(scale))
        self.assertEqual(result.verdict, "EXCELENTE")


class RefineHomographyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.scorer = LineFitScorer(synthetic_camera_frame(), TEMPLATE, PIXELS_PER_METER)
        cls.corners = np.float32([[19, 20], [349, 20], [349, 470], [19, 470]])

    def test_recovers_court_shifted_by_one_meter(self) -> None:
        for dx, dy in ((30.0, 15.0), (30.0, 0.0), (0.0, 30.0), (-30.0, -15.0)):  # até ~1 m
            shift = np.array([[1, 0, dx], [0, 1, dy], [0, 0, 1.0]])
            result = refine_homography(self.scorer, shift @ CAMERA_TO_TEMPLATE, self.corners)
            self.assertTrue(result.improved)
            self.assertGreater(result.before.median_m, 0.3)
            self.assertLess(result.after.median_m, 0.05)

    def test_keeps_homography_when_already_correct(self) -> None:
        result = refine_homography(self.scorer, CAMERA_TO_TEMPLATE, self.corners)
        self.assertLess(result.after.median_m, 0.05)
        grid = np.mgrid[19:350:30, 20:471:30].reshape(2, -1).T.astype(np.float64)
        camera = cv2.perspectiveTransform(grid.reshape(-1, 1, 2), TEMPLATE_TO_CAMERA)
        moved = cv2.perspectiveTransform(camera, result.camera_to_template).reshape(-1, 2)
        self.assertLess(np.median(np.linalg.norm(moved - grid, axis=1)) / PIXELS_PER_METER, 0.05)


if __name__ == "__main__":
    unittest.main()
