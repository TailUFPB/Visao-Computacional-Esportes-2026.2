"""Testes de geometria do fluxo manual para um target de meia quadra."""

import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from scripts.homography_tuner import HomographyTuner
from scripts.test_manual_homography_video import (
    court_bounds_polygon,
    filter_detections_by_court,
    load_manual_correspondences,
    minimap_overlay_size,
)


class ManualHalfcourtTest(unittest.TestCase):
    def test_fresh_calibration_uses_new_target_without_old_h(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            camera = root / "camera.png"
            target = root / "halfcourt.png"
            output = root / "halfcourt.json"
            cv2.imwrite(str(camera), np.zeros((360, 640, 3), dtype=np.uint8))
            cv2.imwrite(str(target), np.zeros((366, 320, 3), dtype=np.uint8))

            tuner = HomographyTuner(camera, target, None, output)
            self.assertEqual(tuner.background.shape[:2], (366, 320))
            self.assertTrue(np.all(tuner.target_anchors[:, 0] < 320))
            self.assertTrue(np.all(tuner.target_anchors[:, 0] > 0))
            tuner.save()

            saved = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(Path(saved["imagem_target"]).resolve(), target.resolve())
            _, dst, _, saved_target, h, _, target_size = load_manual_correspondences(output)
            self.assertEqual(saved_target.resolve(), target.resolve())
            self.assertEqual(target_size, (320, 366))
            self.assertTrue(np.all(dst[:, 0] < 320))
            self.assertEqual(h.shape, (3, 3))

    def test_old_target_json_is_not_reused(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            camera = root / "camera.png"
            target = root / "halfcourt.png"
            old_target = root / "fullcourt.png"
            old_json = root / "old.json"
            cv2.imwrite(str(camera), np.zeros((360, 640, 3), dtype=np.uint8))
            cv2.imwrite(str(target), np.zeros((366, 320, 3), dtype=np.uint8))
            data = {
                "imagem_target": str(old_target),
                "pontos_original": [],
                "pontos_target": [],
                "homography_matrix": np.eye(3).tolist(),
            }
            old_json.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "foi criado para 'fullcourt.png'"):
                HomographyTuner(camera, target, old_json, root / "new.json")

    def test_filter_uses_entire_background_and_preserves_aspect(self) -> None:
        polygon = court_bounds_polygon(320, 366, 10)
        np.testing.assert_array_equal(
            polygon.reshape(-1, 2),
            [[10, 10], [309, 10], [309, 355], [10, 355]],
        )
        detections = [
            [10, 10, 30, 20, 0.9, 1],
            [290, 10, 330, 20, 0.9, 1],
        ]
        kept, filtered, _ = filter_detections_by_court(
            detections, np.eye(3), polygon
        )
        self.assertEqual(kept, detections[:1])
        self.assertEqual(filtered, 1)
        # O target preserva sua proporção e ocupa, no máximo, metade do frame.
        # Em 640x360, a altura é o limite ativo: 180 px.
        self.assertEqual(minimap_overlay_size(320, 366, 640, 360), (157, 180))


if __name__ == "__main__":
    unittest.main()
