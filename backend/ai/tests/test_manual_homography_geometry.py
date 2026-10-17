"""Confere a orientacao camera -> target da H salva pelo tuner LPB."""

import json
import unittest
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
POINTS_JSON = (
    ROOT / "outputs/court_keypoints/lpb/manual_homography_lpb_tuned_v2.json"
)


# outputs/ não é versionado: o teste só roda onde a calibração do tuner existe.
@unittest.skipUnless(POINTS_JSON.is_file(), "calibração local do tuner ausente")
class ManualHomographyGeometryTest(unittest.TestCase):
    def test_camera_anchors_project_to_target_anchors(self) -> None:
        with POINTS_JSON.open(encoding="utf-8") as file:
            data = json.load(file)

        homography = np.asarray(data["homography_matrix"], dtype=np.float64)
        editor = data["projection_editor"]
        camera = np.asarray(editor["camera_anchors"], dtype=np.float64)
        target = np.asarray(editor["target_anchors"], dtype=np.float64)

        self.assertEqual(homography.shape, (3, 3))
        self.assertEqual(camera.shape, (4, 2))
        self.assertEqual(target.shape, (4, 2))
        projected = cv2.perspectiveTransform(
            camera.reshape(-1, 1, 2), homography
        ).reshape(-1, 2)
        errors = np.linalg.norm(projected - target, axis=1)
        self.assertLess(float(errors.max()), 0.1, errors.tolist())


if __name__ == "__main__":
    unittest.main()
