import json
import tempfile
import unittest
from pathlib import Path

from scripts.evaluate_homography import evaluate


class EvaluateHomographyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.root = Path(self.temp_dir.name)
        self.calibration = self.root / "calibration.json"
        self.calibration.write_text(
            json.dumps(
                {
                    "pontos_original": [
                        {"id": 1, "x": 0, "y": 0},
                        {"id": 2, "x": 10, "y": 0},
                        {"id": 3, "x": 10, "y": 10},
                        {"id": 4, "x": 0, "y": 10},
                    ],
                    "pontos_target": [
                        {"id": 1, "x": 0, "y": 0},
                        {"id": 2, "x": 10, "y": 0},
                        {"id": 3, "x": 10, "y": 10},
                        {"id": 4, "x": 0, "y": 10},
                    ],
                }
            ),
            encoding="utf-8",
        )
        self.references = {
            "target_court_corners_px": [[0, 0], [10, 0], [10, 10], [0, 10]],
            "court_corners_m": [[0, 0], [10, 0], [10, 10], [0, 10]],
            "references": [
                {"name": "center", "image_px": [5, 5], "court_m": [5, 5]},
                {"name": "far-corner", "image_px": [9, 1], "court_m": [9, 1]},
            ],
        }

    def test_identity_calibration_has_zero_error(self) -> None:
        report = evaluate(self.calibration, self.references)
        self.assertEqual(report["reference_count"], 2)
        self.assertAlmostEqual(report["error_m"]["rmse"], 0.0, places=5)
        self.assertEqual([point["name"] for point in report["points"]], ["center", "far-corner"])

    def test_target_pixel_to_meter_scale_is_applied(self) -> None:
        self.references["court_corners_m"] = [[0, 0], [20, 0], [20, 30], [0, 30]]
        self.references["references"][0]["court_m"] = [10, 15]
        self.references["references"][1]["court_m"] = [18, 3]
        report = evaluate(self.calibration, self.references)
        self.assertAlmostEqual(report["error_m"]["rmse"], 0.0, places=4)

    def test_references_require_four_valid_court_corners(self) -> None:
        self.references["target_court_corners_px"] = [[0, 0], [10, 0], [10, 10]]
        with self.assertRaisesRegex(ValueError, "quatro target_court_corners_px"):
            evaluate(self.calibration, self.references)

    def test_references_must_be_independent_data(self) -> None:
        self.references["references"] = []
        with self.assertRaisesRegex(ValueError, "references.*não vazia"):
            evaluate(self.calibration, self.references)

    def test_same_frame_cannot_reuse_a_calibration_point(self) -> None:
        data = json.loads(self.calibration.read_text(encoding="utf-8"))
        data["imagem_original"] = "/old/machine/calibration.png"
        self.calibration.write_text(json.dumps(data), encoding="utf-8")
        self.references["source_image"] = "calibration.png"
        self.references["references"][0]["image_px"] = [0, 0]
        with self.assertRaisesRegex(ValueError, "coincide com um ponto de calibração"):
            evaluate(self.calibration, self.references)

    def test_calibration_ids_must_match(self) -> None:
        data = json.loads(self.calibration.read_text(encoding="utf-8"))
        data["pontos_target"] = data["pontos_target"][:-1]
        self.calibration.write_text(json.dumps(data), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "IDs dos pontos"):
            evaluate(self.calibration, self.references)


if __name__ == "__main__":
    unittest.main()
