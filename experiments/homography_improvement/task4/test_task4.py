import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import game_config  # noqa: E402
import weights  # noqa: E402
from calibration_compare import carlos_camera_to_world, court_model, holdout_errors  # noqa: E402
from recovery_tracking import RecoveryTracker, team  # noqa: E402

ROOT = HERE.parents[2]


def solid(bgr):
    """Imagem 100x60 da cor dada; a caixa inteira cobre o tronco."""
    return np.full((100, 60, 3), bgr, np.uint8), [0, 0, 60, 100]


class WeightsTests(unittest.TestCase):
    def test_weights_env_override(self):
        with tempfile.NamedTemporaryFile(suffix='.pth') as f:
            os.environ['CV_DETECTOR_WEIGHTS'] = f.name
            try:
                self.assertEqual(weights.detector_path(), Path(f.name))
            finally:
                del os.environ['CV_DETECTOR_WEIGHTS']

    def test_weights_fallback_order(self):
        path = weights.detector_path()
        self.assertTrue(path.name == 'rfdetr-m-basketball.pth')
        self.assertEqual(weights.reid_path('x1_0').name, 'osnet_x1_0_msmt17.pth')


class GameConfigTests(unittest.TestCase):
    def tearDown(self):
        game_config.activate(game_config.DEFAULT)

    def test_default_config_matches_original_rules(self):
        pink = cv2.cvtColor(np.uint8([[[160, 200, 200]]]), cv2.COLOR_HSV2BGR)[0, 0].tolist()
        green = cv2.cvtColor(np.uint8([[[60, 200, 200]]]), cv2.COLOR_HSV2BGR)[0, 0].tolist()
        self.assertEqual(team(*solid(pink)), 'pink')
        self.assertEqual(team(*solid(green)), 'official')
        self.assertEqual(team(*solid([20, 20, 20])), 'black')
        self.assertEqual(team(*solid([200, 200, 200])), 'unknown')

    def test_custom_team_names_are_tracked(self):
        game_config.activate(game_config.load(ROOT / 'experiments/homography_improvement/configs/paulista_final.json'))
        names = game_config.team_names()
        tracker = RecoveryTracker(max_per_team=None)
        people = [{'bbox': np.array([x * 30., 20, x * 30 + 20, 100]), 'confidence': .95, 'team': names[x % 2],
                   'world': np.array([x, 5.]), 'association_world': np.array([x, 5.]),
                   'appearance': np.ones((16, 4), np.float32) / 64, 'index': x} for x in [2, 4, 6, 8]]
        self.assertEqual(len(tracker.update(people)), 4)

    def test_best_selection_keeps_black_jersey_with_white_number(self):
        cfg = game_config.load(ROOT / 'experiments/homography_improvement/configs/paulista_e2.json')
        image = np.full((100, 60, 3), 20, np.uint8)
        image[30:45, 15:45] = 230  # número branco: ~40% do recorte do tronco
        box = [0, 0, 60, 100]
        cfg['team_selection'] = 'first'
        game_config.activate(cfg)
        self.assertEqual(team(image, box), 'white')
        cfg['team_selection'] = 'best'
        self.assertEqual(team(image, box), 'black')

    def test_in_court_margin(self):
        self.assertTrue(game_config.in_court([15.5, 11.5]))
        self.assertFalse(game_config.in_court([15.7, 5]))
        self.assertFalse(game_config.in_court([15.5, 5], margin=0))

    def test_run_game_missing_video_fails_fast(self):
        result = subprocess.run([sys.executable, str(HERE.parent / 'run_game.py'), '--video', 'nao/existe.mp4', 'detect'],
                                capture_output=True, text=True, cwd=ROOT)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('vídeo não encontrado', result.stderr)


class CalibrationTests(unittest.TestCase):
    calib = json.loads((ROOT / 'assets/calibration/Paulista_E2_DRIBLE_CERTO_IFC_vs_UNIMED_COHAB.json').read_text())

    def test_carlos_conversion_keeps_court_frame(self):
        G = carlos_camera_to_world(self.calib)
        errors = holdout_errors(G, self.calib, court_model(self.calib))
        self.assertLess(errors['m']['mediana'], .3)
        # A linha de fundo (y = 0) fica mais longe da câmera, então mais acima na imagem.
        inv = np.linalg.inv(G)
        top = inv @ [7.5, 0, 1]
        bottom = inv @ [7.5, 11, 1]
        self.assertLess(top[1] / top[2], bottom[1] / bottom[2])

    def test_holdout_errors_zero_for_exact_homography(self):
        court = court_model(self.calib)
        G = carlos_camera_to_world(self.calib)
        inv = np.linalg.inv(G)

        def pixel(xy):
            p = inv @ [xy[0], xy[1], 1]
            return [float(p[0] / p[2]), float(p[1] / p[2])]

        (cx, cy), r, _, _ = court.arcs_m['arco de 2 pontos']
        synthetic = {'points': [{'id': 6, **dict(zip('uv', pixel(court.keypoints_m[6])))}],
                     'lines': [{'name': 'linha de fundo', 'pixels': [pixel([3, 0]), pixel([12, 0])]}],
                     'arcs': [{'name': 'arco de 2 pontos', 'pixels': [pixel([cx, cy + r])]}]}
        errors = holdout_errors(G, synthetic, court)
        self.assertLess(errors['m']['max'], 1e-3)
        self.assertLess(errors['px']['max'], .05)


if __name__ == '__main__':
    unittest.main()
