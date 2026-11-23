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

sys.path.insert(0, str(HERE.parents[2]))
from paulista_pipeline import resume_point  # noqa: E402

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


class Round2Tests(unittest.TestCase):
    def tearDown(self):
        game_config.activate(game_config.DEFAULT)

    def person(self, x, team='white', index=0):
        return {'bbox': np.array([x * 30., 20, x * 30 + 20, 100]), 'confidence': .95, 'team': team,
                'world': np.array([x, 5.]), 'association_world': np.array([x, 5.]),
                'appearance': np.ones((16, 4), np.float32) / 64, 'index': index}

    def test_splice_frames_map_clean_video_to_segment(self):
        import run_game
        video = Path('videos/paulista/trechos/Paulista_E2_DRIBLE_CERTO_IFC_vs_UNIMED_COHAB_238s.mp4')
        self.assertEqual(run_game.splice_frames(video), [267, 372, 702])
        self.assertEqual(run_game.splice_frames(Path('videos/outro.mp4')), [])

    def test_cut_opens_position_gate(self):
        game_config.activate(game_config.load(ROOT / 'experiments/homography_improvement/configs/paulista_final.json'))
        tracker = RecoveryTracker(max_per_team=None)
        tracker.update([self.person(2)])
        tracker.cut()
        moved = self.person(9)  # 7 m adiante, como depois de uma emenda
        (state, _), = tracker.update([moved])
        self.assertEqual(state.tid, 1)

    def test_active_quota_accepts_substitution(self):
        game_config.activate(game_config.load(ROOT / 'experiments/homography_improvement/configs/paulista_final.json'))
        for window, expected in [(None, 1), (30, 2)]:
            tracker = RecoveryTracker(max_per_team={'white': 1, 'blue': 1}, active_quota_frames=window)
            tracker.update([self.person(2)])
            for _ in range(40):
                tracker.update([])
            tracker.update([self.person(12)])
            self.assertEqual(len(tracker.states), expected)

    def test_soft_team_gate_relabels_track_by_votes(self):
        game_config.activate(game_config.load(ROOT / 'experiments/homography_improvement/configs/paulista_final.json'))
        strict = RecoveryTracker(max_per_team=None)
        soft = RecoveryTracker(max_per_team=None, team_mismatch_cost=.5, team_vote_decay=.9)
        for tracker in (strict, soft):
            tracker.update([self.person(2, 'white')])
            for _ in range(5):
                tracker.update([self.person(2, 'blue')])
        self.assertEqual(len(strict.states), 2)  # trava dura: a mesma pessoa vira dois IDs
        self.assertEqual(len(soft.states), 1)
        self.assertEqual(soft.states[0].team, 'blue')

    def test_swap_check_restores_identities_after_overlap(self):
        game_config.activate(game_config.load(ROOT / 'experiments/homography_improvement/configs/paulista_final.json'))
        a, b = np.r_[1., 0, 0], np.r_[0., 1, 0]  # aparências distintas (descritor neural)
        tracker = RecoveryTracker(max_per_team=None, swap_check={'overlap_iou': .1, 'window': 30, 'margin': .05})
        tracker.update([self.person(2, 'white', 0), self.person(6, 'white', 1)])
        first, second = sorted(tracker.states, key=lambda s: s.tid)
        first.descriptor_gallery, second.descriptor_gallery = [a], [b]

        def det(x, desc):
            return {'bbox': np.array([x, 0., x + 40, 100]), 'descriptor': desc, 'overlap': False}

        tracker.check_swaps([(first, det(100, b)), (second, det(110, a))])  # sobrepostos
        tracker.check_swaps([(first, det(300, b)), (second, det(100, a))])  # separados, aparência trocada
        self.assertEqual((first.tid, second.tid), (2, 1))
        self.assertEqual(tracker.swaps, 1)
        tracker.check_swaps([(first, det(300, b)), (second, det(100, a))])  # sem nova sobreposição: nada
        self.assertEqual(tracker.swaps, 1)

    def test_low_confidence_team_becomes_unknown(self):
        import team_model
        cfg = game_config.load(ROOT / 'experiments/homography_improvement/configs/paulista_final.json')
        cfg['team_model'] = {'light': 'white', 'dark': 'blue', 'mask': 'pose', 'min_confidence': .2}
        game_config.activate(cfg)
        teams = [[['white', .5], ['blue', .1], ['official', 1.]]]
        self.assertEqual([team_model.label(teams, 0, j) for j in range(3)], ['white', 'unknown', 'official'])


class AnnotatorAgreementTests(unittest.TestCase):
    def test_agreement_ignores_names(self):
        from compare_annotators import agreement
        a = {(1, 0): 'X', (2, 0): 'X', (2, 1): 'Y'}
        b = {(1, 0): 'joana', (2, 0): 'joana', (2, 1): 'maria', (3, 0): 'maria'}
        self.assertEqual(agreement(a, b)['concordancia_pares'], 1.)
        c = {(1, 0): 'p', (2, 0): 'q', (2, 1): 'q'}
        m = agreement(a, c)
        self.assertAlmostEqual(m['concordancia_pares'], 1 / 3)
        self.assertEqual(m['jaccard_mesma_pessoa'], 0.)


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


class DetectionCacheResumeTests(unittest.TestCase):
    """O cache de detecções é escrito em append e lido por índice de linha.

    Dois processos no mesmo arquivo duplicavam frames sem aviso, desalinhando pose, times,
    features e as referências de identidade. Agora isso falha alto.
    """

    def test_resumes_after_the_last_frame(self):
        self.assertEqual(resume_point([{'frame': i} for i in range(5)]), 5)

    def test_empty_cache_starts_from_zero(self):
        self.assertEqual(resume_point([]), 0)

    def test_refuses_repeated_frames(self):
        with self.assertRaises(SystemExit):
            resume_point([{'frame': 0}, {'frame': 1}, {'frame': 1}, {'frame': 2}])

    def test_refuses_frames_out_of_order(self):
        with self.assertRaises(SystemExit):
            resume_point([{'frame': 0}, {'frame': 2}, {'frame': 1}])


class ProductionTrackerTests(unittest.TestCase):
    def test_ids_follow_cache_detection_index(self):
        """Detecção de conf baixa no meio da lista: o ID tem de voltar ao índice certo do cache."""
        from production_tracker_eval import production_tracker, track
        rows = []
        for f in range(20):
            a = [100 + 2 * f, 200, 160 + 2 * f, 340, .9, 0]
            low = [600, 50, 620, 90, .3, 0]   # abaixo de 0,5: fora do rastreador
            b = [900 - 2 * f, 200, 960 - 2 * f, 340, .9, 0]
            late = [[400, 400, 460, 540, .9, 0]] if f >= 10 else []   # entra no meio: 3 frames até ter ID
            rows.append({'frame': f, 'detections': ([a, low, b] if f % 2 else [b, low, a]) + late})
        frames = [np.zeros((720, 1280, 3), np.uint8)] * len(rows)
        out = track(rows, frames, production_tracker())
        self.assertEqual([p['id'] for p in out[10]['players'] if p['detection_index'] == 3], [None])
        ids = {}
        for row, r in zip(rows, out):
            self.assertNotIn(1, [p['detection_index'] for p in r['players']])
            for p in r['players']:
                if p['id'] is not None and p['detection_index'] != 3:
                    x = row['detections'][p['detection_index']][0]
                    ids.setdefault('a' if x < 640 else 'b', set()).add(p['id'])
        self.assertEqual([len(ids['a']), len(ids['b'])], [1, 1])
        self.assertNotEqual(ids['a'], ids['b'])


if __name__ == '__main__':
    unittest.main()
