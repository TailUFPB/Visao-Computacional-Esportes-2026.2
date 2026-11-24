import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import game_config  # noqa: E402
from offline_refine import fill, flicker, relink  # noqa: E402


def player(tid, index, x, team='white', y=100):
    """Jogadora numa caixa 40x100 com o canto em (x, y); mundo = x/100."""
    return {'id': tid, 'detection_index': index, 'bbox': [x, y, x + 40, y + 100], 'foot_px': [x + 20, y + 100],
            'world': [x / 100, 5.], 'raw_world': [x / 100, 5.], 'source': 'pose', 'team': team, 'projectable': True}


def item(index, x, team='white', confidence=.9, overlap=False, y=100):
    return {'index': index, 'bbox': [x, y, x + 40, y + 100], 'foot': [x + 20, y + 100], 'world': [x / 100, 5.],
            'team': team, 'confidence': confidence, 'overlap': overlap, 'source': 'pose', 'projectable': True}


def frame(i, players, valid=True):
    return {'frame': i, 'valid': valid, 'reason': 'registered', 'camera_to_world': None, 'players': players}


class OfflineRefineTests(unittest.TestCase):
    def setUp(self):
        game_config.activate(game_config.load(None))
        self.white, self.black = game_config.team_names()[:2]

    def test_flicker_counts_short_gaps_and_coverage(self):
        rows = [frame(0, [player(1, 0, 0)]), frame(1, [player(None, 0, 0)]), frame(2, [player(1, 0, 0)]),
                frame(3, []), frame(4, []), frame(5, [player(1, 0, 0)])]
        m = flicker(rows)
        self.assertEqual(m['piscadas'], 2)
        self.assertAlmostEqual(m['com_id'], 3 / 4)

    def test_fill_uses_question_mark_detection_inside_gap(self):
        rows = [frame(0, [player(1, 0, 100, self.white)]), frame(1, [player(None, 3, 110, self.white)]),
                frame(2, [player(1, 0, 120, self.white)])]
        feats = [{'valid': True, 'items': [item(0, 100, self.white)]}, {'valid': True, 'items': [item(3, 110, self.white)]},
                 {'valid': True, 'items': [item(0, 120, self.white)]}]
        out = fill(rows, feats)
        self.assertEqual([p['id'] for p in out[1]['players']], [1])
        self.assertEqual(out[1]['players'][0]['detection_index'], 3)

    def test_fill_takes_low_confidence_detection_and_interpolates_the_rest(self):
        rows = [frame(0, [player(1, 0, 100, self.white)]), frame(1, []), frame(2, []), frame(3, [player(1, 0, 130, self.white)])]
        feats = [{'valid': True, 'items': []}, {'valid': True, 'items': [item(5, 110, self.white, confidence=.4)]},
                 {'valid': True, 'items': []}, {'valid': True, 'items': []}]
        out = fill(rows, feats)
        self.assertEqual(out[1]['players'][0]['detection_index'], 5)
        self.assertFalse(out[1]['players'][0].get('interpolated', False))
        filled = out[2]['players'][0]
        self.assertTrue(filled['interpolated'])
        self.assertEqual(filled['detection_index'], -1)
        np.testing.assert_allclose(filled['bbox'], [120, 100, 160, 200])

    def test_fill_refuses_opposite_team_and_other_ids(self):
        rows = [frame(0, [player(1, 0, 100, self.white), player(2, 1, 300, self.black)]),
                frame(1, [player(2, 1, 110, self.black)]),
                frame(2, [player(1, 0, 120, self.white), player(2, 1, 300, self.black)])]
        feats = [{'valid': True, 'items': []},
                 {'valid': True, 'items': [item(1, 110, self.black), item(4, 112, self.black, confidence=.5)]},
                 {'valid': True, 'items': []}]
        out = fill(rows, feats)
        ones = [p for p in out[1]['players'] if p['id'] == 1]
        self.assertEqual(len(ones), 1)
        self.assertTrue(ones[0]['interpolated'])

    def test_fill_skips_long_gaps_and_camera_cuts(self):
        rows = [frame(0, [player(1, 0, 100)])] + [frame(i, []) for i in range(1, 20)] + [frame(20, [player(1, 0, 100)])]
        self.assertEqual(sum(len(r['players']) for r in fill(rows, [{'valid': True, 'items': []}] * 21)), 2)
        rows = [frame(0, [player(1, 0, 100)]), frame(1, [], valid=False), frame(2, [player(1, 0, 100)])]
        self.assertEqual(sum(len(r['players']) for r in fill(rows, [{'valid': True, 'items': []}] * 3)), 2)

    def test_fill_long_gap_takes_only_nearby_detections(self):
        # Lacuna de 30 frames: acima de max_gap não interpola, mas aceita a detecção perto da
        # posição esperada na quadra (detect_gap); a detecção longe fica sem ID. A detecção aceita
        # parte a lacuna em duas de 15 frames, que a segunda passada curta interpola.
        rows = [frame(0, [player(1, 0, 100)])] + [frame(i, []) for i in range(1, 30)] + [frame(30, [player(1, 0, 400)])]
        feats = [{'valid': True, 'items': []} for _ in range(31)]
        feats[15]['items'] = [item(2, 250)]
        feats[16]['items'] = [item(3, 900)]
        out = fill(rows, feats, detect_gap=45)
        self.assertEqual([(p['id'], p['detection_index']) for p in out[15]['players']], [(1, 2)])
        self.assertTrue(all(p['interpolated'] for p in out[16]['players']))
        self.assertNotIn(3, [p['detection_index'] for r in out for p in r['players']])
        without_second = fill(rows, feats, max_gap=10, detect_gap=45)
        self.assertEqual(without_second[16]['players'], [])

    def test_fill_with_long_gaps_interpolates_each_frame_once(self):
        # detect_gap > max_gap faz uma segunda passada curta; a primeira não pode interpolar também,
        # senão a mesma lacuna curta recebia a posição estimada duas vezes (o mesmo ID duas vezes na linha)
        rows = [frame(0, [player(1, 0, 100, self.white)])] + [frame(k, []) for k in range(1, 5)] + \
               [frame(5, [player(1, 0, 150, self.white)])] + [frame(k, []) for k in range(6, 26)] + \
               [frame(26, [player(1, 0, 360, self.white)])]
        feats = [{'valid': True, 'items': []} for _ in range(27)]
        feats[16]['items'] = [item(7, 255, self.white)]  # no meio da lacuna longa, perto da posição esperada
        out = fill(rows, feats, max_gap=15, detect_gap=45, world_gate=1.2, gate_speed=2.)
        for r in out:
            ids = [p['id'] for p in r['players'] if p['id'] is not None]
            self.assertEqual(len(ids), len(set(ids)), (r['frame'], r['players']))
        self.assertEqual(out[16]['players'][0]['detection_index'], 7)  # a lacuna longa ganhou a detecção
        self.assertTrue(all(len(out[k]['players']) == 1 for k in range(1, 26)))  # e o resto foi interpolado, uma vez
        self.assertTrue(all(out[k]['players'][0].get('interpolated') for k in list(range(1, 5)) + list(range(6, 16))))

    def test_fill_gives_one_detection_to_one_id(self):
        rows = [frame(0, [player(1, 0, 100), player(2, 1, 104)]), frame(1, []), frame(2, [player(1, 0, 100), player(2, 1, 104)])]
        feats = [{'valid': True, 'items': []}, {'valid': True, 'items': [item(7, 102)]}, {'valid': True, 'items': []}]
        out = fill(rows, feats)
        observed = [p for p in out[1]['players'] if not p.get('interpolated')]
        self.assertEqual(len(observed), 1)
        self.assertEqual(len(out[1]['players']), 2)


def crossing(swap_after=True):
    """Duas companheiras (A e B) se cruzam nos frames 10–12; o tracker troca os IDs se swap_after."""
    A, B = np.eye(4)[0], np.eye(4)[1]
    rows, feats, embs = [], [], []
    for f in range(26):
        xa, xb = (100, 300) if f < 10 else (200, 205) if f <= 12 else (300, 100)
        ea, eb = A, B
        ida, idb = 1, 2
        if f > 12 and swap_after:
            ida, idb = 2, 1
        overlap = 10 <= f <= 12
        rows.append(frame(f, [player(ida, 0, xa), player(idb, 1, xb)]))
        feats.append({'valid': True, 'items': [item(0, xa, overlap=overlap), item(1, xb, overlap=overlap)]})
        embs.append({'embeddings': [ea.tolist(), eb.tolist()]})
    return rows, feats, embs


class RelinkTests(unittest.TestCase):
    def setUp(self):
        game_config.activate(game_config.load(None))

    def ids_of_person_a(self, rows):
        return [next(p['id'] for p in r['players'] if p['detection_index'] == 0) for r in rows]

    def test_relink_undoes_swap_after_crossing(self):
        rows, feats, embs = crossing(swap_after=True)
        out, changes = relink(rows, feats, embs)
        self.assertEqual(set(self.ids_of_person_a(out)), {1})
        self.assertEqual(changes, 1)

    def test_relink_keeps_correct_tracks(self):
        rows, feats, embs = crossing(swap_after=False)
        out, changes = relink(rows, feats, embs)
        self.assertEqual(set(self.ids_of_person_a(out)), {1})
        self.assertEqual(changes, 0)

    def test_relink_needs_margin(self):
        rows, feats, embs = crossing(swap_after=True)
        same = np.ones(4) / 2
        for e in embs:
            e['embeddings'] = [same.tolist(), same.tolist()]
        out, changes = relink(rows, feats, embs, margin=.05)
        self.assertEqual(changes, 0)
        self.assertEqual(self.ids_of_person_a(out)[-1], 2)


if __name__ == '__main__':
    unittest.main()
