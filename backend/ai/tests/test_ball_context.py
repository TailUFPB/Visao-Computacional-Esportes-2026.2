import numpy as np

from src.actions.ball_context import BALL_CHANNELS, ball_channels, ball_window_stats
from src.actions.shot_dataset.sequence_cache import slot_observations
from src.core.coco_skeleton import L_WRIST, R_WRIST
from src.detectors.players.classes import BALL, PLAYER, PLAYER_IN_POSSESSION


def _kpts(n):
    k = np.full((n, 17, 3), np.nan, np.float32)
    return k


def test_ball_channels_relative_to_player():
    # frame 0: jogador (box 100x200 em x 0..100, y 0..200) + bola no punho direito
    # frame 1: jogador em posse, sem bola; frame 2: duas bolas, vale a de maior confiança
    frame_ids = np.array([0, 0, 1, 2, 2, 2])
    boxes = np.array([[0, 0, 100, 200], [45, 15, 55, 25],
                      [0, 0, 100, 200],
                      [0, 0, 100, 200], [490, 490, 510, 510], [95, 95, 105, 105]], np.float32)
    conf = np.array([0.9, 0.8, 0.9, 0.9, 0.6, 0.7], np.float32)
    cls = np.array([PLAYER, BALL, PLAYER_IN_POSSESSION, PLAYER, BALL, BALL])
    kp = _kpts(6)
    kp[0, R_WRIST, :2] = (50, 20)
    kp[0, L_WRIST, :2] = (0, 200)

    out = ball_channels(frame_ids, boxes, conf, cls, kp)
    assert out.shape == (6, len(BALL_CHANNELS)) and np.isfinite(out).all()
    seen, dx, dy, wrist, in_box, poss = out[0]
    assert seen == 1 and in_box == 1 and poss == 0
    np.testing.assert_allclose([dx, dy, wrist], [0.0, (100 - 20) / 200, 0.0], atol=1e-6)
    assert out[2, 0] == 0 and out[2, 5] == 1                     # posse sem bola vista
    assert out[3, 0] == 1 and out[3, 4] == 1                     # bola de maior conf (perto)
    assert out[3, 3] == 4.0                                      # sem punho: distância máxima
    assert (out[[1, 4, 5], 0] == 0).all()                        # a própria bola não é jogador


def test_window_stats_and_slot_mapping():
    extra = np.zeros((2, 30, len(BALL_CHANNELS)), np.float32)
    extra[0, 25, :] = [1, 0.1, 0.5, 0.2, 1, 0]
    stats = ball_window_stats(extra)
    assert stats.shape == (2, 2 * len(BALL_CHANNELS) + 1)
    assert stats[0, -1] == np.float32(0.2) and stats[1, -1] == 4.0

    frame_ids = np.array([1, 0, 1, 0])
    evaluated = np.array([True, True, False, True])
    assert slot_observations(frame_ids, evaluated).tolist() == [1, 3, 0]
