import dataclasses

import numpy as np

from src.actions.shot_dataset import (
    LABEL_NO_SHOT,
    LABEL_REBOUND,
    LABEL_SHOT,
    Clip,
    ShotDatasetLayout,
    ShotEvent,
    load_clips,
    match_events,
    rebound_review_queue,
    save_clips,
)
from src.actions.shot_dataset.diagnostics import FP_NO_SHOT, FP_REBOUND, classify_false_event
from src.actions.shot_dataset.training import build_window_dataset

from tests.synthetic import idle_sequence, make_game_tracks
from tests.test_learned_shooting_classifier import WINDOW, _make_game


def clip(track_id: int, center: int, label: str, game_id: str = "G") -> Clip:
    return Clip(game_id, track_id, center, center - 30, center + 30, "rule", label=label)


# ----- Fila de revisão -----

def test_rebound_queue_window_after_other_players_shot():
    clips = [
        clip(1, 1000, LABEL_SHOT),
        clip(2, 1060, LABEL_NO_SHOT),            # 2 s depois, outro jogador: entra
        clip(1, 1060, LABEL_NO_SHOT),            # o próprio arremessador: fica de fora
        clip(3, 1010, LABEL_NO_SHOT),            # 0,3 s depois: cedo demais
        clip(3, 1200, LABEL_NO_SHOT),            # 6,7 s depois: tarde demais
        clip(4, 990, LABEL_NO_SHOT),             # antes do arremesso
        clip(5, 1060, LABEL_NO_SHOT, "H"),       # outro jogo
        clip(6, 1090, LABEL_REBOUND),            # já marcado como rebote: continua na fila (revisão)
    ]
    queue = rebound_review_queue(clips)
    assert [(c.track_id, c.center_frame) for c in queue] == [(2, 1060), (6, 1090)]


def test_rebound_queue_includes_model_false_positives():
    clips = [clip(1, 1000, LABEL_SHOT), clip(7, 5000, LABEL_NO_SHOT), clip(8, 5000, LABEL_SHOT)]
    queue = rebound_review_queue(clips, false_events=[("G", 7, 5010), ("G", 8, 5000), ("G", 9, 5000)])
    assert [c.track_id for c in queue] == [7]    # só negativos; sem clipe por perto não entra nada


def test_rebound_label_round_trips_csv(tmp_path):
    path = tmp_path / "clips.csv"
    save_clips(path, [clip(1, 100, LABEL_REBOUND)])
    assert load_clips(path)[0].label == LABEL_REBOUND


# ----- Rebote é negativo para o modelo de arremesso -----

def test_rebound_clips_are_negative_windows(tmp_path):
    layout = ShotDatasetLayout(tmp_path)
    tracks, clips = _make_game("G0", seed=0)
    tracks.save(layout.tracks_path("G0"))
    as_rebound = [dataclasses.replace(c, label=LABEL_REBOUND) if c.label == LABEL_NO_SHOT else c
                  for c in clips]

    original = build_window_dataset(layout, clips, ["G0"], window_size=WINDOW)
    relabeled = build_window_dataset(layout, as_rebound, ["G0"], window_size=WINDOW)
    np.testing.assert_array_equal(original.y, relabeled.y)
    np.testing.assert_array_equal(original.X, relabeled.X)


def test_event_on_rebound_clip_is_confirmed_false_positive():
    clips = [clip(1, 100, LABEL_SHOT), clip(2, 200, LABEL_REBOUND)]
    m = match_events([ShotEvent("G", 1, 101, 0.9), ShotEvent("G", 2, 201, 0.9)], clips, tolerance_frames=5)
    assert (m.tp, m.fp_confirmed, m.fp_unlabeled) == (1, 1, 0)


def test_false_event_kind_rebound():
    rng = np.random.default_rng(0)
    tracks = make_game_tracks("G", [
        (1, 0, idle_sequence(100, cx=300, rng=rng)),
        (2, 0, idle_sequence(100, cx=900, rng=rng)),
    ])
    clips = [clip(2, 50, LABEL_REBOUND), clip(1, 80, LABEL_NO_SHOT)]
    kind = lambda e: classify_false_event(tracks, e, clips, 3, confirmed=True).kind
    assert kind(ShotEvent("G", 2, 51, 0.9)) == FP_REBOUND
    assert kind(ShotEvent("G", 1, 80, 0.9)) == FP_NO_SHOT
