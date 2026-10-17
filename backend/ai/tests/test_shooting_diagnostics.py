import numpy as np

from src.actions import LearnedShootingClassifier, ShootingStateManager
from src.actions.shot_dataset import LABEL_SHOT, Clip, ShotEvent, detect_events, replay_game
from src.actions.shot_dataset.diagnostics import (
    FN_FIRED_OUTSIDE,
    FN_LOW_SCORE,
    FN_SHORT_TRACK,
    FN_SMALL_PLAYER,
    FN_TRACK_ABSENT,
    FN_WRIST_GATE,
    FP_DUPLICATE,
    FP_ID_SWITCH,
    FP_NO_SHOT,
    FP_UNLABELED,
    classify_false_event,
    diagnose_missed_shot,
    summarize,
)

from tests import synthetic
from tests.synthetic import contest_sequence, idle_sequence, shot_sequence

WINDOW = 30
TOL = 3
RELEASE_OFFSET = 22   # frame do release dentro de shot_sequence


class ConstantModel:
    """Modelo falso: mesma probabilidade para qualquer janela."""
    def __init__(self, p: float):
        self.p = p

    def predict_proba(self, X):
        return np.tile([1.0 - self.p, self.p], (len(X), 1))


def make_game_tracks(*args, **kw):
    """Como o synthetic, mas com o box só dos keypoints preenchidos.

    Os keypoints não usados ficam em (0, 0) e esticariam todos os boxes até
    a origem, fazendo jogadores distantes se sobreporem.
    """
    tracks = synthetic.make_game_tracks(*args, **kw)
    for i, kpts in enumerate(tracks.keypoints):
        tracks.boxes[i] = synthetic.box_from_pose(kpts[kpts[:, 2] > 0])
    return tracks


def _replay(tracks, p: float, **kw):
    classifier = LearnedShootingClassifier(ConstantModel(p), min_window_frames=WINDOW)
    return replay_game(tracks, ShootingStateManager(classifier, window_size=WINDOW), **kw)


def _shot(track_id: int, frame: int) -> Clip:
    return Clip("G", track_id, frame, frame - 30, frame + 30, "rule", label=LABEL_SHOT)


def _diagnose(tracks, replay, clip, events=(), enter=0.9, **kw):
    return diagnose_missed_shot(tracks, replay, clip, events, WINDOW, enter, TOL, **kw)


def test_fn_causes_before_the_model():
    rng = np.random.default_rng(0)
    tracks = make_game_tracks("G", [
        (1, 0, shot_sequence(cx=300)),                       # track nasce no arremesso
        (2, 0, idle_sequence(100, cx=600, rng=rng)),
    ])
    replay = _replay(tracks, 0.5)

    assert _diagnose(tracks, replay, _shot(99, 50)).cause == FN_TRACK_ABSENT
    assert _diagnose(tracks, replay, _shot(1, RELEASE_OFFSET)).cause == FN_SHORT_TRACK

    tiny = _replay(tracks, 0.5, min_crop_height_px=10_000)
    missed = _diagnose(tracks, tiny, _shot(2, 50), min_crop_height_px=10_000)
    assert missed.cause == FN_SMALL_PLAYER
    assert missed.small_frac == 1.0


def test_fn_causes_from_the_model():
    rng = np.random.default_rng(0)
    tracks = make_game_tracks("G", [
        (1, 0, idle_sequence(60, cx=300, rng=rng)),          # braço sempre baixo
        (2, 0, contest_sequence(60, cx=600)),                # braço sempre alto
    ])

    gated = _replay(tracks, 0.5)
    assert _diagnose(tracks, gated, _shot(1, 50)).cause == FN_WRIST_GATE
    low = _diagnose(tracks, gated, _shot(2, 50))
    assert low.cause == FN_LOW_SCORE
    assert low.max_score == 0.5

    # Score alto o tempo todo: liga quando a janela enche e não desliga mais
    high = _replay(tracks, 0.95)
    assert _diagnose(tracks, high, _shot(2, 50)).cause == FN_FIRED_OUTSIDE


def test_id_switch_is_flagged_on_both_sides():
    """O jogador rotulado (track 1) vira o track 2 no meio do lance, no mesmo lugar."""
    rng = np.random.default_rng(0)
    tracks = make_game_tracks("G", [
        (1, 0, idle_sequence(60, cx=300, rng=rng)),
        (2, 60, idle_sequence(60, cx=300, rng=rng)),
    ])
    replay = _replay(tracks, 0.5)
    clip = _shot(1, 60)
    twin = ShotEvent("G", 2, 61, 0.9)

    missed = _diagnose(tracks, replay, clip, events=[twin])
    assert missed.other_track_fired

    fp = classify_false_event(tracks, twin, [clip], TOL, confirmed=False)
    assert fp.kind == FP_ID_SWITCH
    assert fp.detector_class == "player"


def test_false_event_kinds():
    rng = np.random.default_rng(0)
    tracks = make_game_tracks("G", [
        (1, 0, idle_sequence(100, cx=300, rng=rng)),
        (2, 0, idle_sequence(100, cx=900, rng=rng)),
    ])
    clips = [_shot(1, 50)]
    kind = lambda e, confirmed: classify_false_event(tracks, e, clips, TOL, confirmed).kind

    assert kind(ShotEvent("G", 1, 52, 0.9), True) == FP_DUPLICATE
    assert kind(ShotEvent("G", 2, 50, 0.9), True) == FP_NO_SHOT      # longe do arremessador
    assert kind(ShotEvent("G", 2, 90, 0.9), False) == FP_UNLABELED


def test_summarize_counts():
    tracks = make_game_tracks("G", [(1, 0, shot_sequence(cx=300))])
    replay = _replay(tracks, 0.5)
    events = detect_events(tracks, replay, 0.9, 0.5)
    missed = [_diagnose(tracks, replay, _shot(1, RELEASE_OFFSET), events),
              _diagnose(tracks, replay, _shot(9, RELEASE_OFFSET), events)]
    report = summarize(missed, [])
    assert report["fn_by_cause"] == {FN_SHORT_TRACK: 1, FN_TRACK_ABSENT: 1}
    assert report["fp_by_kind"] == {}
