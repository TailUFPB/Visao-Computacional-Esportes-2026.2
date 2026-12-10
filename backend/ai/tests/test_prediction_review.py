import numpy as np
import pytest

from scripts.annotation_ui import AnnotatorUI, ClipTarget, GameIndex, Session, ViewState
from src.actions.shot_dataset import (
    LABEL_NO_SHOT,
    LABEL_REBOUND,
    LABEL_SHOT,
    LABEL_UNSURE,
    OUTCOME_MAKE,
    SHOT_TYPE_LAYUP,
    Clip,
    ShotEvent,
    match_events,
)
from src.actions.shot_dataset.defenders import SOURCE_DEFENDER, defender_clips
from src.actions.shot_dataset.diagnostics import (
    FP_DUPLICATE,
    FP_NEIGHBOR,
    FP_NO_SHOT,
    FP_REBOUND,
    classify_false_event,
    nearest_other_shot,
)
from src.actions.shot_dataset.review import (
    SOURCE_REVIEW,
    STATUS_HIT,
    STATUS_MISS,
    STATUS_UNLABELED,
    STATUS_UNSURE,
    CorrectionRefused,
    PredictionReview,
    apply_label,
    correction_target,
    restore,
    review_predictions,
    snapshot,
)
from tests import synthetic
from tests.synthetic import idle_sequence

TOL = 3


def _tracks():
    rng = np.random.default_rng(0)
    tracks = synthetic.make_game_tracks("G", [
        (1, 0, idle_sequence(200, cx=300, rng=rng)),
        (2, 0, idle_sequence(200, cx=900, rng=rng)),
    ])
    for i, kpts in enumerate(tracks.keypoints):   # box só dos keypoints usados (ver test_shooting_diagnostics)
        tracks.boxes[i] = synthetic.box_from_pose(kpts[kpts[:, 2] > 0])
    return tracks


def _clip(track_id: int, frame: int, label: str) -> Clip:
    return Clip("G", track_id, frame, frame - 30, frame + 30, "rule", label=label)


def test_match_events_lists_matched_pairs_and_ignored_events():
    shot = _clip(1, 50, LABEL_SHOT)
    unsure = _clip(2, 120, LABEL_UNSURE)
    hit, doubt = ShotEvent("G", 1, 51, 0.95), ShotEvent("G", 2, 121, 0.92)

    m = match_events([hit, doubt], [shot, unsure], tolerance_frames=TOL)

    assert m.matched == [(hit, shot)]
    assert m.ignored_events == [doubt]


def test_each_prediction_gets_its_status_and_reason():
    clips = [
        _clip(1, 50, LABEL_SHOT),
        _clip(2, 50, LABEL_NO_SHOT),
        _clip(1, 120, LABEL_REBOUND),
        _clip(2, 160, LABEL_UNSURE),
    ]
    events = [
        ShotEvent("G", 1, 50, 0.95),    # o arremesso
        ShotEvent("G", 1, 53, 0.91),    # repetido sobre o mesmo arremesso
        ShotEvent("G", 2, 51, 0.93),    # caiu num "não arremesso"
        ShotEvent("G", 1, 121, 0.92),   # caiu num rebote
        ShotEvent("G", 2, 160, 0.90),   # caiu num "incerto"
        ShotEvent("G", 2, 190, 0.94),   # ninguém anotou
    ]

    reviews = review_predictions(_tracks(), events, clips, TOL)
    got = {(r.event.track_id, r.event.frame_id): (r.status, r.reason, r.clip) for r in reviews}

    assert got[(1, 50)] == (STATUS_HIT, "", clips[0])
    assert got[(1, 53)][:2] == (STATUS_MISS, FP_DUPLICATE)
    assert got[(2, 51)] == (STATUS_MISS, FP_NO_SHOT, clips[1])
    assert got[(1, 121)] == (STATUS_MISS, FP_REBOUND, clips[2])
    assert got[(2, 160)] == (STATUS_UNSURE, "", clips[3])
    assert got[(2, 190)] == (STATUS_UNLABELED, "", None)
    assert [r.event.frame_id for r in reviews] == sorted(r.event.frame_id for r in reviews)


def test_render_with_banner_replaces_the_question():
    tracks = _tracks()
    clip = _clip(1, 50, LABEL_SHOT)
    frame_ids = list(range(clip.start_frame, clip.end_frame + 1))
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    target = ClipTarget(GameIndex(tracks), clip, frame_ids, frame.shape[:2])
    ui = AnnotatorUI(width=1280)

    def render(banner):
        state = ViewState(pos=0, total=1, clip=clip, index=0, playing=False, speed=1.0, marking="",
                          last="", session=Session(), banner=banner)
        return ui.render(frame, target, state)

    plain = render(None)
    with_banner = render(("ACERTOU", "tipo: bandeja", (80, 200, 120)))

    assert plain.shape == with_banner.shape
    assert not np.array_equal(plain[:ui.topbar], with_banner[:ui.topbar])


def test_correction_goes_to_the_clip_that_explains_the_prediction():
    no_shot = _clip(2, 50, LABEL_NO_SHOT)
    review = PredictionReview(ShotEvent("G", 2, 51, 0.93), STATUS_MISS, FP_NO_SHOT, no_shot)

    clip, created = correction_target(review, [no_shot], TOL, fps=30.0)

    assert clip is no_shot and not created


def test_unlabeled_prediction_reuses_a_nearby_pending_clip_or_creates_one():
    pending = _clip(2, 190, "")
    event = ShotEvent("G", 2, 191, 0.94)

    clip, created = correction_target(PredictionReview(event, STATUS_UNLABELED), [pending], TOL, fps=30.0)
    assert clip is pending and not created

    clip, created = correction_target(PredictionReview(event, STATUS_UNLABELED), [], TOL, fps=30.0)
    assert created
    assert (clip.track_id, clip.center_frame, clip.start_frame, clip.end_frame) == (2, 191, 161, 221)
    assert clip.source == SOURCE_REVIEW


def test_duplicate_prediction_cannot_be_corrected():
    shot = _clip(1, 50, LABEL_SHOT)
    review = PredictionReview(ShotEvent("G", 1, 53, 0.91), STATUS_MISS, FP_DUPLICATE, shot)

    with pytest.raises(CorrectionRefused):
        correction_target(review, [shot], TOL, fps=30.0)


def test_relabel_as_rebound_moves_center_and_clears_the_shot_fields():
    clip = _clip(1, 50, LABEL_SHOT)
    clip.shot_type, clip.outcome = SHOT_TYPE_LAYUP, OUTCOME_MAKE
    before = snapshot(clip)

    apply_label(clip, LABEL_REBOUND, "", moment_frame=60, annotator="carlos")

    assert (clip.label, clip.center_frame, clip.moment_marked) == (LABEL_REBOUND, 60, True)
    assert (clip.shot_type, clip.outcome, clip.annotator) == ("", "", "carlos")
    restore(clip, before)
    assert (clip.label, clip.center_frame, clip.shot_type) == (LABEL_SHOT, 50, SHOT_TYPE_LAYUP)


def test_shot_with_type_and_no_shot_keep_the_rules_of_the_annotator():
    clip = _clip(2, 50, LABEL_NO_SHOT)
    apply_label(clip, LABEL_SHOT, SHOT_TYPE_LAYUP, moment_frame=45, annotator="carlos")
    assert (clip.label, clip.shot_type, clip.center_frame) == (LABEL_SHOT, SHOT_TYPE_LAYUP, 45)

    apply_label(clip, LABEL_NO_SHOT, "", moment_frame=70, annotator="carlos")
    assert (clip.label, clip.shot_type, clip.center_frame, clip.moment_marked) == (LABEL_NO_SHOT, "", 45, False)


def test_moment_outside_the_clip_window_is_refused_without_changes():
    clip = _clip(1, 50, LABEL_NO_SHOT)          # janela 20..80
    before = snapshot(clip)

    with pytest.raises(CorrectionRefused):
        apply_label(clip, LABEL_SHOT, "", moment_frame=95, annotator="carlos")
    assert snapshot(clip) == before


def _tracks_with_defender():
    """Arremessador (1) com um defensor colado (3) e um jogador longe (2)."""
    rng = np.random.default_rng(1)
    tracks = synthetic.make_game_tracks("G", [
        (1, 0, idle_sequence(200, cx=300, rng=rng)),
        (2, 0, idle_sequence(200, cx=900, rng=rng)),
        (3, 0, idle_sequence(200, cx=360, rng=rng)),
    ])
    for i, kpts in enumerate(tracks.keypoints):
        tracks.boxes[i] = synthetic.box_from_pose(kpts[kpts[:, 2] > 0])
    return tracks


def test_prediction_on_the_defender_is_a_wrong_target():
    tracks = _tracks_with_defender()
    shot = _clip(1, 50, LABEL_SHOT)
    defender, far = ShotEvent("G", 3, 52, 0.95), ShotEvent("G", 2, 52, 0.95)

    assert nearest_other_shot(tracks, defender, [shot], TOL) is shot
    assert nearest_other_shot(tracks, far, [shot], TOL) is None
    assert classify_false_event(tracks, defender, [shot], TOL, confirmed=False).kind == FP_NEIGHBOR


def test_unlabeled_prediction_on_the_defender_counts_as_miss():
    tracks = _tracks_with_defender()
    shot = _clip(1, 50, LABEL_SHOT)
    events = [ShotEvent("G", 1, 50, 0.97), ShotEvent("G", 3, 52, 0.95), ShotEvent("G", 2, 52, 0.95)]

    got = {r.event.track_id: r for r in review_predictions(tracks, events, [shot], TOL)}

    assert got[1].status == STATUS_HIT
    assert (got[3].status, got[3].reason, got[3].other) == (STATUS_MISS, FP_NEIGHBOR, shot)
    assert "#1" in got[3].reason_text
    assert got[2].status == STATUS_UNLABELED


def _crowd():
    """Arremessador 1; colado 3; longe 2; 4 em cima do 1 (troca de ID / box duplicado)."""
    rng = np.random.default_rng(2)
    tracks = synthetic.make_game_tracks("G", [
        (1, 0, idle_sequence(200, cx=300, rng=rng)),
        (2, 0, idle_sequence(200, cx=900, rng=rng)),
        (3, 0, idle_sequence(200, cx=360, rng=rng)),
        (4, 0, idle_sequence(200, cx=302, rng=rng)),
    ])
    for i, kpts in enumerate(tracks.keypoints):
        tracks.boxes[i] = synthetic.box_from_pose(kpts[kpts[:, 2] > 0])
    return tracks


def test_defender_next_to_the_shooter_becomes_a_training_negative():
    shot = _clip(1, 50, LABEL_SHOT)

    made = defender_clips(_crowd(), [shot], window_size=30)

    assert [(c.track_id, c.label, c.source, c.start_frame, c.end_frame) for c in made] == \
        [(3, LABEL_NO_SHOT, SOURCE_DEFENDER, 35, 65)]


def test_defender_with_its_own_label_or_shot_is_left_alone():
    shot = _clip(1, 50, LABEL_SHOT)
    tracks = _crowd()

    def defenders_of_shot(clips):
        return [c.track_id for c in defender_clips(tracks, clips, window_size=30) if c.center_frame == 50]

    assert defenders_of_shot([shot]) == [3]
    assert defenders_of_shot([shot, _clip(3, 60, LABEL_UNSURE)]) == []   # o rótulo do vizinho manda
    assert defenders_of_shot([shot, _clip(3, 75, LABEL_SHOT)]) == []     # arremesso dele a < 1 s


def test_window_dataset_adds_defender_windows_only_when_asked(tmp_path):
    from src.actions.shot_dataset import ShotDatasetLayout
    from src.actions.shot_dataset.training import build_window_dataset

    layout = ShotDatasetLayout(tmp_path)
    layout.tracks_dir.mkdir(parents=True)
    _crowd().save(layout.tracks_path("G"))
    clips = [_clip(1, 100, LABEL_SHOT), _clip(2, 100, LABEL_NO_SHOT)]

    plain = build_window_dataset(layout, clips, ["G"], window_size=30)
    extra = build_window_dataset(layout, clips, ["G"], window_size=30, defender_negatives=True)

    assert plain.n_defender_clips == 0
    assert extra.n_defender_clips == 1 and extra.n_defender_windows > 0
    assert len(extra.y) == len(plain.y) + extra.n_defender_windows
    assert int(extra.y.sum()) == int(plain.y.sum())
