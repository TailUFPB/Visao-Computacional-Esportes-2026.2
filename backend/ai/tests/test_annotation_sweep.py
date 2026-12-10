"""Varredura do jogo inteiro: como cada lance marcado entra (ou corrige) clips.csv."""

import pytest

from src.actions.shot_dataset import (
    LABEL_NO_SHOT,
    LABEL_PENDING,
    LABEL_REBOUND,
    LABEL_SHOT,
    OUTCOME_MISS,
    SHOT_TYPE_DUNK,
    SHOT_TYPE_LAYUP,
    SOURCE_MANUAL,
    Clip,
    load_clips,
    save_clips,
    update_clips,
)
from src.actions.shot_dataset.sweep import (
    STATUS_CORRECTED,
    STATUS_CREATED,
    STATUS_LABELED,
    STATUS_UPDATED,
    SweepProgress,
    apply_sweep_mark,
    load_sweeps,
    remove_clip,
    save_sweep,
    undo_sweep_mark,
)

FPS = 30.0


def candidate(track_id: int, center: int, label: str = LABEL_PENDING) -> Clip:
    return Clip("G", track_id, center, center - 30, center + 30, "rule", label=label)


def test_shot_without_candidate_creates_manual_clip_centered_on_release():
    clips = [candidate(1, 100)]
    mark = apply_sweep_mark(clips, "G", 2, 500, LABEL_SHOT, SHOT_TYPE_LAYUP, "ana", FPS)
    assert mark.status == STATUS_CREATED and mark.before is None
    new = clips[-1]
    assert (new.track_id, new.center_frame, new.start_frame, new.end_frame) == (2, 500, 470, 530)
    assert new.source == SOURCE_MANUAL and new.label == LABEL_SHOT and new.shot_type == SHOT_TYPE_LAYUP
    assert new.moment_marked and new.annotator == "ana"


def test_pending_candidate_covering_the_frame_is_labeled_not_duplicated():
    clips = [candidate(1, 100)]
    mark = apply_sweep_mark(clips, "G", 1, 112, LABEL_SHOT, SHOT_TYPE_DUNK, "ana", FPS)
    assert mark.status == STATUS_LABELED and len(clips) == 1
    assert clips[0].center_frame == 112 and clips[0].shot_type == SHOT_TYPE_DUNK and clips[0].moment_marked


def test_other_player_or_frame_outside_window_does_not_match():
    clips = [candidate(1, 100)]
    apply_sweep_mark(clips, "G", 2, 100, LABEL_SHOT, "", "ana", FPS)    # outro jogador
    apply_sweep_mark(clips, "G", 1, 200, LABEL_SHOT, "", "ana", FPS)    # fora da janela 70–130
    assert len(clips) == 3 and clips[0].label == LABEL_PENDING


def test_no_shot_candidate_is_corrected_to_shot():
    clips = [candidate(1, 100, LABEL_NO_SHOT)]
    mark = apply_sweep_mark(clips, "G", 1, 100, LABEL_SHOT, "", "ana", FPS)
    assert mark.status == STATUS_CORRECTED and mark.previous_label == LABEL_NO_SHOT
    assert clips[0].label == LABEL_SHOT


def test_shot_relabeled_as_rebound_drops_outcome_and_type():
    shot = candidate(1, 100, LABEL_SHOT)
    shot.outcome, shot.rim_frame, shot.shot_type = OUTCOME_MISS, 140, SHOT_TYPE_LAYUP
    clips = [shot]
    apply_sweep_mark(clips, "G", 1, 105, LABEL_REBOUND, "", "ana", FPS)
    assert shot.label == LABEL_REBOUND and shot.outcome == "" and shot.shot_type == "" and shot.rim_frame == -1


def test_same_label_keeps_outcome_and_only_fills_type():
    shot = candidate(1, 100, LABEL_SHOT)
    shot.outcome = OUTCOME_MISS
    clips = [shot]
    mark = apply_sweep_mark(clips, "G", 1, 102, LABEL_SHOT, SHOT_TYPE_LAYUP, "ana", FPS)
    assert mark.status == STATUS_UPDATED
    assert shot.outcome == OUTCOME_MISS and shot.shot_type == SHOT_TYPE_LAYUP and shot.center_frame == 102


def test_type_without_key_keeps_existing_type():
    shot = candidate(1, 100, LABEL_SHOT)
    shot.shot_type = SHOT_TYPE_DUNK
    apply_sweep_mark([shot], "G", 1, 100, LABEL_SHOT, "", "ana", FPS)
    assert shot.shot_type == SHOT_TYPE_DUNK


def test_only_moment_labels_are_accepted():
    with pytest.raises(ValueError):
        apply_sweep_mark([], "G", 1, 100, LABEL_NO_SHOT, "", "ana", FPS)


def test_undo_restores_corrected_clip_and_removes_created_one(tmp_path):
    path = tmp_path / "clips.csv"
    clips = [candidate(1, 100, LABEL_NO_SHOT)]
    save_clips(path, clips)

    corrected = apply_sweep_mark(clips, "G", 1, 110, LABEL_SHOT, SHOT_TYPE_LAYUP, "ana", FPS)
    created = apply_sweep_mark(clips, "G", 2, 400, LABEL_REBOUND, "", "ana", FPS)
    update_clips(path, [corrected.clip, created.clip])
    assert len(load_clips(path)) == 2

    undo_sweep_mark(clips, created)
    remove_clip(path, created.clip)
    undo_sweep_mark(clips, corrected)
    update_clips(path, [corrected.clip])

    on_disk = load_clips(path)
    assert len(clips) == 1 and len(on_disk) == 1
    restored = on_disk[0]
    assert (restored.label, restored.center_frame, restored.shot_type, restored.moment_marked) == \
           (LABEL_NO_SHOT, 100, "", False)


def test_sweep_progress_round_trips_per_game(tmp_path):
    path = tmp_path / "sweeps.json"
    assert load_sweeps(path) == {}
    save_sweep(path, "A", SweepProgress(last_frame=120, annotator="ana"))
    save_sweep(path, "B", SweepProgress(last_frame=9000, finished=True))
    save_sweep(path, "A", SweepProgress(last_frame=300, annotator="ana"))
    sweeps = load_sweeps(path)
    assert sweeps["A"].last_frame == 300 and not sweeps["A"].finished
    assert sweeps["B"].finished
