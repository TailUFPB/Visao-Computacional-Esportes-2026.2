"""Arremessos rotulados duas vezes: como os pares são achados, classificados e removidos."""

import numpy as np

from src.actions.shot_dataset import LABEL_NO_SHOT, LABEL_REBOUND, LABEL_SHOT, OUTCOME_MAKE, Clip, GameTracks
from src.actions.shot_dataset.duplicates import (
    KIND_EXACT,
    KIND_NEIGHBOR,
    KIND_OVERLAP,
    KIND_SAME_TRACK,
    dedupe_exact,
    find_duplicate_shots,
    remove_by_id,
    repeated_ids,
)

WINDOW = 60  # 2 s a 30 fps


def _tracks(boxes_by_track):
    """GameTracks com caixas fixas: {track_id: (primeiro, último, box)}."""
    rows = [(f, tid, box) for tid, (lo, hi, box) in boxes_by_track.items() for f in range(lo, hi + 1)]
    rows.sort(key=lambda r: (r[0], r[1]))
    n = len(rows)
    return GameTracks(
        game_id="G", video_path="G.mp4", fps=30.0, frame_size=(720, 1280),
        frame_ids=np.array([r[0] for r in rows], dtype=np.int32),
        track_ids=np.array([r[1] for r in rows], dtype=np.int32),
        boxes=np.array([r[2] for r in rows], dtype=np.float32),
        confidences=np.full(n, 0.9, dtype=np.float32),
        class_ids=np.zeros(n, dtype=np.int16),
        keypoints=np.full((n, 17, 3), np.nan, dtype=np.float32),
    )


def _shot(track_id, frame, **kw):
    return Clip(game_id="G", track_id=track_id, center_frame=frame, start_frame=frame - 30,
                end_frame=frame + 30, source=kw.pop("source", "rule"), label=LABEL_SHOT, **kw)


SHOOTER = (100, 100, 200, 300)
GHOST = (105, 100, 205, 300)        # quase a mesma caixa
DEFENDER = (230, 100, 330, 300)     # colado, sem sobrepor


def test_ghost_box_is_overlap_and_long_track_stays():
    tracks = _tracks({1: (0, 400, SHOOTER), 2: (198, 200, GHOST)})
    found = find_duplicate_shots([_shot(2, 199), _shot(1, 205)], tracks, WINDOW)
    assert len(found) == 1
    assert found[0].kind == KIND_OVERLAP
    assert found[0].keep.track_id == 1 and found[0].other.track_id == 2


def test_defender_is_neighbor():
    tracks = _tracks({1: (0, 400, SHOOTER), 3: (0, 400, DEFENDER)})
    found = find_duplicate_shots([_shot(1, 200), _shot(3, 204)], tracks, WINDOW)
    assert [d.kind for d in found] == [KIND_NEIGHBOR]
    assert found[0].iou < 0.5


def test_same_track_and_exact_row():
    tracks = _tracks({1: (0, 400, SHOOTER)})
    clips = [_shot(1, 200), _shot(1, 203), _shot(1, 200, source="eval-regra")]
    kinds = sorted(d.kind for d in find_duplicate_shots(clips, tracks, WINDOW))
    assert kinds == sorted([KIND_SAME_TRACK, KIND_EXACT])


def test_shots_further_apart_than_window_are_not_paired():
    tracks = _tracks({1: (0, 400, SHOOTER), 2: (0, 400, GHOST)})
    assert find_duplicate_shots([_shot(1, 100), _shot(2, 200)], tracks, WINDOW) == []


def test_marked_moment_and_outcome_win_over_track_length():
    tracks = _tracks({1: (0, 400, SHOOTER), 2: (190, 210, GHOST)})
    real = _shot(2, 200, outcome=OUTCOME_MAKE, moment_marked=True)
    found = find_duplicate_shots([_shot(1, 202), real], tracks, WINDOW)
    assert found[0].keep is real


def test_id_switch_without_overlap_in_time_is_overlap():
    tracks = _tracks({1: (0, 199, SHOOTER), 2: (200, 400, GHOST)})
    found = find_duplicate_shots([_shot(1, 195), _shot(2, 205)], tracks, WINDOW)
    assert found[0].kind == KIND_OVERLAP


def test_dedupe_exact_keeps_most_complete_copy():
    plain = _shot(1, 200)
    full = _shot(1, 200, outcome=OUTCOME_MAKE)
    other = _shot(2, 300)
    kept, removed = dedupe_exact([plain, other, full])
    assert kept == [other, full]
    assert removed == [plain]
    assert repeated_ids(kept) == set()


def test_remove_by_id_only_removes_requested():
    a, b = _shot(1, 200), Clip(game_id="G", track_id=2, center_frame=300, start_frame=270,
                               end_frame=330, source="rule", label=LABEL_NO_SHOT)
    kept, removed = remove_by_id([a, b], {a.clip_id})
    assert kept == [b] and removed == [a]


def test_same_player_far_apart_needs_review_unless_same_rim():
    tracks = _tracks({1: (0, 400, SHOOTER)})
    far = find_duplicate_shots([_shot(1, 200), _shot(1, 250)], tracks, WINDOW)
    assert far[0].kind == KIND_SAME_TRACK and not far[0].removable
    rim = find_duplicate_shots([_shot(1, 200, rim_frame=280), _shot(1, 250, rim_frame=284)], tracks, WINDOW)
    assert rim[0].removable


def test_neighbor_is_never_removable_and_clusters_do_not_chain():
    tracks = _tracks({1: (0, 400, SHOOTER), 3: (0, 400, DEFENDER), 4: (0, 400, DEFENDER)})
    found = find_duplicate_shots([_shot(1, 100), _shot(3, 150), _shot(4, 200)], tracks, WINDOW)
    assert len(found) == 1 and not found[0].removable


def test_reviewed_pairs_are_unordered_and_not_duplicated(tmp_path):
    from src.actions.shot_dataset.duplicates import add_reviewed, is_reviewed, load_reviewed

    path = tmp_path / "duplicates_reviewed.json"
    assert load_reviewed(path) == set()
    assert len(add_reviewed(path, [("G:1:200", "G:3:204")], "carlos")) == 1
    assert add_reviewed(path, [("G:3:204", "G:1:200")], "carlos") == []
    tracks = _tracks({1: (0, 400, SHOOTER), 3: (0, 400, DEFENDER)})
    found = find_duplicate_shots([_shot(1, 200), _shot(3, 204)], tracks, WINDOW)
    assert is_reviewed(found[0], load_reviewed(path))


def test_rebound_twins_are_compared_at_the_marked_moment():
    # dois jogadores lado a lado; no instante do segundo rebote o tracker põe a caixa 2 em cima do 1
    rows = {1: (0, 400, SHOOTER), 2: (0, 400, DEFENDER)}
    tracks = _tracks(rows)
    at_moment = tracks.frame_ids == 214
    tracks.boxes[at_moment & (tracks.track_ids == 2)] = np.array(GHOST, dtype=np.float32)
    sweep = Clip(game_id="G", track_id=1, center_frame=200, start_frame=170, end_frame=230,
                 source="manual", label=LABEL_REBOUND, moment_marked=True)
    mined = Clip(game_id="G", track_id=2, center_frame=214, start_frame=170, end_frame=290,
                 source="post_shot", label=LABEL_REBOUND, moment_marked=True)
    found = find_duplicate_shots([sweep, mined], tracks, WINDOW, LABEL_REBOUND)
    assert len(found) == 1 and found[0].kind == KIND_OVERLAP and found[0].removable
    assert found[0].keep is sweep          # a marcação da varredura fica


def test_rebounds_of_two_players_side_by_side_are_neighbors():
    tracks = _tracks({1: (0, 400, SHOOTER), 2: (0, 400, DEFENDER)})
    a = Clip(game_id="G", track_id=1, center_frame=200, start_frame=170, end_frame=230,
             source="manual", label=LABEL_REBOUND, moment_marked=True)
    b = Clip(game_id="G", track_id=2, center_frame=230, start_frame=200, end_frame=260,
             source="manual", label=LABEL_REBOUND, moment_marked=True)
    found = find_duplicate_shots([a, b], tracks, WINDOW, LABEL_REBOUND)
    assert found[0].kind == KIND_NEIGHBOR and not found[0].removable
    # arremessos não entram na busca de rebotes, e vice-versa
    assert find_duplicate_shots([a, b], tracks, WINDOW) == []
