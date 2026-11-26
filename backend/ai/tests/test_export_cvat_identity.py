import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from export_cvat_identity_preannotations import build_tracks  # noqa: E402
from src.detectors.players.classes import BALL, PLAYER, REFEREE  # noqa: E402


def record(*dets_and_teams):
    return {"detections": [d for d, _ in dets_and_teams], "team_ids": [t for _, t in dets_and_teams]}


def det(x, track_id, class_id=PLAYER):
    return [x, 0, x + 10, 20, 0.9, class_id, track_id]


def test_people_in_the_first_frame_are_numbered_left_to_right_and_later_tracks_are_pending():
    records = [
        record((det(300, 5), 0), (det(100, 6), 0), (det(200, 7, REFEREE), -1)),
        record((det(300, 5), 0), (det(100, 6), 0), (det(200, 7, REFEREE), -1), (det(400, 8), 1)),
    ]
    labels = {t["boxes"][0][1][0]: t["label"] for t in build_tracks(records)}
    assert labels == {100: "claro_1", 300: "claro_2", 200: "arbitro_1", 400: "revisar_escuro"}


def test_track_is_hidden_where_it_disappears_and_shown_again_when_it_returns():
    records = [record((det(100, 5), 0)), record(), record((det(120, 5), 0)), record()]
    (track,) = build_tracks(records)
    assert [(frame, outside) for frame, _, outside in track["boxes"]] == [(0, False), (1, True), (2, False), (3, True)]


def test_track_reaching_the_last_frame_is_not_closed_past_the_end():
    records = [record((det(100, 5), 0)), record((det(100, 5), 0))]
    (track,) = build_tracks(records)
    assert [(frame, outside) for frame, _, outside in track["boxes"]] == [(0, False), (1, False)]


def test_ball_is_left_out_and_detection_without_id_becomes_its_own_track():
    records = [record((det(100, 3, BALL), -1), (det(200, -1), 1), (det(300, -1), 1))]
    tracks = build_tracks(records)
    assert sorted(t["label"] for t in tracks) == ["escuro_1", "escuro_2"]


def test_duplicate_box_of_the_same_person_is_dropped_keeping_the_longer_track():
    records = [record((det(100, 5), 0)), record((det(100, 5), 0), (det(101, -1), 0)), record((det(100, 5), 0))]
    (track,) = build_tracks(records)
    assert track["label"] == "claro_1"
    assert [frame for frame, _, _ in track["boxes"]] == [0, 1, 2]


def test_new_track_inherits_the_person_that_vanished_at_the_same_place():
    records = [record((det(100, 5), 0)), record(), record((det(102, 9), 0))]
    assert [t["label"] for t in build_tracks(records)] == ["claro_1", "claro_1"]


def test_new_track_stays_pending_when_far_away_or_from_the_other_team():
    far = [record((det(100, 5), 0)), record(), record((det(300, 9), 0))]
    other_team = [record((det(100, 5), 0)), record(), record((det(102, 9), 1))]
    assert [t["label"] for t in build_tracks(far)] == ["claro_1", "revisar_claro"]
    assert [t["label"] for t in build_tracks(other_team)] == ["claro_1", "revisar_escuro"]


def test_new_track_stays_pending_when_two_people_could_be_its_owner():
    records = [record((det(100, 5), 0), (det(104, 6), 0)), record(), record((det(102, 9), 0))]
    assert [t["label"] for t in build_tracks(records)][-1] == "revisar_claro"


def test_new_track_does_not_inherit_a_person_who_is_still_visible():
    records = [record((det(100, 5), 0)), record((det(100, 5), 0), (det(104, 9), 0))]
    assert [t["label"] for t in build_tracks(records)] == ["claro_1", "revisar_claro"]
