import numpy as np

from src.core.frame_data import FrameData
from src.detectors.players.classes import BALL, PLAYER, REFEREE
from src.teams.roster_limit_step import RosterLimitStep
from src.teams.team_vote_manager import TeamVoteManager


def det(x, conf, class_id=PLAYER, track_id=0):
    return [float(x), 0.0, float(x + 10), 30.0, conf, float(class_id), float(track_id)]


def frame(detections, team_ids):
    data = FrameData(frame_id=0, image=np.zeros((4, 4, 3), np.uint8))
    data.detections = detections
    data.team_ids = team_ids
    data.poses = [f"pose{i}" for i in range(len(detections))]
    data.segmentation_masks = [None] * len(detections)
    return data


def votes(shares):
    """shares: track_id -> fração dos votos no time 0."""
    manager = TeamVoteManager()
    for track_id, share in shares.items():
        manager.register_vote_and_get_winner(track_id, 0, share)
        manager.register_vote_and_get_winner(track_id, 1, 1.0 - share)
    return manager


def track_ids(data):
    return [int(d[6]) for d in data.detections]


def test_fourth_player_moves_to_the_other_team_when_it_has_room():
    # 4 x 2: o de voto mais fraco é, provavelmente, um adversário classificado errado
    data = frame([det(20 * i, 0.9, track_id=i) for i in range(1, 7)], [0, 0, 0, 0, 1, 1])
    step = RosterLimitStep(votes({1: 0.9, 2: 0.55, 3: 0.8, 4: 0.7, 5: 0.1, 6: 0.1}))

    step.process(data)

    assert track_ids(data) == [1, 2, 3, 4, 5, 6]  # ninguém é removido
    assert data.team_ids == [0, 1, 0, 0, 1, 1]


def test_fourth_player_is_removed_when_the_other_team_is_full():
    data = frame([det(20 * i, 0.9, track_id=i) for i in range(1, 8)], [0, 0, 0, 0, 1, 1, 1])
    step = RosterLimitStep(votes({1: 0.9, 2: 0.55, 3: 0.8, 4: 0.7, 5: 0.1, 6: 0.1, 7: 0.1}))

    step.process(data)

    assert track_ids(data) == [1, 3, 4, 5, 6, 7]
    assert data.team_ids == [0, 0, 0, 1, 1, 1]
    assert data.poses == ["pose0", "pose2", "pose3", "pose4", "pose5", "pose6"]  # listas paralelas alinhadas


def test_three_per_team_and_two_referees_are_untouched():
    detections = [det(20 * i, 0.9, track_id=i) for i in range(6)] + [det(200, 0.8, REFEREE, 6), det(220, 0.7, REFEREE, 7)]
    data = frame(detections, [0, 0, 0, 1, 1, 1, -1, -1])

    RosterLimitStep(votes({i: 0.9 if i < 3 else 0.1 for i in range(6)})).process(data)

    assert len(data.detections) == 8


def test_people_without_team_count_as_referees_and_only_two_most_confident_stay():
    # Um árbitro reconhecido + dois "jogadores" que ficaram sem time (ex.: árbitros de verde)
    data = frame([det(0, 0.6, REFEREE, 1), det(20, 0.9, PLAYER, 2), det(40, 0.8, PLAYER, 3)], [-1, -1, -1])

    RosterLimitStep(TeamVoteManager()).process(data)

    assert track_ids(data) == [2, 3]


def test_duplicate_boxes_on_the_same_person_keep_the_most_confident():
    data = frame([det(0, 0.7, PLAYER, 1), det(0.5, 0.9, REFEREE, 2), det(50, 0.9, PLAYER, 3)], [0, -1, 0])

    RosterLimitStep(TeamVoteManager()).process(data)

    assert track_ids(data) == [2, 3]


def test_duplicate_labelled_referee_wins_over_a_more_confident_player_label():
    data = frame([det(0, 0.9, PLAYER, 1), det(0.5, 0.6, REFEREE, 2)], [0, -1])

    RosterLimitStep(TeamVoteManager()).process(data)

    assert track_ids(data) == [2]


def test_ball_and_other_classes_are_never_removed():
    data = frame([det(0, 0.3, BALL, 1), det(0, 0.9, PLAYER, 2)], [-1, 0])

    RosterLimitStep(TeamVoteManager()).process(data)

    assert track_ids(data) == [1, 2]
