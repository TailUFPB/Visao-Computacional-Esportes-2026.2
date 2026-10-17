import numpy as np

from src.core.frame_data import FrameData
from src.detectors.players.classes import PLAYER, REFEREE
from src.teams.team_assignment_step import TeamAssignmentStep
from src.teams.team_vote_manager import TeamVoteManager


def test_without_decay_an_old_majority_keeps_winning():
    manager = TeamVoteManager()
    for _ in range(10):
        manager.register_vote_and_get_winner(1, 0, 1.0)
    assert [manager.register_vote_and_get_winner(1, 1, 1.0) for _ in range(5)][-1] == 0


def test_with_decay_recent_votes_overturn_an_old_majority():
    manager = TeamVoteManager(decay=0.5)
    for _ in range(10):
        manager.register_vote_and_get_winner(1, 0, 1.0)
    assert [manager.register_vote_and_get_winner(1, 1, 1.0) for _ in range(5)][-1] == 1


def test_decay_of_one_track_does_not_touch_the_others():
    manager = TeamVoteManager(decay=0.5)
    manager.register_vote_and_get_winner(1, 0, 1.0)
    for _ in range(5):
        manager.register_vote_and_get_winner(2, 1, 1.0)
    assert manager.get_last_known_team(1) == 0
    assert manager.get_team_vote_share(1) == 1.0


class FakeSegmenter:
    def get_segments(self, image):
        return []

    def _scale_box(self, box):
        return box

    def find_best_mask(self, box, segments):
        return None

    def crop_masked_image(self, image, box, mask):
        return box  # o "recorte" é a própria caixa, para o classificador falso decidir por ela


class TeamByTallBox:
    """Classificador falso: caixa com topo em y=0 é time 0; as outras, time 1."""

    def predict_with_confidence(self, crops):
        return [0 if crop[1] == 0 else 1 for crop in crops], [1.0] * len(crops)


def det(x1, y1, x2, y2, track_id, class_id=PLAYER):
    return [float(x1), float(y1), float(x2), float(y2), 0.9, float(class_id), float(track_id)]


def run(step, detections):
    data = FrameData(frame_id=0, image=np.zeros((100, 100, 3), np.uint8))
    data.detections = detections
    return step.process(data).team_ids


def make_step(max_overlap):
    manager = TeamVoteManager()
    step = TeamAssignmentStep(TeamByTallBox(), FakeSegmenter(), manager, player_class_ids=[PLAYER],
                              max_vote_overlap=max_overlap)
    return step, manager


def test_overlapped_player_keeps_its_team_and_does_not_vote():
    step, manager = make_step(max_overlap=0.3)
    run(step, [det(0, 0, 10, 20, track_id=1)])  # sozinho: vota time 0
    # agora coberto pela metade por um árbitro e com a aparência do time 1
    teams = run(step, [det(0, 5, 10, 20, track_id=1), det(5, 5, 20, 20, track_id=2, class_id=REFEREE)])
    assert teams[0] == 0
    assert manager.get_team_vote_share(1) == 1.0


def test_overlapped_player_without_history_still_gets_the_current_prediction():
    step, _ = make_step(max_overlap=0.3)
    teams = run(step, [det(0, 5, 10, 20, track_id=1), det(5, 5, 20, 20, track_id=2)])
    assert teams == [1, 1]


def test_overlap_rule_is_off_by_default():
    step, manager = make_step(max_overlap=None)
    run(step, [det(0, 0, 10, 20, track_id=1)])
    run(step, [det(0, 5, 10, 20, track_id=1), det(5, 5, 20, 20, track_id=2, class_id=REFEREE)])
    assert manager.get_team_vote_share(1) == 0.5


class NoTeamForShortBox(TeamByTallBox):
    """Caixa com topo em y=0 é time 0; as outras ficam sem time (-1), como o 3º grupo de cor."""

    def predict_with_confidence(self, crops):
        return [0 if crop[1] == 0 else -1 for crop in crops], [1.0] * len(crops)


def run_data(step, detections):
    data = FrameData(frame_id=0, image=np.zeros((100, 100, 3), np.uint8))
    data.detections = detections
    return step.process(data)


def test_player_without_team_becomes_referee_when_the_option_is_on():
    step = TeamAssignmentStep(NoTeamForShortBox(), FakeSegmenter(), TeamVoteManager(), player_class_ids=[PLAYER],
                              no_team_is_referee=True)
    data = run_data(step, [det(0, 0, 10, 20, track_id=1), det(50, 5, 60, 20, track_id=2)])
    assert [int(d[5]) for d in data.detections] == [PLAYER, REFEREE]
    assert data.team_ids == [0, -1]


def test_player_without_team_stays_a_player_by_default():
    step = TeamAssignmentStep(NoTeamForShortBox(), FakeSegmenter(), TeamVoteManager(), player_class_ids=[PLAYER])
    data = run_data(step, [det(50, 5, 60, 20, track_id=2)])
    assert [int(d[5]) for d in data.detections] == [PLAYER]


class NoCropSegmenter(FakeSegmenter):
    def crop_masked_image(self, image, box, mask):
        return None


def test_player_whose_crop_failed_is_not_turned_into_a_referee():
    step = TeamAssignmentStep(NoTeamForShortBox(), NoCropSegmenter(), TeamVoteManager(), player_class_ids=[PLAYER],
                              no_team_is_referee=True)
    data = run_data(step, [det(50, 5, 60, 20, track_id=2)])
    assert [int(d[5]) for d in data.detections] == [PLAYER]
