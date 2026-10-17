import numpy as np
import pytest

from src.actions import RuleBasedShootingClassifier, ShootingStateManager
from src.actions.shot_dataset import GameTracks, detect_events, replay_game

from tests.synthetic import idle_sequence, make_game_tracks, shot_sequence


@pytest.fixture
def double_fire_game() -> GameTracks:
    """Track 1 arremessa duas vezes em sequência: dois eventos sem refratário."""
    rng = np.random.default_rng(2)
    poses = (idle_sequence(40, rng=rng) + shot_sequence() + idle_sequence(25, rng=rng)
             + shot_sequence() + idle_sequence(40, rng=rng))
    return make_game_tracks("G", [(1, 0, poses)])


def _rising_edges(game: GameTracks, replay) -> set:
    idxs = np.flatnonzero(replay.evaluated & (game.track_ids == 1))
    idxs = idxs[np.argsort(game.frame_ids[idxs])]
    edges, prev = set(), False
    for i in idxs:
        if replay.flags[i] and not prev:
            edges.add(int(game.frame_ids[i]))
        prev = bool(replay.flags[i])
    return edges


@pytest.mark.parametrize("refractory", [0, 200])
def test_refractory_matches_between_manager_and_detect_events(double_fire_game, refractory):
    enter, exit_ = 0.5, 0.3
    manager = ShootingStateManager(RuleBasedShootingClassifier(), enter_score=enter, exit_score=exit_,
                                   refractory_frames=refractory)
    replay = replay_game(double_fire_game, manager)

    expected = _rising_edges(double_fire_game, replay)
    events = detect_events(double_fire_game, replay, enter, exit_, refractory_frames=refractory)
    assert {e.frame_id for e in events} == expected
    if refractory:
        assert len(expected) == 1
    else:
        assert len(expected) >= 2
