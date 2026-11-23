import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from shooting_experiments import EXPERIMENTS, NEW_GAMES, V3_GAMES, VAL_GAMES, games_for  # noqa: E402


def test_v3_experiment_does_not_need_new_games():
    games = games_for([EXPERIMENTS["base_v3games"]])
    assert games == V3_GAMES + VAL_GAMES
    assert not set(NEW_GAMES) & set(games)


def test_games_are_not_repeated_across_experiments():
    games = games_for([EXPERIMENTS["base"], EXPERIMENTS["base_v3games"]])
    assert len(games) == len(set(games))
    assert set(NEW_GAMES) <= set(games)
