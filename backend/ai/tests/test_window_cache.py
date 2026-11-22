"""Cache de janelas: pontuar sem replay dá exatamente o score do replay de produção."""

import numpy as np
import pytest

from src.actions import RuleBasedShootingClassifier, ShootingStateManager
from src.actions.learned_shooting_classifier import LearnedShootingClassifier
from src.actions.shot_dataset import GameTracks, ShotDatasetLayout, ShotEvent, replay_game
from src.actions.shot_dataset.rebound import (
    ReboundClassifier,
    ReboundContext,
    ReboundHeuristicClassifier,
    rebound_manager,
)
from src.actions.shot_dataset.window_cache import (
    build_game_windows,
    load_or_build_game_windows,
    load_or_score_rule,
    prebuild_game_windows,
    score_rebounds,
    score_rule,
    score_shots,
    window_cache_path,
)
from src.detectors.players.classes import PLAYER_IN_POSSESSION

from tests.synthetic import contest_sequence, idle_sequence, make_game_tracks, shot_sequence

WINDOW = 24


class FakeModel:
    """Score determinístico das features (o mesmo em lote ou linha a linha)."""

    def predict_proba(self, X):
        z = np.nan_to_num(np.asarray(X, dtype=np.float64)).sum(axis=1) / 500.0
        p = 1.0 / (1.0 + np.exp(-np.sin(z) * 4.0))
        return np.column_stack([1.0 - p, p])


@pytest.fixture
def game() -> GameTracks:
    """Arremesso, contestação, um track que some e volta (janela zerada) e um com a bola."""
    rng = np.random.default_rng(1)
    tracks = make_game_tracks("G1", [
        (1, 0, idle_sequence(60, cx=300, rng=rng) + shot_sequence(cx=300) + idle_sequence(60, cx=300, rng=rng)),
        (2, 0, idle_sequence(40, cx=600, rng=rng) + contest_sequence(60, cx=600) + idle_sequence(50, cx=600, rng=rng)),
        (3, 0, idle_sequence(30, cx=900, rng=rng)),
        (3, 120, shot_sequence(cx=900)),
    ], prior_frames=[(1, f) for f in range(78, 84)])
    tracks.class_ids[(tracks.track_ids == 2) & (tracks.frame_ids >= 100)] = PLAYER_IN_POSSESSION
    return tracks


def _same(fast, replay):
    assert np.array_equal(fast.evaluated, replay.evaluated)
    assert np.array_equal(fast.scores[replay.evaluated], replay.scores[replay.evaluated])


def test_shot_scores_match_replay(game):
    model = FakeModel()
    replay = replay_game(game, ShootingStateManager(LearnedShootingClassifier(model, min_window_frames=WINDOW),
                                                    window_size=WINDOW))
    windows = build_game_windows(game, WINDOW)
    _same(score_shots(windows, model), replay)
    assert (replay.scores > 0).any()


def test_rule_scores_match_replay(game):
    replay = replay_game(game, ShootingStateManager(RuleBasedShootingClassifier(), window_size=WINDOW))
    _same(score_rule(build_game_windows(game, WINDOW)), replay)


def test_rebound_scores_match_replay(game):
    ctx = ReboundContext(game, [ShotEvent("G1", 1, 82, 0.9)], None, window_size=WINDOW)
    windows = build_game_windows(game, WINDOW)
    model = FakeModel()
    replay = replay_game(game, rebound_manager(ReboundClassifier(model, ctx, WINDOW), WINDOW))
    _same(score_rebounds(windows, ReboundClassifier(model, ctx, WINDOW)), replay)

    heuristic = ReboundHeuristicClassifier(ctx, WINDOW, game.fps)
    base = replay_game(game, rebound_manager(heuristic, WINDOW))
    _same(score_rebounds(windows, heuristic), base)
    assert (base.scores > 0).any()


def test_small_players_have_no_calls(game):
    windows = build_game_windows(game, WINDOW, min_crop_height_px=10_000)
    assert len(windows) == 0 and not windows.evaluated.any()
    assert not score_shots(windows, FakeModel()).scores.any()


def test_window_restarts_when_track_returns(game):
    windows = build_game_windows(game, WINDOW)
    back = np.flatnonzero((windows.track == 3) & (windows.frame == 120))[0]
    assert windows.window_length[back] == 1
    assert windows.window_length.max() == WINDOW


def test_cache_round_trip_and_invalidation(game, tmp_path):
    layout = ShotDatasetLayout(tmp_path)
    game.save(layout.tracks_path("G1"))
    built = load_or_build_game_windows(layout, "G1", WINDOW)
    path = window_cache_path(layout, "G1", WINDOW, 64)
    stamp = path.stat().st_mtime_ns

    loaded = load_or_build_game_windows(layout, "G1", WINDOW)
    assert path.stat().st_mtime_ns == stamp                     # leu, não refez
    assert np.array_equal(score_shots(loaded, FakeModel()).scores, score_shots(built, FakeModel()).scores)

    game.boxes[:, 3] += 1.0                                     # cache de tracks mudou: refaz
    game.save(layout.tracks_path("G1"))
    load_or_build_game_windows(layout, "G1", WINDOW)
    assert path.stat().st_mtime_ns != stamp


def test_prebuild_in_parallel_writes_every_game(game, tmp_path):
    layout = ShotDatasetLayout(tmp_path)
    for game_id in ("A", "B"):
        game.save(layout.tracks_path(game_id))
    seen = []
    prebuild_game_windows(layout, ["A", "B"], WINDOW, workers=2, on_game=lambda done, total: seen.append(done))
    assert seen == [1, 2]
    assert all(window_cache_path(layout, g, WINDOW, 64).exists() for g in ("A", "B"))


def test_rule_scores_are_cached_next_to_the_windows(game, tmp_path):
    layout = ShotDatasetLayout(tmp_path)
    game.save(layout.tracks_path("G1"))
    windows = load_or_build_game_windows(layout, "G1", WINDOW)
    first = load_or_score_rule(layout, windows)
    rule_path = window_cache_path(layout, "G1", WINDOW, 64).with_name(f"G1_w{WINDOW}_h64_rule.npz")
    assert rule_path.exists()

    again = load_or_score_rule(layout, load_or_build_game_windows(layout, "G1", WINDOW))
    assert np.array_equal(first.scores, again.scores)
    assert np.array_equal(first.scores, score_rule(windows).scores)
