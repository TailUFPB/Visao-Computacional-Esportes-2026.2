import os

import numpy as np

from src.actions import LearnedShootingClassifier
from src.actions.shooting_state_manager import ShootingStateManager
from src.actions.shot_dataset import GameTracks, detect_events, replay_game
from src.actions.shot_dataset.feature_cache import (
    GameFeatures,
    features_path,
    load_game_features,
    window_dataset_from_cache,
)
from src.actions.shot_dataset.training import build_window_dataset, train_shooting_gbm

from tests.test_learned_shooting_classifier import WINDOW, dataset_dir  # noqa: F401 (fixture)

GAMES = ["G0", "G1", "G2"]


def _cache(layout):
    return {g: load_game_features(layout, g, window_size=WINDOW) for g in GAMES}


def test_dataset_from_cache_matches_replay(dataset_dir):
    layout, clips = dataset_dir
    expected = build_window_dataset(layout, clips, GAMES, window_size=WINDOW, jitter_frames=2, negative_stride=3)
    got = window_dataset_from_cache(_cache(layout), clips, GAMES, WINDOW, jitter_frames=2, negative_stride=3)
    np.testing.assert_allclose(got.X, expected.X, equal_nan=True)
    assert (got.y == expected.y).all() and (got.groups == expected.groups).all()
    assert got.clip_ids == expected.clip_ids and got.dropped_clips == expected.dropped_clips


def test_cached_scores_match_replay(dataset_dir):
    layout, clips = dataset_dir
    cache = _cache(layout)
    ds = window_dataset_from_cache(cache, clips, GAMES, WINDOW, jitter_frames=2)
    model, _ = train_shooting_gbm(ds, n_splits=3)

    for game_id in GAMES:
        tracks = GameTracks.load(layout.tracks_path(game_id))
        manager = ShootingStateManager(LearnedShootingClassifier(model, min_window_frames=WINDOW),
                                       window_size=WINDOW)
        live = replay_game(tracks, manager)
        cached = cache[game_id].score(model)
        assert (cached.evaluated == live.evaluated).all()
        np.testing.assert_allclose(cached.scores[live.evaluated], live.scores[live.evaluated], atol=1e-6)
        assert detect_events(tracks, live, 0.5, 0.3) == detect_events(cache[game_id], cached, 0.5, 0.3)


def test_cache_is_reused_and_invalidated(dataset_dir):
    layout, _ = dataset_dir
    first = load_game_features(layout, "G0", window_size=WINDOW)
    path = features_path(layout, "G0", WINDOW, 64)
    assert path.exists() and GameFeatures.load(path).fingerprint == first.fingerprint

    tracks = GameTracks.load(layout.tracks_path("G0"))
    tracks.save(layout.tracks_path("G0"))
    os.utime(layout.tracks_path("G0"), (1, 1))   # tracks regravado: o cache tem que ser refeito
    assert load_game_features(layout, "G0", window_size=WINDOW).fingerprint != first.fingerprint


def test_sequence_cache_matches_live_windows(dataset_dir):
    from src.actions.rule_based_shooting_classifier import RuleBasedShootingClassifier
    from src.actions.shot_dataset.sequence_cache import load_game_sequences
    from src.actions.temporal_features import N_CHANNELS, window_tensor

    layout, _ = dataset_dir
    seq = load_game_sequences(layout, "G0", window_size=WINDOW)
    assert (seq.rows == load_game_features(layout, "G0", window_size=WINDOW).rows).all()

    live = {}

    def on_window(i, window):
        if len(window[0]) == WINDOW:
            live[i] = window_tensor(*window)

    tracks = GameTracks.load(layout.tracks_path("G0"))
    replay_game(tracks, ShootingStateManager(RuleBasedShootingClassifier(), window_size=WINDOW),
                on_window=on_window)
    cached = seq.tensors(range(len(seq.rows)))
    assert cached.shape == (len(seq.rows), WINDOW, N_CHANNELS)
    np.testing.assert_allclose(cached, np.stack([live[i] for i in seq.rows]), atol=1e-6)
    assert np.isfinite(cached).all() and cached[..., 2:].std() > 0


def test_blended_model_bundle_matches_cache(dataset_dir, tmp_path):
    """v6 (CNN + GBM): bundle salvo -> classificador no replay == score pelo cache."""
    from src.actions.learned_shooting_classifier import ShootingModelBundle, create_shooting_state_manager
    from src.actions.shot_dataset.feature_cache import labeled_window_rows
    from src.actions.shot_dataset.sequence_cache import load_game_sequences
    from src.actions.temporal_shooting_model import BlendedShootingModel, TemporalConfig, TemporalShootingModel

    layout, clips = dataset_dir
    cache = _cache(layout)
    seqs = {g: load_game_sequences(layout, g, window_size=WINDOW) for g in GAMES}
    ds = window_dataset_from_cache(cache, clips, GAMES, WINDOW, jitter_frames=2)
    rows = labeled_window_rows(cache, clips, GAMES, WINDOW, jitter_frames=2)
    X_seq = np.concatenate([seqs[g].tensors(rows.rows[rows.groups == g]) for g in GAMES])
    gbm, _ = train_shooting_gbm(ds, n_splits=3)
    cnn = TemporalShootingModel(TemporalConfig(hidden=8, epochs=2)).fit(X_seq, ds.y, device="cpu")
    model = BlendedShootingModel(gbm=gbm, cnn=cnn, blend=0.5)

    path = tmp_path / "v6.joblib"
    ShootingModelBundle(model=model, feature_names=list(ds.feature_names), window_size=WINDOW,
                        enter_score=0.5, exit_score=0.3).save(path)
    for game_id in GAMES:
        live = replay_game(GameTracks.load(layout.tracks_path(game_id)), create_shooting_state_manager(path))
        gf, gs = cache[game_id], seqs[game_id]
        cached = gf.score_with(lambda ks: model.predict_proba_window(gf.X[ks], gs.tensors(ks))[:, 1])
        np.testing.assert_allclose(cached.scores[live.evaluated], live.scores[live.evaluated], atol=1e-4)
