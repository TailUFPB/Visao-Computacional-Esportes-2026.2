import numpy as np
import pytest

from src.actions import (
    LearnedShootingClassifier,
    PoseFeatureExtractor,
    RuleBasedShootingClassifier,
    ShootingModelBundle,
    create_shooting_state_manager,
)
from src.actions.shot_dataset import (
    LABEL_NO_SHOT,
    LABEL_SHOT,
    Clip,
    ShotDatasetLayout,
    detect_events,
    match_events,
    replay_game,
)
from src.actions.shot_dataset.training import build_window_dataset, train_shooting_gbm

from tests.synthetic import contest_sequence, idle_sequence, make_game_tracks, shot_sequence

WINDOW = 30
RELEASE_OFFSET = 22   # frame do release dentro de shot_sequence


def _make_game(game_id: str, seed: int):
    """Um arremessador e um defensor contestando, alternando ao longo do jogo."""
    rng = np.random.default_rng(seed)
    shooter, contester, clips = [], [], []
    for _ in range(4):
        start = len(shooter)
        shooter += idle_sequence(40, cx=300, rng=rng) + shot_sequence(cx=300)
        contester += idle_sequence(40, cx=600, rng=rng) + contest_sequence(30, cx=600)
        center = start + 40 + RELEASE_OFFSET
        clips.append(Clip(game_id, 1, center, center - 30, center + 30, "rule", label=LABEL_SHOT))
        clips.append(Clip(game_id, 2, center, center - 30, center + 30, "rule", label=LABEL_NO_SHOT))
        # Candidatos aleatórios (jogador parado): os negativos "comuns" do dataset
        idle_center = start + 35
        for track_id in (1, 2):
            clips.append(Clip(game_id, track_id, idle_center, idle_center - 30, idle_center + 30,
                              "random", label=LABEL_NO_SHOT))
    tracks = make_game_tracks(game_id, [(1, 0, shooter), (2, 0, contester)])
    return tracks, clips


@pytest.fixture
def dataset_dir(tmp_path):
    layout = ShotDatasetLayout(tmp_path)
    clips = []
    for i in range(3):
        tracks, game_clips = _make_game(f"G{i}", seed=i)
        tracks.save(layout.tracks_path(tracks.game_id))
        clips += game_clips
    return layout, clips


def test_build_window_dataset_and_train(dataset_dir, tmp_path):
    layout, clips = dataset_dir
    ds = build_window_dataset(layout, clips, ["G0", "G1", "G2"], window_size=WINDOW,
                              jitter_frames=2, negative_stride=3)
    n_shots = sum(c.label == LABEL_SHOT for c in clips)
    assert ds.y.sum() == n_shots * 5
    # no_shot: janelas ao longo do clipe todo (até 21 com passo 3), não só no centro;
    # clipes encostados no início do track perdem as janelas incompletas
    n_neg_clips = len(clips) - n_shots
    assert n_neg_clips * 15 < (ds.y == 0).sum() <= n_neg_clips * 21
    assert set(np.unique(ds.groups)) == {"G0", "G1", "G2"}
    assert not ds.dropped_clips

    model, report = train_shooting_gbm(ds, n_splits=3)
    assert report.n_games == 3 and "model_roc_auc" in report.cv
    assert 0.0 < report.exit_score < report.enter_score < 1.0

    bundle_path = tmp_path / "shot_gbm.joblib"
    ShootingModelBundle(
        model=model, feature_names=ds.feature_names, window_size=WINDOW,
        enter_score=report.enter_score, exit_score=report.exit_score,
    ).save(bundle_path)

    manager = create_shooting_state_manager(bundle_path)
    assert isinstance(manager.classifier, LearnedShootingClassifier)
    assert (manager.window_size, manager.enter_score) == (WINDOW, report.enter_score)

    # Avaliação por evento num jogo novo: o modelo acha os arremessos e ignora o defensor
    tracks, val_clips = _make_game("V", seed=99)
    replay = replay_game(tracks, manager)
    events = detect_events(tracks, replay, manager.enter_score, manager.exit_score)
    metrics = match_events(events, val_clips, tolerance_frames=30)
    assert metrics.recall == 1.0
    assert metrics.fp_confirmed == 0


def test_learned_classifier_guards_and_fallback():
    class AlwaysShot:
        def predict_proba(self, x):
            return np.array([[0.0, 1.0]])

    clf = LearnedShootingClassifier(AlwaysShot())
    extractor = PoseFeatureExtractor()
    invalid = [extractor.extract(None)] * 30
    assert clf.score_window(invalid, [False] * 30) == 0.0

    valid = [extractor.extract(k) for k in shot_sequence()]
    assert clf.score_window(valid, [False] * 30) == 1.0
    # Frame isolado (track sem ID) usa a regra
    rule = RuleBasedShootingClassifier()
    assert clf.score_frame(valid[0]) == rule.score_frame(valid[0])


def test_state_manager_falls_back_to_rule(tmp_path):
    missing = create_shooting_state_manager(tmp_path / "nao_existe.joblib")
    assert isinstance(missing.classifier, RuleBasedShootingClassifier)
    assert (missing.window_size, missing.enter_score, missing.exit_score) == (24, 0.6, 0.35)

    stale = tmp_path / "stale.joblib"
    ShootingModelBundle(model=None, feature_names=["velha"], window_size=30,
                        enter_score=0.5, exit_score=0.3).save(stale)
    manager = create_shooting_state_manager(stale)
    assert isinstance(manager.classifier, RuleBasedShootingClassifier)
    assert manager.window_size == 24

    assert isinstance(create_shooting_state_manager(None).classifier, RuleBasedShootingClassifier)


def test_learned_classifier_ignores_short_windows():
    class AlwaysShot:
        def predict_proba(self, x):
            return np.array([[0.0, 1.0]])

    clf = LearnedShootingClassifier(AlwaysShot(), min_window_frames=WINDOW)
    extractor = PoseFeatureExtractor()
    valid = [extractor.extract(k) for k in shot_sequence()]
    assert clf.score_window(valid[-10:], [False] * 10) == 0.0
    assert clf.score_window(valid, [False] * WINDOW) == 1.0


def test_best_f1_threshold_picks_middle_of_ties():
    from src.actions.shot_dataset.training import best_f1_threshold

    y = np.array([0, 0, 1, 1])
    threshold, f1 = best_f1_threshold(y, np.array([0.1, 0.2, 0.8, 0.9]))
    assert f1 == 1.0
    assert 0.4 <= threshold <= 0.6


def test_negative_windows_skip_frames_near_a_labeled_release(dataset_dir):
    layout, clips = dataset_dir
    # 2o arremesso do track: longe do início, todas as janelas são completas
    shot = next(c for c in clips if c.game_id == "G0" and c.label == LABEL_SHOT and c.center_frame > 100)
    # Finta rotulada logo antes do arremesso real do mesmo jogador
    fake = Clip("G0", shot.track_id, shot.center_frame - 20, shot.center_frame - 50,
                shot.center_frame - 10, "rule", label=LABEL_NO_SHOT)
    ds = build_window_dataset(layout, [shot, fake], ["G0"], window_size=WINDOW,
                              jitter_frames=0, negative_stride=1)
    n_neg = int((ds.y == 0).sum())
    # ends de center-50 a center-10; só os com |end - release| > 15 viram negativos
    assert n_neg == len(range(shot.center_frame - 50, shot.center_frame - 15))


def test_wrist_gate_skips_windows_without_raised_arm():
    class AlwaysShot:
        def predict_proba(self, x):
            return np.array([[0.0, 1.0]])

    extractor = PoseFeatureExtractor()
    idle = [extractor.extract(k) for k in idle_sequence(WINDOW)]      # punho abaixo do ombro
    shot = [extractor.extract(k) for k in shot_sequence()]
    clf = LearnedShootingClassifier(AlwaysShot())
    assert clf.score_window(idle, [False] * WINDOW) == 0.0
    assert clf.score_window(shot, [False] * WINDOW) == 1.0
    assert LearnedShootingClassifier(AlwaysShot(), min_wrist_height=None).score_window(idle, [False] * WINDOW) == 1.0


def test_tune_event_threshold_uses_out_of_fold_models(dataset_dir):
    from src.actions.shot_dataset.training import EVENT_SWEEP, tune_event_threshold

    layout, clips = dataset_dir
    ds = build_window_dataset(layout, clips, ["G0", "G1", "G2"], window_size=WINDOW, jitter_frames=2)
    _, report = train_shooting_gbm(ds, n_splits=3)
    assert set(report.fold_models) == {"G0", "G1", "G2"}

    enter, exit_, metrics = tune_event_threshold(layout, clips, report.fold_models, WINDOW)
    assert enter in EVENT_SWEEP and exit_ < enter
    assert metrics["recall"] == 1.0 and metrics["fp_confirmed"] == 0
