"""Dataset de janelas a partir dos clipes rotulados e treino do GBM."""

import numpy as np

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold

from ..learned_shooting_classifier import LearnedShootingClassifier
from ..rule_based_shooting_classifier import RuleBasedShootingClassifier
from ..shooting_state_manager import ShootingStateManager
from ..window_features import WindowFeatureBuilder
from .clips import LABEL_SHOT, NEGATIVE_LABELS, Clip
from .events import EventMetrics, detect_events, match_events
from .layout import ShotDatasetLayout
from .replay import replay_game
from .tracks import GameTracks

# (jogo, frames feitos, total) — chamado a cada frame do replay, para barra de progresso
GameProgress = Callable[[str, int, int], None]

# Histerese: exit proporcional ao enter, na mesma razão da regra (0.35 / 0.6)
EXIT_TO_ENTER_RATIO = 0.35 / 0.6
EVENT_SWEEP = np.round(np.arange(0.05, 0.96, 0.05), 2)


@dataclass
class WindowDataset:
    X: np.ndarray                  # (M, n_features)
    y: np.ndarray                  # (M,) 1 = arremesso
    groups: np.ndarray             # (M,) game_id — base do split por jogo
    clip_ids: List[str]
    feature_names: List[str]
    dropped_clips: List[str] = field(default_factory=list)  # sem janela completa perto do centro

    @property
    def rule_scores(self) -> np.ndarray:
        return self.X[:, self.feature_names.index("rule_score")]


def build_window_dataset(
    layout: ShotDatasetLayout,
    clips: Sequence[Clip],
    game_ids: Sequence[str],
    window_size: int,
    jitter_frames: int = 3,
    negative_stride: int = 3,
    min_crop_height_px: int = 64,
    builder: Optional[WindowFeatureBuilder] = None,
    on_progress: Optional[GameProgress] = None,
) -> WindowDataset:
    """Janelas rotuladas a partir dos clipes.

    - shot: janelas terminando a até ±jitter_frames do centro (release).
    - no_shot: não há arremesso em nenhum ponto do clipe, então toda janela
      terminando dentro dele é negativa (a cada negative_stride frames). Isso
      inclui as transições — ex.: defensor começando a levantar o braço.
      Exceto a menos de meia janela de um release rotulado do mesmo jogador
      (finta logo antes do arremesso): ali o rótulo seria contraditório.

    As janelas saem do replay do step de produção (mesma janela, mesmo
    descarte de tracks), então treino e inferência veem a mesma coisa. Só
    entram janelas completas — as únicas que o LearnedShootingClassifier
    classifica.
    """
    builder = builder or WindowFeatureBuilder()
    rows, labels, groups, clip_ids, dropped = [], [], [], [], []

    for game_id in game_ids:
        game_clips = [c for c in clips if c.game_id == game_id and c.label in (LABEL_SHOT, *NEGATIVE_LABELS)]
        if not game_clips:
            continue
        releases = [(c.track_id, c.center_frame) for c in game_clips if c.label == LABEL_SHOT]
        ends = {
            c.clip_id: _window_ends(c, releases, window_size, jitter_frames, negative_stride)
            for c in game_clips
        }
        tracks = GameTracks.load(layout.tracks_path(game_id))
        requests = {(c.track_id, end) for c in game_clips for end in ends[c.clip_id]}
        replay = replay_game(
            tracks,
            ShootingStateManager(RuleBasedShootingClassifier(), window_size=window_size),
            min_crop_height_px=min_crop_height_px,
            window_requests=requests,
            on_frame=_bind_game(on_progress, game_id),
        )
        for clip in game_clips:
            windows = [replay.windows.get((clip.track_id, end)) for end in ends[clip.clip_id]]
            windows = [w for w in windows if w is not None and len(w[0]) == window_size]
            if not windows:
                dropped.append(clip.clip_id)
                continue
            for features, prior in windows:
                rows.append(builder.build(features, prior))
                labels.append(int(clip.label == LABEL_SHOT))
                groups.append(game_id)
                clip_ids.append(clip.clip_id)

    n_features = len(builder.feature_names)
    return WindowDataset(
        X=np.asarray(rows, dtype=np.float32).reshape(-1, n_features),
        y=np.asarray(labels, dtype=np.int32),
        groups=np.asarray(groups),
        clip_ids=clip_ids,
        feature_names=list(builder.feature_names),
        dropped_clips=dropped,
    )


def _window_ends(
    clip: Clip, releases: Sequence[Tuple[int, int]], window_size: int,
    jitter_frames: int, negative_stride: int,
) -> List[int]:
    """Frames finais das janelas de um clipe (ver build_window_dataset)."""
    if clip.label == LABEL_SHOT:
        return list(range(clip.center_frame - jitter_frames, clip.center_frame + jitter_frames + 1))
    return [
        end for end in range(clip.start_frame, clip.end_frame + 1, negative_stride)
        if not any(track == clip.track_id and abs(end - release) <= window_size // 2
                   for track, release in releases)
    ]


GBM_PARAMS: Dict[str, Any] = dict(
    max_iter=300,
    learning_rate=0.05,
    max_leaf_nodes=15,
    min_samples_leaf=10,
    l2_regularization=1.0,
    class_weight="balanced",
)


def make_gbm(seed: int = 0, **overrides: Any) -> HistGradientBoostingClassifier:
    """GBM leve: poucas folhas e regularização, pensado para centenas/milhares de janelas."""
    return HistGradientBoostingClassifier(**(GBM_PARAMS | overrides), random_state=seed)


@dataclass
class TrainReport:
    n_windows: int
    n_positive: int
    n_games: int
    enter_score: float
    exit_score: float
    cv: Dict[str, float] = field(default_factory=dict)  # vazio se < 2 jogos de treino
    # Modelo de cada fold, indexado pelo jogo que ele NÃO viu (para escolher o limiar por evento)
    fold_models: Dict[str, Any] = field(default_factory=dict)


def train_shooting_gbm(
    dataset: WindowDataset, n_splits: int = 5, seed: int = 0,
    on_fold: Optional[Callable[[int, int], None]] = None,
):
    """Validação cruzada agrupada por jogo (escolhe o limiar) + ajuste final em tudo.

    on_fold é chamado após cada fold com (folds feitos, total).

    Returns:
        (modelo ajustado, TrainReport)
    """
    if len(np.unique(dataset.y)) < 2:
        raise ValueError("O treino precisa de janelas de arremesso e de não arremesso.")

    games = np.unique(dataset.groups)
    report = TrainReport(
        n_windows=len(dataset.y),
        n_positive=int(dataset.y.sum()),
        n_games=len(games),
        enter_score=0.5,
        exit_score=round(0.5 * EXIT_TO_ENTER_RATIO, 4),
    )

    if len(games) >= 2:
        oof = np.zeros(len(dataset.y), dtype=np.float64)
        n_folds = min(n_splits, len(games))
        for fold, (train_idx, test_idx) in enumerate(GroupKFold(n_splits=n_folds).split(
            dataset.X, dataset.y, dataset.groups
        ), start=1):
            model = make_gbm(seed).fit(dataset.X[train_idx], dataset.y[train_idx])
            oof[test_idx] = model.predict_proba(dataset.X[test_idx])[:, 1]
            for game in np.unique(dataset.groups[test_idx]):
                report.fold_models[str(game)] = model
            if on_fold is not None:
                on_fold(fold, n_folds)

        threshold, f1 = best_f1_threshold(dataset.y, oof)
        report.enter_score = threshold
        report.exit_score = round(threshold * EXIT_TO_ENTER_RATIO, 4)
        report.cv = {
            "model_roc_auc": _safe_metric(roc_auc_score, dataset.y, oof),
            "model_avg_precision": _safe_metric(average_precision_score, dataset.y, oof),
            "rule_roc_auc": _safe_metric(roc_auc_score, dataset.y, dataset.rule_scores),
            "rule_avg_precision": _safe_metric(average_precision_score, dataset.y, dataset.rule_scores),
            "model_window_f1": round(f1, 4),
        }

    model = make_gbm(seed).fit(dataset.X, dataset.y)
    return model, report


def tune_event_threshold(
    layout: ShotDatasetLayout,
    clips: Sequence[Clip],
    fold_models: Dict[str, Any],
    window_size: int,
    min_crop_height_px: int = 64,
    tolerance_s: float = 1.0,
    on_progress: Optional[GameProgress] = None,
    refractory_frames: int = 0,
) -> Tuple[float, float, Dict[str, float]]:
    """Escolhe o limiar de entrada pelo F1 POR EVENTO, no jogo inteiro, fora da amostra.

    Cada jogo de treino é reprocessado com o modelo do fold que não o viu,
    exatamente como a avaliação faz com os jogos de validação. O limiar por
    janela (best_f1_threshold) só vê as janelas dos clipes candidatos e
    subestima os disparos no resto do jogo.

    Returns:
        (enter, exit, métricas por evento no limiar escolhido)
    """
    scored = []
    for game_id, model in fold_models.items():
        tracks = GameTracks.load(layout.tracks_path(game_id))
        classifier = LearnedShootingClassifier(model, min_window_frames=window_size)
        manager = ShootingStateManager(classifier, window_size=window_size)
        scored.append((tracks, replay_game(
            tracks, manager, min_crop_height_px=min_crop_height_px,
            on_frame=_bind_game(on_progress, game_id),
        )))

    results = []
    for enter in EVENT_SWEEP:
        total = EventMetrics()
        for tracks, replay in scored:
            events = detect_events(tracks, replay, float(enter), float(enter * EXIT_TO_ENTER_RATIO),
                                   refractory_frames=refractory_frames)
            m = match_events(events, [c for c in clips if c.game_id == tracks.game_id],
                             tolerance_frames=int(round(tolerance_s * tracks.fps)))
            total.tp, total.fn = total.tp + m.tp, total.fn + m.fn
            total.fp_confirmed += m.fp_confirmed
            total.fp_unlabeled += m.fp_unlabeled
        results.append((float(enter), total))

    f1s = np.array([m.f1 for _, m in results])
    best = np.flatnonzero(f1s >= f1s.max() - 1e-9)
    enter, metrics = results[best[len(best) // 2]]
    return enter, round(enter * EXIT_TO_ENTER_RATIO, 4), metrics.as_dict()


def best_f1_threshold(y: np.ndarray, scores: np.ndarray) -> tuple:
    """Limiar em [0.05, 0.95] com maior F1 por janela.

    Quando vários limiares empatam no F1 máximo (classes bem separadas),
    usa o do meio da faixa: o extremo inferior deixaria a histerese
    permissiva demais em dados novos.
    """
    thresholds = np.round(np.arange(0.05, 0.96, 0.01), 2)
    f1s = []
    for threshold in thresholds:
        pred = scores >= threshold
        tp = int((pred & (y == 1)).sum())
        fp = int((pred & (y == 0)).sum())
        fn = int((~pred & (y == 1)).sum())
        f1s.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    f1s = np.asarray(f1s)
    best = np.flatnonzero(f1s >= f1s.max() - 1e-9)
    return float(thresholds[best[len(best) // 2]]), float(f1s.max())


def _bind_game(on_progress: Optional[GameProgress], game_id: str):
    if on_progress is None:
        return None
    return lambda done, total: on_progress(game_id, done, total)


def _safe_metric(fn, y, scores) -> float:
    return round(float(fn(y, scores)), 4) if len(np.unique(y)) == 2 else float("nan")
