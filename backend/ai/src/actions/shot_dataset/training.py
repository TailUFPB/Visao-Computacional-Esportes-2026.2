"""Dataset de janelas a partir dos clipes rotulados e treino do GBM."""

import numpy as np

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Protocol, Sequence, Tuple

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold

from ..window_features import WindowFeatureBuilder
from .clips import LABEL_NO_SHOT, LABEL_REBOUND, LABEL_SHOT, Clip
from .defenders import SOURCE_DEFENDER, defender_clips
from .events import EventMetrics, detect_events, match_events
from .layout import ShotDatasetLayout
from .tracks import GameTracks
from .window_cache import GameWindows, WindowScores, load_or_build_game_windows, score_shots

# (jogo, frames feitos, total) — chamado a cada frame do replay, para barra de progresso
GameProgress = Callable[[str, int, int], None]

# Histerese: exit proporcional ao enter, na mesma razão da regra (0.35 / 0.6)
EXIT_TO_ENTER_RATIO = 0.35 / 0.6
EVENT_SWEEP = np.round(np.arange(0.05, 0.96, 0.05), 2)

# Rótulos que entram no treino; o alvo é o positivo e os demais são negativos.
TRAINABLE_LABELS = (LABEL_SHOT, LABEL_NO_SHOT, LABEL_REBOUND)

# (track_id, frame final da janela) -> features de contexto daquele jogador
ContextFn = Callable[[int, int], np.ndarray]


class WindowContext(Protocol):
    """Features além da pose (ex.: distância ao aro), calculadas do cache do jogo."""
    feature_names: List[str]

    def for_game(self, tracks: GameTracks) -> ContextFn: ...


# Scores de um jogo para o modelo de um fold (escolha do limiar por evento)
GameScorer = Callable[[GameTracks, GameWindows, Any], WindowScores]


@dataclass
class WindowDataset:
    X: np.ndarray                  # (M, n_features)
    y: np.ndarray                  # (M,) 1 = arremesso
    groups: np.ndarray             # (M,) game_id — base do split por jogo
    clip_ids: List[str]
    feature_names: List[str]
    dropped_clips: List[str] = field(default_factory=list)  # sem janela completa perto do centro
    n_defender_clips: int = 0      # negativos de defensor gerados (defender_negatives)
    n_defender_windows: int = 0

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
    positive_label: str = LABEL_SHOT,
    require_moment: bool = False,
    context: Optional[WindowContext] = None,
    defender_negatives: bool = False,
) -> WindowDataset:
    """Janelas rotuladas a partir dos clipes.

    - positivo (positive_label, ex.: shot): janelas terminando a até
      ±jitter_frames do centro (release do arremesso, posse do rebote).
    - os demais rótulos de TRAINABLE_LABELS: não há o lance em nenhum ponto
      do clipe, então toda janela terminando dentro dele é negativa (a cada
      negative_stride frames). Isso inclui as transições — ex.: defensor
      começando a levantar o braço. Exceto a menos de meia janela de um
      positivo rotulado do mesmo jogador (finta logo antes do arremesso):
      ali o rótulo seria contraditório.
    - require_moment: positivos sem o instante marcado à mão (rebotes
      antigos) ficam fora, nem positivos nem negativos.
    - context: acrescenta features por (jogador, frame) depois das da pose.
    - defender_negatives: soma os negativos de defensor (defenders.py): os
      jogadores colados em quem arremessou, no release. Só no treino; nada
      vai para o clips.csv.

    As janelas saem do cache do replay do step de produção (window_cache:
    mesma janela, mesmo descarte de tracks), então treino e inferência veem
    a mesma coisa. Só entram janelas completas — as únicas que o
    LearnedShootingClassifier classifica.
    """
    builder = builder or WindowFeatureBuilder()
    rows, labels, groups, clip_ids, dropped = [], [], [], [], []
    n_defender_clips = n_defender_windows = 0

    for game_id in game_ids:
        game_clips = [
            c for c in clips
            if c.game_id == game_id and c.label in TRAINABLE_LABELS
            and not (require_moment and c.label == positive_label and not c.moment_marked)
        ]
        if not game_clips:
            continue
        tracks = GameTracks.load(layout.tracks_path(game_id))
        if defender_negatives:
            # todos os clipes do jogo: um "incerto" ou pendente do vizinho também barra o negativo
            extra = defender_clips(tracks, [c for c in clips if c.game_id == game_id], window_size)
            n_defender_clips += len(extra)
            game_clips += extra
        releases = [(c.track_id, c.center_frame) for c in game_clips if c.label == positive_label]
        ends = {
            c.clip_id: _window_ends(c, releases, window_size, jitter_frames, negative_stride, positive_label)
            for c in game_clips
        }
        windows = load_or_build_game_windows(layout, game_id, window_size, min_crop_height_px,
                                             on_frame=_bind_game(on_progress, game_id))
        calls, full = windows.call_index(), windows.full
        context_fn = context.for_game(tracks) if context is not None else None
        for clip in game_clips:
            keyed = [(end, calls.get((clip.track_id, end))) for end in ends[clip.clip_id]]
            keyed = [(end, k) for end, k in keyed if k is not None and full[k]]
            if not keyed:
                if clip.source != SOURCE_DEFENDER:
                    dropped.append(clip.clip_id)
                continue
            if clip.source == SOURCE_DEFENDER:
                n_defender_windows += len(keyed)
            for end, k in keyed:
                row = builder.build(*windows.window(k))
                if context_fn is not None:
                    row = np.concatenate([row, context_fn(clip.track_id, end)])
                rows.append(row)
                labels.append(int(clip.label == positive_label))
                groups.append(game_id)
                clip_ids.append(clip.clip_id)

    names = list(builder.feature_names) + (list(context.feature_names) if context is not None else [])
    return WindowDataset(
        X=np.asarray(rows, dtype=np.float32).reshape(-1, len(names)),
        y=np.asarray(labels, dtype=np.int32),
        groups=np.asarray(groups),
        clip_ids=clip_ids,
        feature_names=names,
        dropped_clips=dropped,
        n_defender_clips=n_defender_clips,
        n_defender_windows=n_defender_windows,
    )


def _window_ends(
    clip: Clip, releases: Sequence[Tuple[int, int]], window_size: int,
    jitter_frames: int, negative_stride: int, positive_label: str = LABEL_SHOT,
) -> List[int]:
    """Frames finais das janelas de um clipe (ver build_window_dataset)."""
    if clip.label == positive_label:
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
    make_scorer: Optional[GameScorer] = None,
    positive_label: str = LABEL_SHOT,
    require_moment: bool = False,
) -> Tuple[float, float, Dict[str, float]]:
    """Escolhe o limiar de entrada pelo F1 POR EVENTO, no jogo inteiro, fora da amostra.

    Cada jogo de treino é pontuado com o modelo do fold que não o viu,
    exatamente como a avaliação faz com os jogos de validação. O limiar por
    janela (best_f1_threshold) só vê as janelas dos clipes candidatos e
    subestima os disparos no resto do jogo. As janelas vêm do cache do
    jogo (window_cache): o replay roda uma vez e cada fold é uma previsão
    em lote.

    make_scorer troca o classificador (ex.: o de rebote, que precisa do
    contexto do jogo); positive_label e require_moment vão para o match_events.

    Returns:
        (enter, exit, métricas por evento no limiar escolhido)
    """
    def default_scorer(_tracks: GameTracks, windows: GameWindows, model: Any) -> WindowScores:
        return score_shots(windows, model)

    make_scorer = make_scorer or default_scorer
    scored = []
    for game_id, model in fold_models.items():
        tracks = GameTracks.load(layout.tracks_path(game_id))
        windows = load_or_build_game_windows(layout, game_id, window_size, min_crop_height_px,
                                             on_frame=_bind_game(on_progress, game_id))
        scored.append((tracks, make_scorer(tracks, windows, model)))

    results = []
    for enter in EVENT_SWEEP:
        total = EventMetrics()
        for tracks, replay in scored:
            events = detect_events(tracks, replay, float(enter), float(enter * EXIT_TO_ENTER_RATIO),
                                   refractory_frames=refractory_frames)
            m = match_events(events, [c for c in clips if c.game_id == tracks.game_id],
                             tolerance_frames=int(round(tolerance_s * tracks.fps)),
                             positive_label=positive_label, require_moment=require_moment)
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
