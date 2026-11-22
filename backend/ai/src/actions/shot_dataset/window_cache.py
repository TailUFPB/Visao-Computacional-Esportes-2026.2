"""Cache das janelas de um jogo: o replay roda uma vez e serve a qualquer modelo.

O replay do step de produção (replay.py) é caro porque, a cada jogador e
frame, extrai a pose, monta a janela, calcula as features e chama o modelo
uma vez. Nada disso depende do modelo, exceto a última chamada. Aqui o
replay roda uma vez só, registrando cada chamada do classificador:
- as features de pose daquele frame e o prior do detector;
- quais chamadas formam a janela (o deque do ShootingStateManager);
- a qual chamada cada detecção do cache deve o seu score.

Com isso, pontuar um modelo novo é uma previsão em lote, e o resultado é
idêntico ao do replay (mesmas janelas, mesmos filtros, mesmas features).
As linhas que o modelo de arremesso pontua (janela cheia, pose suficiente,
punho acima do ombro) ficam gravadas em disco; as demais são montadas
quando alguém pede (rebote, dataset de treino, regra).
"""

import hashlib
import json

from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from ..base_shooting_classifier import BaseShootingClassifier
from ..pose_features import PoseFeatures
from ..rule_based_shooting_classifier import RuleBasedShootingClassifier
from ..shooting_state_manager import ShootingStateManager
from ..window_features import WindowFeatureBuilder
from .layout import ShotDatasetLayout
from .replay import replay_game
from .tracks import GameTracks

# Mude ao alterar pose_features, window_features, a regra, o step ou este arquivo: invalida os caches.
WINDOW_CACHE_VERSION = 1
MIN_VALID_FRAMES = 5           # o mesmo guard do LearnedShootingClassifier e do ReboundClassifier
MIN_WRIST_HEIGHT = 0.0         # filtro do punho do LearnedShootingClassifier
MAX_CALLS = 1 << 24            # o índice da chamada passa pelo score float32 do replay

POSE_FLOATS = (
    "elbow_angle_left", "elbow_angle_right", "knee_angle_left", "knee_angle_right",
    "wrist_rel_height_left", "wrist_rel_height_right", "torso_height", "hip_line_y",
)

GameProgress = Callable[[str, int, int], None]


@dataclass
class WindowScores:
    """O que detect_events usa de um replay: score por detecção e se ela foi avaliada."""
    scores: np.ndarray       # (N,) float32
    evaluated: np.ndarray    # (N,) bool


@dataclass
class GameWindows:
    """Chamadas do classificador num replay de um jogo, na ordem em que aconteceram."""
    game_id: str
    window_size: int
    call_ref: np.ndarray      # (N,) int32: chamada cujo score a detecção recebe (-1 = score 0)
    evaluated: np.ndarray     # (N,) bool, igual ao ReplayResult.evaluated
    track: np.ndarray         # (C,) int32
    frame: np.ndarray         # (C,) int32
    pose: np.ndarray          # (C, len(POSE_FLOATS)) float64
    above_nose: np.ndarray    # (C,) bool
    valid: np.ndarray         # (C,) bool
    prior: np.ndarray         # (C,) bool
    window_start: np.ndarray  # (C,) int32: posição em `order` da 1a chamada da janela
    order: np.ndarray         # (C,) int32: chamadas agrupadas por janela contínua do track
    position: np.ndarray      # (C,) int32: posição de cada chamada em `order`
    shot_rows: np.ndarray     # (G,) int32: chamadas que o modelo de arremesso pontua
    shot_X: np.ndarray        # (G, F) float32: features dessas janelas
    tag: str = ""             # identidade do cache em disco (vazio se não veio do disco)
    # PoseFeatures e priors na ordem de `order`, montados uma vez: janelas vizinhas os compartilham
    _sorted: Optional[Tuple[List[PoseFeatures], List[bool]]] = field(
        default=None, init=False, repr=False, compare=False)

    def __len__(self) -> int:
        return len(self.track)

    @property
    def window_length(self) -> np.ndarray:
        return self.position - self.window_start + 1

    @property
    def full(self) -> np.ndarray:
        return self.window_length == self.window_size

    def valid_count(self) -> np.ndarray:
        return self._window_sum(self.valid)

    def window(self, call: int) -> Tuple[List[PoseFeatures], List[bool]]:
        """Janela exatamente como o ShootingStateManager a entregaria nesta chamada."""
        if self._sorted is None:
            self._sorted = ([self._features(k) for k in self.order], [bool(self.prior[k]) for k in self.order])
        features, priors = self._sorted
        lo, hi = int(self.window_start[call]), int(self.position[call]) + 1
        return features[lo:hi], priors[lo:hi]

    def scores_from_calls(self, call_scores: np.ndarray) -> WindowScores:
        """Score de cada detecção do jogo, dado o score de cada chamada."""
        padded = np.concatenate([call_scores, [0.0]])       # call_ref -1 aponta para o 0 do fim
        scores = padded[np.where(self.call_ref >= 0, self.call_ref, len(call_scores))]
        return WindowScores(scores=scores.astype(np.float32), evaluated=self.evaluated)

    def call_index(self) -> Dict[Tuple[int, int], int]:
        """(track_id, frame) -> última chamada do frame (a janela que o replay devolveria)."""
        return {(int(t), int(f)): k for k, (t, f) in enumerate(zip(self.track, self.frame))}

    def _features(self, k: int) -> PoseFeatures:
        if not self.valid[k]:
            return PoseFeatures.invalid()
        values = {name: float(v) for name, v in zip(POSE_FLOATS, self.pose[k])}
        return PoseFeatures(wrist_above_nose=bool(self.above_nose[k]), valid=True, **values)

    def _window_sum(self, values: np.ndarray) -> np.ndarray:
        cumulative = np.concatenate([[0], np.cumsum(values[self.order].astype(np.int64))])
        return cumulative[self.position + 1] - cumulative[self.window_start]


def score_shots(windows: GameWindows, model) -> WindowScores:
    """Scores do LearnedShootingClassifier com este modelo, sem replay."""
    call_scores = np.zeros(len(windows), dtype=np.float64)
    if len(windows.shot_rows):
        call_scores[windows.shot_rows] = model.predict_proba(windows.shot_X)[:, 1]
    return windows.scores_from_calls(call_scores)


def _call_scores(windows: GameWindows, calls: Iterable[int], score_fn: Callable[[int], float]) -> np.ndarray:
    call_scores = np.zeros(len(windows), dtype=np.float64)
    for k in calls:
        call_scores[k] = score_fn(int(k))
    return call_scores


def score_calls(windows: GameWindows, calls: Iterable[int], score_fn: Callable[[int], float]) -> WindowScores:
    """Scores com uma função por chamada (as demais chamadas valem 0)."""
    return windows.scores_from_calls(_call_scores(windows, calls, score_fn))


def _rule_call_scores(windows: GameWindows) -> np.ndarray:
    rule = RuleBasedShootingClassifier()
    calls = np.flatnonzero(windows.valid_count() >= rule.config.min_valid_frames_in_window)
    return _call_scores(windows, calls, lambda k: rule.score_window(*windows.window(k)))


def score_rule(windows: GameWindows) -> WindowScores:
    """Scores da regra (RuleBasedShootingClassifier padrão), sem replay."""
    return windows.scores_from_calls(_rule_call_scores(windows))


def score_rebounds(windows: GameWindows, classifier) -> WindowScores:
    """Scores de um ReboundClassifier (ou da heurística), sem replay.

    Só janelas cheias dentro do gate do contexto chegam ao classificador; as
    outras valem 0 nele também, e montar a janela é a parte cara.
    """
    context = classifier.context

    def score(k: int) -> float:
        classifier.position = (int(windows.track[k]), int(windows.frame[k]))
        return classifier.score_window(*windows.window(k))

    calls = [k for k in np.flatnonzero(windows.full)
             if context.in_gate(int(windows.track[k]), int(windows.frame[k]))]
    return score_calls(windows, calls, score)


# ----- Construção (um replay) -----

class _CallRecorder(BaseShootingClassifier):
    """Classificador do replay de registro: devolve o índice da chamada como score."""

    def __init__(self):
        self.position: Tuple[int, int] = (-1, -1)
        self.calls: List[Tuple[int, int, PoseFeatures, bool]] = []

    def score_frame(self, features: PoseFeatures) -> float:
        return 0.0

    def score_window(self, window: Sequence[PoseFeatures], detector_prior: Sequence[bool]) -> float:
        track, frame = self.position
        self.calls.append((track, frame, window[-1], bool(detector_prior[-1])))
        if len(self.calls) >= MAX_CALLS:
            raise ValueError("Jogo com chamadas demais para o cache de janelas.")
        return float(len(self.calls))      # 1-based: 0 fica para "sem chamada"


class _RecordingManager(ShootingStateManager):
    """Informa (track, frame) ao gravador e marca onde começa cada janela contínua."""

    classifier: _CallRecorder

    def __init__(self, window_size: int):
        super().__init__(_CallRecorder(), window_size=window_size)
        self.new_window: List[bool] = []

    def register_and_classify(self, track_id, features, detector_prior, frame_id):
        if track_id >= 0:
            self.classifier.position = (track_id, frame_id)
            self.new_window.append(track_id not in self._windows)
        return super().register_and_classify(track_id, features, detector_prior, frame_id)


def build_game_windows(
    tracks: GameTracks, window_size: int, min_crop_height_px: int = 64,
    on_frame: Optional[Callable[[int, int], None]] = None,
) -> GameWindows:
    """Roda o replay uma vez e monta o cache (inclui as linhas do modelo de arremesso)."""
    manager = _RecordingManager(window_size)
    replay = replay_game(tracks, manager, min_crop_height_px=min_crop_height_px, on_frame=on_frame)
    calls = manager.classifier.calls

    call_ref = np.rint(replay.scores).astype(np.int32) - 1
    call_ref[tracks.track_ids < 0] = -1          # score_frame da regra; fora de detect_events
    track = np.array([c[0] for c in calls], dtype=np.int32)
    frame = np.array([c[1] for c in calls], dtype=np.int32)
    order, position, window_start = _window_layout(track, np.array(manager.new_window, dtype=bool), window_size)
    windows = GameWindows(
        game_id=tracks.game_id, window_size=window_size, call_ref=call_ref, evaluated=replay.evaluated,
        track=track, frame=frame,
        pose=np.array([[getattr(c[2], n) for n in POSE_FLOATS] for c in calls], dtype=np.float64)
        .reshape(len(calls), len(POSE_FLOATS)),
        above_nose=np.array([c[2].wrist_above_nose for c in calls], dtype=bool),
        valid=np.array([c[2].valid for c in calls], dtype=bool),
        prior=np.array([c[3] for c in calls], dtype=bool),
        window_start=window_start, order=order, position=position,
        shot_rows=np.empty(0, dtype=np.int32), shot_X=np.empty((0, 0), dtype=np.float32),
    )
    builder = WindowFeatureBuilder()
    rows = _shot_gate(windows)
    windows.shot_rows = rows.astype(np.int32)
    windows.shot_X = np.array([builder.build(*windows.window(k)) for k in rows], dtype=np.float32) \
        .reshape(len(rows), len(builder.feature_names))
    return windows


def _window_layout(track: np.ndarray, new_window: np.ndarray, window_size: int):
    """Agrupa as chamadas por janela contínua (o deque do track entre dois descartes)."""
    segment = np.zeros(len(track), dtype=np.int64)
    current: Dict[int, int] = {}
    n_segments = 0
    for k, (t, fresh) in enumerate(zip(track.tolist(), new_window.tolist())):
        if fresh or t not in current:
            current[t], n_segments = n_segments, n_segments + 1
        segment[k] = current[t]
    order = np.lexsort((np.arange(len(track)), segment)).astype(np.int32)
    position = np.empty(len(track), dtype=np.int32)
    position[order] = np.arange(len(track), dtype=np.int32)
    sorted_segment = segment[order]
    starts = np.flatnonzero(np.r_[True, sorted_segment[1:] != sorted_segment[:-1]])
    segment_start = np.repeat(starts, np.diff(np.r_[starts, len(track)]))
    window_start = np.maximum(segment_start, np.arange(len(track)) - window_size + 1)
    return order, position, window_start[position].astype(np.int32)


def _shot_gate(windows: GameWindows) -> np.ndarray:
    """Chamadas que o LearnedShootingClassifier pontua (as demais têm score 0)."""
    wrist = np.fmax(windows.pose[:, POSE_FLOATS.index("wrist_rel_height_left")],
                    windows.pose[:, POSE_FLOATS.index("wrist_rel_height_right")])
    high = windows.valid & (wrist >= MIN_WRIST_HEIGHT)
    gate = windows.full & (windows.valid_count() >= MIN_VALID_FRAMES) & (windows._window_sum(high) > 0)
    return np.flatnonzero(gate)


# ----- Disco -----

def window_cache_path(layout: ShotDatasetLayout, game_id: str, window_size: int, min_crop_height_px: int) -> Path:
    return layout.root / "window_cache" / f"{game_id}_w{window_size}_h{min_crop_height_px}.npz"


def _cache_tag(tracks_path: Path, window_size: int, min_crop_height_px: int) -> str:
    digest = hashlib.sha256()
    with tracks_path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return json.dumps({
        "version": WINDOW_CACHE_VERSION, "tracks_sha256": digest.hexdigest(), "window": window_size,
        "min_crop_height": min_crop_height_px, "features": WindowFeatureBuilder().feature_names,
    }, sort_keys=True)


_ARRAYS = ("call_ref", "evaluated", "track", "frame", "pose", "above_nose", "valid", "prior",
           "window_start", "order", "position", "shot_rows", "shot_X")


def load_or_build_game_windows(
    layout: ShotDatasetLayout, game_id: str, window_size: int, min_crop_height_px: int = 64,
    on_frame: Optional[Callable[[int, int], None]] = None,
) -> GameWindows:
    """Lê o cache do jogo; refaz se o cache de tracks, a janela ou as features mudaram."""
    path = window_cache_path(layout, game_id, window_size, min_crop_height_px)
    tag = _cache_tag(layout.tracks_path(game_id), window_size, min_crop_height_px)
    if path.exists():
        with np.load(path, allow_pickle=False) as data:
            if str(data["tag"]) == tag:
                return GameWindows(game_id=game_id, window_size=window_size, tag=tag,
                                   **{k: data[k] for k in _ARRAYS})
    windows = build_game_windows(GameTracks.load(layout.tracks_path(game_id)), window_size,
                                 min_crop_height_px, on_frame)
    windows.tag = tag
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(tmp, tag=np.array(tag), **{k: getattr(windows, k) for k in _ARRAYS})
    tmp.replace(path)
    return windows


def load_or_score_rule(layout: ShotDatasetLayout, windows: GameWindows, min_crop_height_px: int = 64) -> WindowScores:
    """score_rule com os scores por chamada guardados ao lado do cache (a regra não muda entre modelos)."""
    base = window_cache_path(layout, windows.game_id, windows.window_size, min_crop_height_px)
    path = base.with_name(base.stem + "_rule.npz")
    if windows.tag and path.exists():
        with np.load(path, allow_pickle=False) as data:
            if str(data["tag"]) == windows.tag:
                return windows.scores_from_calls(data["call_scores"])
    call_scores = _rule_call_scores(windows)
    if windows.tag:
        tmp = path.with_name(path.stem + ".tmp.npz")
        np.savez_compressed(tmp, tag=np.array(windows.tag), call_scores=call_scores)
        tmp.replace(path)
    return windows.scores_from_calls(call_scores)


def _build_one(root: str, game_id: str, window_size: int, min_crop_height_px: int) -> str:
    load_or_build_game_windows(ShotDatasetLayout(Path(root)), game_id, window_size, min_crop_height_px)
    return game_id


def prebuild_game_windows(
    layout: ShotDatasetLayout, game_ids: Sequence[str], window_size: int, min_crop_height_px: int = 64,
    workers: int = 1, on_game: Optional[Callable[[int, int], None]] = None,
) -> None:
    """Garante o cache de vários jogos, em paralelo (um processo por jogo, até `workers`).

    Só os jogos sem cache válido custam: os outros são lidos e descartados.
    """
    games = list(dict.fromkeys(game_ids))
    if workers <= 1 or len(games) <= 1:
        for done, game_id in enumerate(games, start=1):
            load_or_build_game_windows(layout, game_id, window_size, min_crop_height_px)
            if on_game is not None:
                on_game(done, len(games))
        return
    with ProcessPoolExecutor(max_workers=min(workers, len(games))) as pool:
        futures = [pool.submit(_build_one, str(layout.root), g, window_size, min_crop_height_px) for g in games]
        for done, future in enumerate(as_completed(futures), start=1):
            future.result()
            if on_game is not None:
                on_game(done, len(games))
