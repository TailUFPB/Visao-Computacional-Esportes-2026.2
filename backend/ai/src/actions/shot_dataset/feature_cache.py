"""Cache das features de janela de um jogo: um replay por jogo, uma vez só.

O score do LearnedShootingClassifier é função pura da janela (0 se ela é
curta, tem pouca pose válida ou não passa no filtro do punho; senão,
predict_proba das features), e as janelas não dependem do modelo. Então o
replay — a etapa cara (minutos por jogo) — roda uma vez, e qualquer modelo
é avaliado no jogo inteiro em segundos. É o que viabiliza comparar várias
seeds e hiperparâmetros (scripts/shooting_experiments.py).

Equivalência com o replay: tests/test_feature_cache.py.
"""

import json
import numpy as np

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

from ..learned_shooting_classifier import LearnedShootingClassifier
from ..rule_based_shooting_classifier import RuleBasedShootingClassifier
from ..shooting_state_manager import ShootingStateManager
from ..window_features import WindowFeatureBuilder
from .clips import LABEL_SHOT, NEGATIVE_LABELS, Clip
from .layout import ShotDatasetLayout
from .replay import ReplayResult, replay_game
from .tracks import GameTracks
from .training import WindowDataset, _window_ends

CACHE_VERSION = 1


@dataclass
class GameFeatures:
    """Features de todas as janelas completas de um jogo.

    Tem game_id, fps, track_ids e frame_ids como o GameTracks, então serve
    direto para detect_events / match_events.
    """
    game_id: str
    fps: float
    track_ids: np.ndarray      # (N,) por observação, como no GameTracks
    frame_ids: np.ndarray      # (N,)
    evaluated: np.ndarray      # (N,) bool: janela atualizada neste frame
    rows: np.ndarray           # (K,) índice da observação de cada janela completa
    X: np.ndarray              # (K, n_features) float32
    passes: np.ndarray         # (K,) bool: o classificador roda (pose válida + punho)
    feature_names: Sequence[str]
    fingerprint: Dict[str, Any]

    def score(self, model: Any) -> ReplayResult:
        """Scores do LearnedShootingClassifier com `model`, sem replay."""
        return self.score_with(lambda ks: model.predict_proba(self.X[ks])[:, 1])

    def score_with(self, predict: Callable[[np.ndarray], np.ndarray]) -> ReplayResult:
        """Scores com um preditor qualquer: predict(linhas que passam nos guards) -> probabilidades."""
        scores = np.zeros(len(self.track_ids), dtype=np.float32)
        ks = np.flatnonzero(self.passes)
        if len(ks):
            scores[self.rows[ks]] = predict(ks)
        return ReplayResult(scores=scores, flags=np.zeros(len(scores), dtype=bool), evaluated=self.evaluated)

    def row_index(self) -> Dict[Tuple[int, int], int]:
        """(track_id, frame_id) -> linha de X."""
        return {(int(self.track_ids[i]), int(self.frame_ids[i])): k for k, i in enumerate(self.rows)}

    def save(self, path: Union[str, Path]) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        meta = {"game_id": self.game_id, "fps": self.fps, "feature_names": list(self.feature_names),
                "fingerprint": self.fingerprint}
        np.savez_compressed(path, meta=np.array(json.dumps(meta)), track_ids=self.track_ids,
                            frame_ids=self.frame_ids, evaluated=self.evaluated, rows=self.rows,
                            X=self.X, passes=self.passes)

    @classmethod
    def load(cls, path: Union[str, Path]) -> "GameFeatures":
        with np.load(Path(path), allow_pickle=False) as data:
            meta = json.loads(str(data["meta"]))
            return cls(game_id=meta["game_id"], fps=meta["fps"], feature_names=meta["feature_names"],
                       fingerprint=meta["fingerprint"],
                       **{k: data[k] for k in ("track_ids", "frame_ids", "evaluated", "rows", "X", "passes")})


def build_game_features(
    tracks: GameTracks,
    window_size: int = 30,
    min_crop_height_px: int = 64,
    on_frame: Optional[Callable[[int, int], None]] = None,
) -> GameFeatures:
    """Um replay do jogo, guardando as features de cada janela completa."""
    builder = WindowFeatureBuilder()
    guard = LearnedShootingClassifier(model=None, min_window_frames=window_size)
    rows, X, passes = [], [], []

    def on_window(i: int, window) -> None:
        features, prior = window
        if len(features) != window_size:
            return
        rows.append(i)
        X.append(builder.build(features, prior))
        passes.append(sum(f.valid for f in features) >= guard.min_valid_frames_in_window
                      and guard.passes_wrist_gate(features))

    replay = replay_game(
        tracks, ShootingStateManager(RuleBasedShootingClassifier(), window_size=window_size),
        min_crop_height_px=min_crop_height_px, on_frame=on_frame, on_window=on_window,
    )
    return GameFeatures(
        game_id=tracks.game_id, fps=tracks.fps,
        track_ids=tracks.track_ids.copy(), frame_ids=tracks.frame_ids.copy(), evaluated=replay.evaluated,
        rows=np.asarray(rows, dtype=np.int32),
        X=np.asarray(X, dtype=np.float32).reshape(-1, len(builder.feature_names)),
        passes=np.asarray(passes, dtype=bool),
        feature_names=list(builder.feature_names),
        fingerprint={},
    )


def _fingerprint(tracks_path: Path, window_size: int, min_crop_height_px: int) -> Dict[str, Any]:
    stat = tracks_path.stat()
    return {"version": CACHE_VERSION, "tracks_size": stat.st_size, "tracks_mtime": int(stat.st_mtime),
            "window_size": window_size, "min_crop_height_px": min_crop_height_px,
            "feature_names": list(WindowFeatureBuilder().feature_names)}


def features_path(layout: ShotDatasetLayout, game_id: str, window_size: int, min_crop_height_px: int) -> Path:
    return layout.root / "features" / f"{game_id}_w{window_size}_c{min_crop_height_px}.npz"


def load_game_features(
    layout: ShotDatasetLayout,
    game_id: str,
    window_size: int = 30,
    min_crop_height_px: int = 64,
    build: bool = True,
    on_frame: Optional[Callable[[int, int], None]] = None,
) -> GameFeatures:
    """Lê o cache do jogo; se faltar ou estiver velho (tracks ou features mudaram), refaz."""
    path = features_path(layout, game_id, window_size, min_crop_height_px)
    expected = _fingerprint(layout.tracks_path(game_id), window_size, min_crop_height_px)
    if path.exists():
        cached = GameFeatures.load(path)
        if cached.fingerprint == expected:
            return cached
    if not build:
        raise FileNotFoundError(f"cache de features ausente ou velho: {path}")
    features = build_game_features(GameTracks.load(layout.tracks_path(game_id)), window_size,
                                   min_crop_height_px, on_frame=on_frame)
    features.fingerprint = expected
    features.save(path)
    return features


def window_dataset_from_cache(
    features: Dict[str, GameFeatures],
    clips: Sequence[Clip],
    game_ids: Sequence[str],
    window_size: int,
    jitter_frames: int = 3,
    negative_stride: int = 3,
    only_scored: bool = False,
) -> WindowDataset:
    """O mesmo WindowDataset de build_window_dataset (mesma ordem), lido do cache.

    only_scored: só as janelas que o classificador pontua de fato (pose
    válida + filtro do punho). As outras recebem score 0 na inferência sem
    passar pelo modelo, então treinar com elas é ruído.
    """
    labeled = labeled_window_rows(features, clips, game_ids, window_size, jitter_frames, negative_stride,
                                  only_scored)
    names = list(WindowFeatureBuilder().feature_names)
    rows = [features[g].X[labeled.rows[labeled.groups == g]] for g in game_ids if (labeled.groups == g).any()]
    return WindowDataset(
        X=np.concatenate(rows).astype(np.float32) if rows else np.zeros((0, len(names)), np.float32),
        y=labeled.y,
        groups=labeled.groups,
        clip_ids=labeled.clip_ids,
        feature_names=names,
        dropped_clips=labeled.dropped_clips,
    )


@dataclass
class LabeledRows:
    """Janelas rotuladas como linhas do cache (servem ao GBM e ao modelo temporal)."""
    rows: np.ndarray        # (M,) linha do cache do jogo
    y: np.ndarray           # (M,) 1 = arremesso
    groups: np.ndarray      # (M,) game_id
    clip_ids: List[str]
    dropped_clips: List[str]


def labeled_window_rows(
    features: Dict[str, GameFeatures],
    clips: Sequence[Clip],
    game_ids: Sequence[str],
    window_size: int,
    jitter_frames: int = 3,
    negative_stride: int = 3,
    only_scored: bool = False,
) -> LabeledRows:
    """As janelas de build_window_dataset (mesma ordem), como linhas do cache de cada jogo."""
    rows, labels, groups, clip_ids, dropped = [], [], [], [], []
    for game_id in game_ids:
        game_clips = [c for c in clips if c.game_id == game_id and c.label in (LABEL_SHOT, *NEGATIVE_LABELS)]
        if not game_clips:
            continue
        gf = features[game_id]
        index = gf.row_index()
        releases = [(c.track_id, c.center_frame) for c in game_clips if c.label == LABEL_SHOT]
        for clip in game_clips:
            ks = [index.get((clip.track_id, end))
                  for end in _window_ends(clip, releases, window_size, jitter_frames, negative_stride)]
            ks = [k for k in ks if k is not None and (gf.passes[k] or not only_scored)]
            if not ks:
                dropped.append(clip.clip_id)
                continue
            rows += ks
            labels += [int(clip.label == LABEL_SHOT)] * len(ks)
            groups += [game_id] * len(ks)
            clip_ids += [clip.clip_id] * len(ks)
    return LabeledRows(rows=np.asarray(rows, dtype=np.int64), y=np.asarray(labels, dtype=np.int32),
                       groups=np.asarray(groups), clip_ids=clip_ids, dropped_clips=dropped)
