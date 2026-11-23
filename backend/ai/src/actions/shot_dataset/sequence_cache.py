"""Cache das janelas como sequência (modelo temporal): um replay por jogo.

Guarda a pose de cada observação avaliada uma vez só e, para cada janela
completa, os índices das suas observações (as janelas se sobrepõem em 29
de 30 frames). As linhas seguem a mesma ordem do GameFeatures (rows), então
rótulos, filtro do punho e avaliação por evento são compartilhados.

Equivalência com a inferência: tests/test_feature_cache.py.
"""

import json
import numpy as np

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Sequence, Union

from ..rule_based_shooting_classifier import RuleBasedShootingClassifier
from ..shooting_state_manager import ShootingStateManager
from ..temporal_features import CHANNELS, frame_arrays, window_tensor_from_arrays
from .feature_cache import CACHE_VERSION
from .layout import ShotDatasetLayout
from .replay import replay_game
from .tracks import GameTracks


@dataclass
class GameSequences:
    game_id: str
    rows: np.ndarray        # (K,) índice da observação de cada janela completa (= GameFeatures.rows)
    windows: np.ndarray     # (K, T) índices em kpts/derived/valid/prior
    kpts: np.ndarray        # (M, 17, 3) pose de cada observação avaliada
    derived: np.ndarray     # (M, N_DERIVED)
    valid: np.ndarray       # (M,) bool
    prior: np.ndarray       # (M,) bool: classe de arremesso no detector
    fingerprint: Dict[str, Any]
    extra: Optional[np.ndarray] = field(default=None, repr=False)   # (M, E) canais extras por slot (não salvos)

    def tensors(self, ks: Sequence[int]) -> np.ndarray:
        """Janelas `ks` (linhas) -> (len(ks), T, C [+ E]) float32."""
        n_extra = 0 if self.extra is None else self.extra.shape[1]
        out = np.zeros((len(ks), self.windows.shape[1], len(CHANNELS) + n_extra), dtype=np.float32)
        for j, k in enumerate(ks):
            w = self.windows[k]
            out[j, :, :len(CHANNELS)] = window_tensor_from_arrays(self.kpts[w], self.derived[w], self.valid[w],
                                                                  self.prior[w])
            if n_extra:
                out[j, :, len(CHANNELS):] = self.extra[w]
        return out

    def save(self, path: Union[str, Path]) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        meta = {"game_id": self.game_id, "fingerprint": self.fingerprint}
        np.savez_compressed(path, meta=np.array(json.dumps(meta)), rows=self.rows, windows=self.windows,
                            kpts=self.kpts, derived=self.derived, valid=self.valid, prior=self.prior)

    @classmethod
    def load(cls, path: Union[str, Path]) -> "GameSequences":
        with np.load(Path(path), allow_pickle=False) as data:
            meta = json.loads(str(data["meta"]))
            return cls(game_id=meta["game_id"], fingerprint=meta["fingerprint"],
                       **{k: data[k] for k in ("rows", "windows", "kpts", "derived", "valid", "prior")})


def slot_observations(frame_ids: np.ndarray, evaluated: np.ndarray) -> np.ndarray:
    """Índice da observação (linha do GameTracks) de cada slot do GameSequences.

    Os slots são gravados na ordem do replay: frames em ordem e, dentro do
    frame, a ordem do cache (indices_by_frame); só observações avaliadas.
    `evaluated` vem do GameFeatures do mesmo jogo.
    """
    order = np.argsort(frame_ids, kind="stable")
    return order[evaluated[order]]


def build_game_sequences(
    tracks: GameTracks,
    window_size: int = 30,
    min_crop_height_px: int = 64,
    on_frame: Optional[Callable[[int, int], None]] = None,
) -> GameSequences:
    """Um replay do jogo, guardando a pose por observação e os índices de cada janela completa."""
    slot_of: Dict[int, int] = {}       # id(PoseFeatures) -> slot (o objeto vive enquanto está na janela)
    kpts, derived, valid, prior, rows, windows = [], [], [], [], [], []

    def on_window(i: int, window) -> None:
        features, priors = window
        current = features[-1]
        slot_of[id(current)] = len(kpts)
        k, d, v = frame_arrays(current)
        kpts.append(k)
        derived.append(d)
        valid.append(v)
        prior.append(bool(priors[-1]))
        if len(features) == window_size:
            rows.append(i)
            windows.append([slot_of[id(f)] for f in features])

    replay_game(
        tracks, ShootingStateManager(RuleBasedShootingClassifier(), window_size=window_size),
        min_crop_height_px=min_crop_height_px, on_frame=on_frame, on_window=on_window,
    )
    return GameSequences(
        game_id=tracks.game_id,
        rows=np.asarray(rows, dtype=np.int32),
        windows=np.asarray(windows, dtype=np.int32).reshape(-1, window_size),
        kpts=np.asarray(kpts, dtype=np.float32).reshape(-1, 17, 3),
        derived=np.asarray(derived, dtype=np.float32).reshape(len(derived), -1),
        valid=np.asarray(valid, dtype=bool),
        prior=np.asarray(prior, dtype=bool),
        fingerprint={},
    )


def _fingerprint(tracks_path: Path, window_size: int, min_crop_height_px: int) -> Dict[str, Any]:
    stat = tracks_path.stat()
    return {"version": CACHE_VERSION, "tracks_size": stat.st_size, "tracks_mtime": int(stat.st_mtime),
            "window_size": window_size, "min_crop_height_px": min_crop_height_px, "channels": list(CHANNELS)}


def sequences_path(layout: ShotDatasetLayout, game_id: str, window_size: int, min_crop_height_px: int) -> Path:
    return layout.root / "sequences" / f"{game_id}_w{window_size}_c{min_crop_height_px}.npz"


def load_game_sequences(
    layout: ShotDatasetLayout,
    game_id: str,
    window_size: int = 30,
    min_crop_height_px: int = 64,
    build: bool = True,
    on_frame: Optional[Callable[[int, int], None]] = None,
) -> GameSequences:
    """Lê o cache do jogo; se faltar ou estiver velho, refaz (um replay)."""
    path = sequences_path(layout, game_id, window_size, min_crop_height_px)
    expected = _fingerprint(layout.tracks_path(game_id), window_size, min_crop_height_px)
    if path.exists():
        cached = GameSequences.load(path)
        if cached.fingerprint == expected:
            return cached
    if not build:
        raise FileNotFoundError(f"cache de sequências ausente ou velho: {path}")
    sequences = build_game_sequences(GameTracks.load(layout.tracks_path(game_id)), window_size,
                                     min_crop_height_px, on_frame=on_frame)
    sequences.fingerprint = expected
    sequences.save(path)
    return sequences
