"""Resultado do arremesso (acerto/erro) pelo movimento da rede (regra do Pedro).

A outra abordagem, pela bola em relação ao aro, está em outcome.py.

O detector quase não acha o aro nem a bola perto dele, e o ball-in-basket
nunca passa de 0,22 de confiança (ver docs/shooting_model.md). A câmera é
parada e o aro está marcado à mão (rims.json), então a regra olha os pixels:
quando a bola entra, a rede logo abaixo do aro balança.

Por clipe, do release até release + window_s, mede a diferença média entre
frames consecutivos numa caixa sobre a rede e numa caixa de controle ao lado
do aro (mesma altura, sem rede), que capta movimento de câmera, luz e
jogadores passando. As features vão para data/shooting/outcome_features.csv,
para quem não tem os vídeos ainda conseguir treinar e avaliar.
"""

import csv
import cv2
import numpy as np

from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union

from .clips import LABEL_SHOT, OUTCOME_MAKE, OUTCOME_MISS, Clip
from .rims import RimPosition


@dataclass(frozen=True)
class NetMotionConfig:
    """Caixas em larguras de aro, a partir do centro do aro; y cresce para baixo."""
    window_s: float = 3.0
    net_half_width: float = 0.5
    net_top: float = 0.2
    net_bottom: float = 1.3
    control_left: float = 1.0      # caixa de controle à direita do aro, longe da rede
    control_right: float = 2.0
    smooth_frames: int = 5         # média móvel antes do pico: um frame ruidoso não vira acerto
    active_level: float = 12.0     # diferença média (0-255) que conta como "rede mexendo"


@dataclass
class OutcomeFeatures:
    clip_id: str
    game_id: str
    center_frame: int      # release usado no cálculo; se o clipe mudar, a feature fica velha
    n_frames: int          # frames lidos na janela (menos que o esperado = vídeo acabou)
    net_peak: float        # pico da média móvel do movimento na rede
    net_active: int        # frames com movimento na rede acima de active_level
    control_peak: float    # pico da média móvel na caixa de controle
    peak_offset: int       # frames entre o release e o pico da rede


def _box(rim: RimPosition, x0: float, x1: float, y0: float, y1: float,
         shape: Tuple[int, int]) -> Tuple[slice, slice]:
    height, width = shape
    ys = slice(max(int(rim.y + y0 * rim.width), 0), min(int(rim.y + y1 * rim.width), height))
    xs = slice(max(int(rim.x + x0 * rim.width), 0), min(int(rim.x + x1 * rim.width), width))
    return ys, xs


def net_motion_profile(frames: Iterable[np.ndarray], rim: RimPosition,
                       config: NetMotionConfig = NetMotionConfig()) -> Tuple[np.ndarray, np.ndarray]:
    """Movimento por frame (diferença absoluta média, 0-255) na rede e na caixa de controle."""
    net_box = control_box = None
    previous = None
    net, control = [], []
    for frame in frames:
        gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (3, 3), 0).astype(np.int16)
        if net_box is None:
            c = config
            net_box = _box(rim, -c.net_half_width, c.net_half_width, c.net_top, c.net_bottom, gray.shape)
            control_box = _box(rim, c.control_left, c.control_right, c.net_top, c.net_bottom, gray.shape)
        if previous is not None:
            diff = np.abs(gray - previous)
            net.append(diff[net_box].mean() if diff[net_box].size else 0.0)
            control.append(diff[control_box].mean() if diff[control_box].size else 0.0)
        previous = gray
    return np.asarray(net, dtype=np.float32), np.asarray(control, dtype=np.float32)


def summarize_profile(clip: Clip, net: np.ndarray, control: np.ndarray, n_frames: int,
                      config: NetMotionConfig = NetMotionConfig()) -> OutcomeFeatures:
    k = config.smooth_frames
    smooth = lambda x: np.convolve(x, np.ones(k) / k, "valid") if len(x) >= k else x
    net_s, control_s = smooth(net), smooth(control)
    peak = int(np.argmax(net_s)) if len(net_s) else 0
    return OutcomeFeatures(
        clip_id=clip.clip_id, game_id=clip.game_id, center_frame=clip.center_frame, n_frames=n_frames,
        net_peak=round(float(net_s.max()), 3) if len(net_s) else 0.0,
        net_active=int((net > config.active_level).sum()),
        control_peak=round(float(control_s.max()), 3) if len(control_s) else 0.0,
        peak_offset=peak + 1,   # diff i compara os frames i e i+1 da janela
    )


def compute_outcome_features(video_path: Union[str, Path], clip: Clip, rim: RimPosition, fps: float,
                             config: NetMotionConfig = NetMotionConfig()) -> OutcomeFeatures:
    """Lê a janela release .. release + window_s do vídeo e resume o movimento da rede."""
    n_wanted = int(round(config.window_s * fps)) + 1
    cap = cv2.VideoCapture(str(video_path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, clip.center_frame)
    frames = []
    while len(frames) < n_wanted:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    net, control = net_motion_profile(frames, rim, config)
    return summarize_profile(clip, net, control, len(frames), config)


# ----- CSV -----

FEATURE_COLUMNS = [f.name for f in fields(OutcomeFeatures)]


def load_outcome_features(path: Union[str, Path]) -> Dict[str, OutcomeFeatures]:
    path = Path(path)
    if not path.exists():
        return {}
    types = {f.name: f.type for f in fields(OutcomeFeatures)}
    with path.open(newline="", encoding="utf-8") as fh:
        return {row["clip_id"]: OutcomeFeatures(**{k: types[k](v) for k, v in row.items() if k in types})
                for row in csv.DictReader(fh)}


def save_outcome_features(path: Union[str, Path], features: Dict[str, OutcomeFeatures]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=FEATURE_COLUMNS)
        writer.writeheader()
        for key in sorted(features):
            writer.writerow(asdict(features[key]))
    tmp.replace(path)


# ----- regra e métricas -----

def rule_predicts_make(features: OutcomeFeatures, threshold: float) -> bool:
    return features.net_peak >= threshold


def best_threshold(peaks: Sequence[float], makes: Sequence[bool]) -> Tuple[float, float]:
    """Limiar de net_peak com a maior acurácia balanceada; empate fica com o menor limiar."""
    peaks, makes = np.asarray(peaks, dtype=float), np.asarray(makes, dtype=bool)
    if makes.all() or not makes.any():
        raise ValueError("Precisa de acertos e erros para escolher o limiar.")
    best = (-1.0, 0.0)
    for t in np.unique(peaks):
        pred = peaks >= t
        score = (pred[makes].mean() + (~pred[~makes]).mean()) / 2
        if score > best[0]:
            best = (float(score), float(t))
    return best[1], best[0]


@dataclass
class OutcomeMetrics:
    tp: int
    fp: int
    fn: int
    tn: int

    @classmethod
    def from_predictions(cls, makes: Sequence[bool], preds: Sequence[bool]) -> "OutcomeMetrics":
        y, p = np.asarray(makes, dtype=bool), np.asarray(preds, dtype=bool)
        return cls(int((p & y).sum()), int((p & ~y).sum()), int((~p & y).sum()), int((~p & ~y).sum()))

    @property
    def n(self) -> int:
        return self.tp + self.fp + self.fn + self.tn

    @property
    def accuracy(self) -> float:
        return (self.tp + self.tn) / self.n if self.n else 0.0

    @property
    def f1_make(self) -> float:
        denom = 2 * self.tp + self.fp + self.fn
        return 2 * self.tp / denom if denom else 0.0

    @property
    def fg_real(self) -> float:
        return (self.tp + self.fn) / self.n if self.n else 0.0

    @property
    def fg_pred(self) -> float:
        return (self.tp + self.fp) / self.n if self.n else 0.0


def labeled_pairs(clips: Sequence[Clip], features: Dict[str, OutcomeFeatures],
                  games: Optional[Iterable[str]] = None) -> Tuple[List[Clip], List[OutcomeFeatures], List[str]]:
    """Clipes shot com make/miss e feature atual; devolve também os ids sem feature ou com feature velha."""
    games = None if games is None else set(games)
    pairs, missing = [], []
    for clip in clips:
        if clip.label != LABEL_SHOT or clip.outcome not in (OUTCOME_MAKE, OUTCOME_MISS):
            continue
        if games is not None and clip.game_id not in games:
            continue
        feat = features.get(clip.clip_id)
        if feat is None or feat.center_frame != clip.center_frame:
            missing.append(clip.clip_id)
            continue
        pairs.append((clip, feat))
    return [c for c, _ in pairs], [f for _, f in pairs], missing
