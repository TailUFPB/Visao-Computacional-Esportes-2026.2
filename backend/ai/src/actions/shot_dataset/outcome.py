"""Acerto/erro do arremesso a partir da bola em relação ao aro (janela pós-release).

Entradas: o cache de bola com limiar baixo (ball.py), a posição do aro do
jogo (rims.py) e o release do clipe. Tudo é medido em coordenadas do aro:
dx e dy em "larguras de aro", com dy positivo para baixo.

A escala é fixa por altura de frame (RIM_WIDTH_FRAC), não a largura
marcada à mão em rims.json: essa varia de 13 a 20 px para o mesmo aro.

Dois baselines por regra e um vetor de features para o GBM:
- ball_in_basket_rule: a regra da issue (ball-in-basket perto do aro);
- trajectory_rule: a bola aparece acima do aro e, logo depois, abaixo dele
  dentro da largura do aro;
- outcome_features: estatísticas da janela para o HistGradientBoosting.
"""

import numpy as np

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

from sklearn.ensemble import HistGradientBoostingClassifier

from ...detectors.players.classes import BALL, BALL_IN_BASKET, RIM
from .ball import BallDetections, shot_window
from .clips import LABEL_SHOT, OUTCOME_MAKE, OUTCOME_MISS, Clip, same_shot_twins
from .rims import RimPosition

RIM_WIDTH_FRAC = 1 / 18    # largura do aro / altura do frame (20 px no 360p da LPB)
NEAR_RIM = 2.0             # "perto do aro": até 2 larguras do centro
STATIC_RADIUS = 0.3        # larguras de aro
STATIC_MIN_S = 1 / 3       # bola "parada" por mais que isso na janela é detecção falsa do cenário


@dataclass
class BallTrack:
    """Melhor detecção de bola por frame na janela, em coordenadas do aro."""
    frames: np.ndarray       # (T,) frames da janela, em ordem
    has_ball: np.ndarray     # (T,) bool
    dx: np.ndarray           # (T,) larguras de aro; NaN sem bola
    dy: np.ndarray           # (T,) positivo = abaixo do aro
    conf: np.ndarray         # (T,) confiança da bola (0 sem bola)
    basket_conf: np.ndarray  # (T,) maior ball-in-basket perto do aro (0 se nenhum)
    rim_conf: np.ndarray     # (T,) maior rim perto do aro marcado (0 se nenhum)
    release_index: int       # índice do release em frames
    fps: float


def ball_track(
    clip: Clip, cache: BallDetections, rim: RimPosition, frame_height: int, fps: float,
    min_conf: float = 0.05,
) -> BallTrack:
    window = shot_window(clip, fps)
    frames = np.arange(window.start, window.stop, dtype=np.int32)
    scale = RIM_WIDTH_FRAC * frame_height
    t = len(frames)
    dx, dy, conf = np.full(t, np.nan), np.full(t, np.nan), np.zeros(t)
    basket, rim_conf = np.zeros(t), np.zeros(t)

    idx = cache.in_window(int(frames[0]), int(frames[-1]))
    boxes = cache.boxes[idx]
    cx, cy = (boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2
    rx, ry = (cx - rim.x) / scale, (cy - rim.y) / scale
    near = np.hypot(rx, ry) <= NEAR_RIM
    static = _static_detections(cache.frame_ids[idx], cache.class_ids[idx], rx, ry, fps)
    for j, i in enumerate(idx):
        k = int(cache.frame_ids[i]) - int(frames[0])
        c, cls = float(cache.confidences[i]), int(cache.class_ids[i])
        if cls == BALL and c >= min_conf and c > conf[k] and not static[j]:
            dx[k], dy[k], conf[k] = rx[j], ry[j], c
        elif cls == BALL_IN_BASKET and near[j]:
            basket[k] = max(basket[k], c)
        elif cls == RIM and near[j]:
            rim_conf[k] = max(rim_conf[k], c)
    return BallTrack(frames, conf > 0, dx, dy, conf, basket, rim_conf,
                     int(clip.center_frame - frames[0]), fps)


def _static_detections(frame_ids: np.ndarray, class_ids: np.ndarray, x: np.ndarray, y: np.ndarray,
                       fps: float) -> np.ndarray:
    """Bolas que aparecem no mesmo lugar (±STATIC_RADIUS) em muitos frames da janela.

    O detector com limiar baixo acha "bolas" fixas no cenário, inclusive
    logo abaixo do aro (rede): a bola de verdade passa por um ponto em
    poucos frames.
    """
    static = np.zeros(len(frame_ids), bool)
    ball = np.flatnonzero(class_ids == BALL)
    if not len(ball):
        return static
    px, py, pf = x[ball], y[ball], frame_ids[ball]
    min_frames = int(round(STATIC_MIN_S * fps))
    for j, (bx, by) in enumerate(zip(px, py)):
        close = np.hypot(px - bx, py - by) <= STATIC_RADIUS
        static[ball[j]] = len(np.unique(pf[close])) >= min_frames
    return static


# ----- baselines por regra -----

def ball_in_basket_rule(track: BallTrack, threshold: float) -> bool:
    """Regra da issue: ball-in-basket (conf >= threshold) perto do aro depois do release."""
    return bool((track.basket_conf[track.release_index:] >= threshold).any())


@dataclass(frozen=True)
class TrajectoryRule:
    min_conf: float = 0.1     # confiança mínima da bola
    half_width: float = 0.8   # |dx| máximo abaixo do aro (larguras)
    max_gap_s: float = 0.5    # tempo máximo entre "acima" e "abaixo"


def passes_through(track: BallTrack, rule: TrajectoryRule) -> bool:
    """A bola aparece acima do aro e, até max_gap_s depois, abaixo dele dentro da largura."""
    ok = track.conf >= rule.min_conf
    ok[:track.release_index] = False
    above = ok & (track.dy < -0.3) & (track.dy > -4.0) & (np.abs(track.dx) <= 2.0)
    below = ok & (track.dy > 0.3) & (track.dy < 3.0) & (np.abs(track.dx) <= rule.half_width)
    gap = int(round(rule.max_gap_s * track.fps))
    above_idx, below_idx = np.flatnonzero(above), np.flatnonzero(below)
    return any(((below_idx > a) & (below_idx <= a + gap)).any() for a in above_idx)


# ----- features do GBM -----

OUTCOME_FEATURE_NAMES = [
    "ball_frac",            # fração de frames pós-release com bola
    "near_frac",            # fração com bola a até 2 larguras do aro
    "near_frames",          # frames com bola a até 1 largura
    "min_dist",             # menor distância bola-aro (larguras, limitada a 20)
    "t_closest_s",          # tempo do release até a menor distância
    "passes_through",       # regra da trajetória (parâmetros padrão)
    "below_inside",         # frames abaixo do aro dentro da largura
    "above_near",           # frames acima do aro, perto
    "after_abs_dx",         # |dx| médio da bola no 0,5 s depois da menor distância
    "after_dy",             # dy médio nesse trecho (cai pela cesta ou sobe/quica)
    "basket_max",           # maior ball-in-basket perto do aro
    "basket_frames",        # frames com ball-in-basket >= 0,1 perto do aro
    "rim_max",              # maior rim perto do aro marcado (visibilidade)
    "rim_frac",             # fração de frames com rim >= 0,1
    "ball_conf_near",       # maior confiança da bola perto do aro
]


def outcome_features(track: BallTrack) -> np.ndarray:
    r = track.release_index
    ball = track.has_ball[r:] & (track.conf[r:] >= 0.1)
    dx, dy, conf = track.dx[r:], track.dy[r:], track.conf[r:]
    dist = np.where(ball, np.hypot(dx, dy), np.inf)
    n = max(len(dist), 1)
    near = dist <= NEAR_RIM
    closest = int(np.argmin(dist)) if np.isfinite(dist).any() else -1
    after = slice(closest, closest + int(round(0.5 * track.fps))) if closest >= 0 else slice(0, 0)
    after_ok = ball[after]
    return np.array([
        ball.mean() if len(ball) else 0.0,
        near.sum() / n,
        float((dist <= 1.0).sum()),
        float(min(dist.min(), 20.0)) if len(dist) else 20.0,
        closest / track.fps if closest >= 0 else -1.0,
        float(passes_through(track, TrajectoryRule())),
        float((ball & (dy > 0.3) & (dy < 3.0) & (np.abs(dx) <= 0.8)).sum()),
        float((ball & (dy < -0.3) & (dy > -4.0) & (np.abs(dx) <= 2.0)).sum()),
        float(np.nanmean(np.abs(dx[after][after_ok]))) if after_ok.any() else -1.0,
        float(np.nanmean(dy[after][after_ok])) if after_ok.any() else -10.0,
        float(track.basket_conf[r:].max(initial=0.0)),
        float((track.basket_conf[r:] >= 0.1).sum()),
        float(track.rim_conf.max(initial=0.0)),
        float((track.rim_conf >= 0.1).mean()),
        float(conf[near].max(initial=0.0)),
    ], dtype=np.float64)


# Com class_weight="balanced", 0,5 é o ponto natural; escolher o limiar em ~100
# arremessos de treino ficou instável (o F1 empurrava para ~0,1 e tudo virava acerto).
OUTCOME_THRESHOLD = 0.5


def make_outcome_gbm(seed: int = 0) -> HistGradientBoostingClassifier:
    """GBM raso para ~100 arremessos: profundidade 2 (AUC fora da amostra no treino 0,77 contra 0,71
    do GBM do modelo de arremesso, com folhas maiores)."""
    return HistGradientBoostingClassifier(
        max_iter=100, learning_rate=0.05, max_depth=2, min_samples_leaf=8,
        l2_regularization=1.0, class_weight="balanced", random_state=seed,
    )


# ----- conjunto de avaliação -----

def outcome_clips(clips: Sequence[Clip], games: Sequence[str]) -> List[Clip]:
    """Arremessos com make/miss nos jogos pedidos, um por arremesso (sem os gêmeos de troca de ID)."""
    twins = same_shot_twins(clips)
    kept: List[Clip] = []
    seen = set()
    for clip in sorted(clips, key=lambda c: (c.game_id, c.center_frame, c.track_id)):
        if clip.game_id not in games or clip.label != LABEL_SHOT:
            continue
        if clip.outcome not in (OUTCOME_MAKE, OUTCOME_MISS) or clip.clip_id in seen:
            continue
        seen.update(twins.get(clip.clip_id, []))
        kept.append(clip)
    return kept


def classification_report(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Acurácia, precisão/recall/F1 de make e a matriz de confusão [[TN, FP], [FN, TP]]."""
    y_true, y_pred = np.asarray(y_true, bool), np.asarray(y_pred, bool)
    tp = int((y_true & y_pred).sum()); fp = int((~y_true & y_pred).sum())
    fn = int((y_true & ~y_pred).sum()); tn = int((~y_true & ~y_pred).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "n": int(len(y_true)), "accuracy": round((tp + tn) / max(len(y_true), 1), 4),
        "precision_make": round(precision, 4), "recall_make": round(recall, 4), "f1_make": round(f1, 4),
        "confusion": [[tn, fp], [fn, tp]],
    }


def fg_by_game(clips: Sequence[Clip], y_pred: np.ndarray) -> Dict[str, Tuple[float, float, int]]:
    """jogo -> (FG% real, FG% previsto, arremessos)."""
    out: Dict[str, Tuple[float, float, int]] = {}
    pred = np.asarray(y_pred, bool)
    for game in sorted({c.game_id for c in clips}):
        idx = [i for i, c in enumerate(clips) if c.game_id == game]
        real = np.mean([clips[i].outcome == OUTCOME_MAKE for i in idx])
        out[game] = (round(float(real), 3), round(float(pred[idx].mean()), 3), len(idx))
    return out


def best_by(results: List[Tuple[object, Dict[str, float]]], key: str = "accuracy") -> Tuple[object, Dict[str, float]]:
    """Melhor parâmetro por key (desempate: F1 de make)."""
    return max(results, key=lambda r: (r[1][key], r[1]["f1_make"]))


def labels(clips: Sequence[Clip]) -> np.ndarray:
    return np.array([c.outcome == OUTCOME_MAKE for c in clips])


