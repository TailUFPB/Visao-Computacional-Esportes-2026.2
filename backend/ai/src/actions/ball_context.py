"""Contexto da bola por observação de jogador (canais extras do modelo temporal).

No release a bola sai das mãos subindo. O detector só registra a bola com
confiança >= 0,5 (em 360p ela tem ~12 px), então ela falta na maior parte
dos frames; ainda assim aparece perto de ~80% dos arremessos rotulados.
Por isso cada frame leva `ball_seen` e, quando a bola falta, o resto é 0.
"""

import warnings

import numpy as np

from typing import List, Sequence

from ..core.coco_skeleton import L_WRIST, R_WRIST
from ..detectors.players.classes import BALL, PLAYER_IN_POSSESSION

BALL_CHANNELS: List[str] = ["ball_seen", "ball_dx", "ball_dy", "ball_wrist", "ball_in_box", "possession"]
N_BALL_CHANNELS = len(BALL_CHANNELS)
_CLIP = 4.0     # posição/distância em alturas de box


def ball_channels(frame_ids: np.ndarray, boxes: np.ndarray, confidences: np.ndarray, class_ids: np.ndarray,
                  keypoints: np.ndarray) -> np.ndarray:
    """(N,) observações de um jogo -> (N, N_BALL_CHANNELS) float32, sem NaN.

    A bola do frame é a detecção de classe `ball` de maior confiança. Posições relativas ao
    box do jogador, em alturas de box: dx > 0 à direita, dy > 0 acima do centro.
    """
    n = len(frame_ids)
    out = np.zeros((n, N_BALL_CHANNELS), dtype=np.float32)
    out[:, 5] = class_ids == PLAYER_IN_POSSESSION

    is_ball = class_ids == BALL
    if not is_ball.any():
        return out
    ball_idx = np.flatnonzero(is_ball)
    ball_idx = ball_idx[np.argsort(confidences[ball_idx], kind="stable")]   # maior confiança por último
    centers = np.stack([(boxes[ball_idx, 0] + boxes[ball_idx, 2]) / 2,
                        (boxes[ball_idx, 1] + boxes[ball_idx, 3]) / 2], axis=1)
    ball_at = dict(zip(frame_ids[ball_idx].tolist(), centers))   # por frame: a de maior confiança fica

    seen = np.array([f in ball_at for f in frame_ids.tolist()]) & ~is_ball
    idx = np.flatnonzero(seen)
    if not len(idx):
        return out
    ball = np.stack([ball_at[int(f)] for f in frame_ids[idx]])
    box = boxes[idx]
    h = np.maximum(box[:, 3] - box[:, 1], 1.0)
    cx, cy = (box[:, 0] + box[:, 2]) / 2, (box[:, 1] + box[:, 3]) / 2
    out[idx, 0] = 1.0
    out[idx, 1] = np.clip((ball[:, 0] - cx) / h, -_CLIP, _CLIP)
    out[idx, 2] = np.clip((cy - ball[:, 1]) / h, -_CLIP, _CLIP)
    wrists = keypoints[idx][:, [L_WRIST, R_WRIST], :2]                    # (n, 2, 2)
    dist = np.linalg.norm(wrists - ball[:, None, :], axis=2) / h[:, None]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)      # jogador sem punho visível: NaN
        nearest = np.nanmin(dist, axis=1)
    out[idx, 3] = np.where(np.isfinite(nearest), np.clip(nearest, 0, _CLIP), _CLIP)
    pad = 0.25 * h
    out[idx, 4] = ((ball[:, 0] >= box[:, 0] - pad) & (ball[:, 0] <= box[:, 2] + pad)
                   & (ball[:, 1] >= box[:, 1] - pad) & (ball[:, 1] <= box[:, 3] + pad))
    return out


def ball_window_stats(extra: np.ndarray, recent: int = 15) -> np.ndarray:
    """(n, T, N_BALL_CHANNELS) -> (n, 2 * N_BALL_CHANNELS + 1): máximo na janela e nos últimos
    `recent` frames, mais o menor ball_wrist com a bola vista (para o GBM)."""
    seen = extra[..., 0] > 0
    wrist = np.where(seen, extra[..., 3], _CLIP).min(axis=1, keepdims=True)
    return np.concatenate([extra.max(axis=1), extra[:, -recent:].max(axis=1), wrist], axis=1).astype(np.float32)
