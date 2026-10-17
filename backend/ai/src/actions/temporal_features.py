"""Janela de pose como sequência (T, C) para o modelo temporal.

O WindowFeatureBuilder resume a janela em 36 estatísticas. Aqui a janela
fica inteira, frame a frame: a pose normalizada pelo torso, as grandezas
derivadas e o deslocamento do corpo na janela (o salto). A mesma função
serve ao cache de treino (window_tensor_from_arrays) e à inferência
(window_tensor), então os dois veem exatamente a mesma entrada.
"""

import warnings

import numpy as np

from typing import List, Sequence

from ..core.coco_skeleton import (
    NOSE, L_SHOULDER, R_SHOULDER, L_ELBOW, R_ELBOW, L_WRIST, R_WRIST,
    L_HIP, R_HIP, L_KNEE, R_KNEE, L_ANKLE, R_ANKLE,
)
from .pose_features import PoseFeatures

BODY = [NOSE, L_SHOULDER, R_SHOULDER, L_ELBOW, R_ELBOW, L_WRIST, R_WRIST,
        L_HIP, R_HIP, L_KNEE, R_KNEE, L_ANKLE, R_ANKLE]
DERIVED = ["wrist_rel_l", "wrist_rel_r", "elbow_l", "elbow_r", "knee_l", "knee_r", "above_nose"]
N_DERIVED = len(DERIVED)

CHANNELS: List[str] = (
    ["valid", "prior", "body_rise", "body_dx"]
    + [f"kp{k}_{a}" for k in BODY for a in ("x", "y")]
    + [f"kp{k}_conf" for k in BODY]
    + DERIVED
)
N_CHANNELS = len(CHANNELS)


def frame_arrays(f: PoseFeatures):
    """(keypoints (17, 3), derivados (N_DERIVED,), válido) de um frame, NaN quando ausente."""
    kpts = f.keypoints if (f.valid and f.keypoints is not None) else np.full((17, 3), np.nan, np.float32)
    derived = np.array([f.wrist_rel_height_left, f.wrist_rel_height_right,
                        f.elbow_angle_left / 180.0, f.elbow_angle_right / 180.0,
                        f.knee_angle_left / 180.0, f.knee_angle_right / 180.0,
                        float(f.wrist_above_nose)], dtype=np.float32)
    return np.asarray(kpts, dtype=np.float32), derived, bool(f.valid)


def window_tensor_from_arrays(kpts: np.ndarray, derived: np.ndarray, valid: np.ndarray,
                              prior: np.ndarray) -> np.ndarray:
    """(T, 17, 3), (T, N_DERIVED), (T,), (T,) -> (T, N_CHANNELS) float32, sem NaN.

    Keypoints relativos ao meio dos ombros do próprio frame, em alturas de
    torso; body_rise/body_dx = deslocamento do meio dos ombros em relação à
    mediana da janela (o salto e a corrida), na escala do torso da janela.
    """
    kpts = np.asarray(kpts, dtype=np.float32)
    valid = np.asarray(valid, dtype=bool)
    t = len(valid)
    shoulders = kpts[:, [L_SHOULDER, R_SHOULDER], :2].mean(axis=1)                 # (T, 2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)       # frame sem quadril: NaN
        hips_y = np.nanmean(kpts[:, [L_HIP, R_HIP], 1], axis=1)
    torso = np.abs(hips_y - shoulders[:, 1])
    torso = np.where(valid & (torso >= 1.0), torso, np.nan)

    out = np.zeros((t, N_CHANNELS), dtype=np.float32)
    out[:, 0] = valid
    out[:, 1] = np.asarray(prior, dtype=np.float32)
    if valid.any() and np.isfinite(torso).any():
        torso_med = float(np.nanmedian(torso))
        center = np.nanmedian(shoulders[valid], axis=0)
        out[:, 2] = (center[1] - shoulders[:, 1]) / torso_med       # >0 = subiu
        out[:, 3] = (shoulders[:, 0] - center[0]) / torso_med
        rel = (kpts[:, BODY, :2] - shoulders[:, None, :]) / torso[:, None, None]   # (T, 13, 2)
        rel[..., 1] *= -1.0                                           # >0 = acima dos ombros
        out[:, 4:4 + 2 * len(BODY)] = rel.reshape(t, -1)
    conf_start = 4 + 2 * len(BODY)
    out[:, conf_start:conf_start + len(BODY)] = np.where(valid[:, None], kpts[:, BODY, 2], 0.0)
    out[:, conf_start + len(BODY):] = np.asarray(derived, dtype=np.float32)
    out[~valid] = np.where(np.arange(N_CHANNELS) == 1, out[~valid], 0.0)   # frame sem pose: só o prior
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def window_tensor(window: Sequence[PoseFeatures], detector_prior: Sequence[bool]) -> np.ndarray:
    """Janela do ShootingStateManager -> (T, N_CHANNELS)."""
    arrays = [frame_arrays(f) for f in window]
    if not arrays:
        return np.zeros((0, N_CHANNELS), dtype=np.float32)
    kpts, derived, valid = (np.stack(a) for a in zip(*arrays))
    return window_tensor_from_arrays(kpts, derived, valid, np.asarray(detector_prior, dtype=bool))
