import numpy as np

from typing import Callable, List, Optional, Sequence

from .pose_features import PoseFeatures, best_arm
from .rule_based_shooting_classifier import RuleBasedShootingClassifier

# Séries por frame agregadas em estatísticas da janela
SERIES = ("wrist_rel", "elbow", "knee", "hip_rise")
SERIES_STATS = ("mean", "min", "max", "std", "last", "half_delta")

EXTRA_FEATURES = (
    "wrist_velocity_max",     # maior subida do punho entre frames (alturas-de-torso)
    "wrist_velocity_mean",
    "hip_velocity_max",       # maior subida do quadril entre frames (salto)
    "release_elbow_max",      # extensão do cotovelo na 2a metade com punho >= ombro
    "set_elbow_min",          # flexão do cotovelo na 1a metade ("set point")
    "wrist_peak_position",    # posição relativa [0,1] do punho mais alto na janela
    "above_nose_frac",
    "valid_frac",
    "torso_px",               # escala do jogador: poses de jogadores pequenos são mais ruidosas
    "prior_frac",             # fração de frames com classe jump-shot/layup-dunk do detector
    "prior_last_half_frac",
    "rule_score",             # baseline: o modelo parte da regra e aprende a corrigi-la
)


class WindowFeatureBuilder:
    """Converte uma janela temporal (pose por frame + prior do detector) num vetor fixo.

    Valores indisponíveis viram NaN — o HistGradientBoosting trata ausentes
    nativamente.
    """

    def __init__(self, rule: Optional[RuleBasedShootingClassifier] = None):
        self.rule = rule or RuleBasedShootingClassifier()
        self.feature_names: List[str] = [
            f"{series}_{stat}" for series in SERIES for stat in SERIES_STATS
        ] + list(EXTRA_FEATURES)

    def build(self, window: Sequence[PoseFeatures], detector_prior: Sequence[bool]) -> np.ndarray:
        n = len(window)
        wrist_rel = np.full(n, np.nan, dtype=np.float64)
        elbow = np.full(n, np.nan, dtype=np.float64)
        knee = np.full(n, np.nan, dtype=np.float64)
        hip_y = np.full(n, np.nan, dtype=np.float64)
        torso = np.full(n, np.nan, dtype=np.float64)
        above_nose = np.zeros(n, dtype=bool)
        valid = np.zeros(n, dtype=bool)

        for i, f in enumerate(window):
            if not f.valid:
                continue
            valid[i] = True
            wrist_rel[i], elbow[i] = best_arm(f)
            knee[i] = _nanreduce(np.nanmin, [f.knee_angle_left, f.knee_angle_right])
            hip_y[i] = f.hip_line_y
            torso[i] = f.torso_height
            above_nose[i] = f.wrist_above_nose

        # Quadril acima do nível típico da janela, em alturas-de-torso (>0 = subiu)
        torso_px = _nanreduce(np.nanmedian, torso)
        hip_rise = (_nanreduce(np.nanmedian, hip_y) - hip_y) / torso_px

        values: List[float] = []
        for series in (wrist_rel, elbow, knee, hip_rise):
            values.extend(_series_stats(series))

        half = n // 2
        release = np.where(wrist_rel[half:] >= 0.0, elbow[half:], np.nan)
        prior = np.asarray(detector_prior, dtype=bool)
        n_valid = int(valid.sum())

        values.extend([
            _nanreduce(np.nanmax, np.diff(wrist_rel)),
            _nanreduce(np.nanmean, np.diff(wrist_rel)),
            _nanreduce(np.nanmax, np.diff(hip_rise)),
            _nanreduce(np.nanmax, release),
            _nanreduce(np.nanmin, elbow[:half]),
            _peak_position(wrist_rel),
            float(above_nose.sum() / n_valid) if n_valid else np.nan,
            n_valid / n if n else 0.0,
            torso_px,
            float(prior.mean()) if prior.size else 0.0,
            float(prior[len(prior) // 2:].mean()) if prior.size else 0.0,
            self.rule.score_window(window, detector_prior),
        ])
        return np.asarray(values, dtype=np.float32)


def _nanreduce(fn: Callable, values) -> float:
    """Aplica uma redução NaN-aware; NaN se não há valor finito (sem RuntimeWarning)."""
    arr = np.asarray(values, dtype=np.float64)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return np.nan
    return float(fn(finite))


def _series_stats(series: np.ndarray) -> List[float]:
    finite_idx = np.flatnonzero(np.isfinite(series))
    half = len(series) // 2
    return [
        _nanreduce(np.nanmean, series),
        _nanreduce(np.nanmin, series),
        _nanreduce(np.nanmax, series),
        _nanreduce(np.nanstd, series),
        float(series[finite_idx[-1]]) if finite_idx.size else np.nan,
        _nanreduce(np.nanmean, series[half:]) - _nanreduce(np.nanmean, series[:half]),
    ]


def _peak_position(series: np.ndarray) -> float:
    if not np.isfinite(series).any() or len(series) < 2:
        return np.nan
    return float(np.nanargmax(series) / (len(series) - 1))
