"""Replay do ShootingDetectionStep sobre o cache de um jogo.

Usa o próprio step de produção com um CachedPoseEstimator: janelas, padding,
altura mínima, histerese e descarte de tracks são exatamente os do
pipeline — o que o modelo vê no treino é o que ele vê em produção.
"""

import numpy as np

from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Optional, Set, Tuple

from ...core.frame_data import FrameData
from ..pose_features import PoseFeatures
from ..shooting_detection_step import ShootingDetectionStep
from ..shooting_state_manager import ShootingStateManager
from .tracks import CachedPoseEstimator, GameTracks

WindowKey = Tuple[int, int]  # (track_id, frame_id)
Window = Tuple[List[PoseFeatures], List[bool]]


@dataclass
class ReplayResult:
    """Saída do step por detecção do cache (mesma ordem de GameTracks)."""
    scores: np.ndarray       # (N,) float32
    flags: np.ndarray        # (N,) bool
    evaluated: np.ndarray    # (N,) bool: janela atualizada e classificada neste frame
    windows: Dict[WindowKey, Window] = field(default_factory=dict)


def replay_game(
    tracks: GameTracks,
    state_manager: ShootingStateManager,
    min_crop_height_px: int = 64,
    crop_padding: float = 0.15,
    window_requests: Optional[Iterable[WindowKey]] = None,
    on_frame: Optional[Callable[[int, int], None]] = None,
    on_window: Optional[Callable[[int, Window], None]] = None,
) -> ReplayResult:
    """Roda o ShootingDetectionStep frame a frame sobre o cache.

    Args:
        state_manager: define classificador, janela e histerese (use um novo
            por jogo — ele guarda estado entre frames).
        window_requests: (track_id, frame_id) cujas janelas devem ser
            devolvidas (para montar o dataset de treino).
        on_frame: chamado após cada frame com (frames feitos, total) —
            para barra de progresso.
        on_window: chamado com (índice da observação, janela) para cada
            observação avaliada, sem guardar as janelas (ver feature_cache.py).
    """
    pose_estimator = CachedPoseEstimator()
    step = ShootingDetectionStep(
        pose_estimator=pose_estimator,
        state_manager=state_manager,
        crop_padding=crop_padding,
        min_crop_height_px=min_crop_height_px,
    )
    height, width = tracks.frame_size
    blank = np.zeros((height, width, 3), dtype=np.uint8)
    requested: Set[WindowKey] = set(window_requests or ())

    n = len(tracks)
    result = ReplayResult(
        scores=np.zeros(n, dtype=np.float32),
        flags=np.zeros(n, dtype=bool),
        evaluated=np.zeros(n, dtype=bool),
    )

    frames = sorted(tracks.indices_by_frame().items())
    for done, (frame_id, idxs) in enumerate(frames, start=1):
        pose_estimator.set_frame(tracks.boxes[idxs], tracks.keypoints[idxs])
        detections = [
            [*tracks.boxes[i].tolist(), float(tracks.confidences[i]),
             int(tracks.class_ids[i]), int(tracks.track_ids[i])]
            for i in idxs
        ]
        data = step.process(FrameData(frame_id=frame_id, image=blank, detections=detections))

        for local, i in enumerate(idxs):
            result.scores[i] = data.shooting_confidences[local]
            result.flags[i] = data.shooting_flags[local]
            track_id = int(tracks.track_ids[i])
            if track_id >= 0 and state_manager.last_seen_frame(track_id) == frame_id:
                result.evaluated[i] = True
                if (track_id, frame_id) in requested:
                    result.windows[(track_id, frame_id)] = state_manager.get_window(track_id)
                if on_window is not None:
                    on_window(i, state_manager.get_window(track_id))
        if on_frame is not None:
            on_frame(done, len(frames))

    return result
