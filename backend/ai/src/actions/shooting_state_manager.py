from collections import deque
from typing import Deque, Dict, List, Tuple

from .base_shooting_classifier import BaseShootingClassifier
from .pose_features import PoseFeatures

class ShootingStateManager:
    """Mantém janelas deslizantes de features por track_id e estabiliza o estado com histerese."""
    def __init__(
        self,
        classifier: BaseShootingClassifier,
        window_size: int = 24,          # ~0.8 s @ 30 fps
        enter_score: float = 0.6,
        exit_score: float = 0.35,
        stale_after_frames: int = 60,
        refractory_frames: int = 0,     # após sair do estado, o track não reentra por N frames
    ):
        self.classifier = classifier
        self.window_size = window_size
        self.enter_score = enter_score
        self.exit_score = exit_score
        self.stale_after_frames = stale_after_frames
        self.refractory_frames = refractory_frames

        self._windows: Dict[int, Deque[Tuple[PoseFeatures, bool]]] = {}
        self._state: Dict[int, bool] = {}
        self._last_score: Dict[int, float] = {}
        self._last_seen_frame: Dict[int, int] = {}
        self._last_exit_frame: Dict[int, int] = {}

    def register_and_classify(
        self, track_id: int, features: PoseFeatures, detector_prior: bool, frame_id: int
    ) -> Tuple[bool, float]:
        """Acumula as features do frame e retorna (is_shooting, score) estabilizados."""
        # Sem ID (perda temporária do tracker): não polui janelas, score instantâneo
        if track_id < 0:
            return False, self.classifier.score_frame(features)

        window = self._windows.setdefault(track_id, deque(maxlen=self.window_size))
        window.append((features, detector_prior))
        self._last_seen_frame[track_id] = frame_id

        score = self.classifier.score_window(
            [f for f, _ in window], [p for _, p in window]
        )
        self._last_score[track_id] = score

        # Histerese: liga em enter_score, só desliga abaixo de exit_score.
        # Refratário: logo após um arremesso o mesmo track não dispara de novo
        # (o score oscila em torno do limiar e geraria um evento duplicado).
        currently_on = self._state.get(track_id, False)
        if currently_on:
            is_shooting = score > self.exit_score
            if not is_shooting:
                self._last_exit_frame[track_id] = frame_id
        else:
            last_exit = self._last_exit_frame.get(track_id)
            refractory = last_exit is not None and frame_id - last_exit < self.refractory_frames
            is_shooting = score >= self.enter_score and not refractory
        self._state[track_id] = is_shooting

        return is_shooting, score

    def get_last_state(self, track_id: int) -> Tuple[bool, float]:
        """Último estado conhecido do track (False/0.0 se nunca visto)."""
        return self._state.get(track_id, False), self._last_score.get(track_id, 0.0)

    def get_window(self, track_id: int) -> Tuple[List[PoseFeatures], List[bool]]:
        """Janela atual do track (features, prior do detector), em ordem cronológica."""
        window = self._windows.get(track_id, ())
        return [f for f, _ in window], [p for _, p in window]

    def last_seen_frame(self, track_id: int) -> int:
        """Último frame em que o track foi classificado (-1 se nunca/descartado)."""
        return self._last_seen_frame.get(track_id, -1)

    def prune_stale(self, current_frame_id: int) -> None:
        """Descarta tracks não vistos há stale_after_frames (limita memória)."""
        stale = [
            track_id
            for track_id, last_seen in self._last_seen_frame.items()
            if current_frame_id - last_seen > self.stale_after_frames
        ]
        for track_id in stale:
            self._windows.pop(track_id, None)
            self._state.pop(track_id, None)
            self._last_score.pop(track_id, None)
            self._last_seen_frame.pop(track_id, None)
            self._last_exit_frame.pop(track_id, None)
