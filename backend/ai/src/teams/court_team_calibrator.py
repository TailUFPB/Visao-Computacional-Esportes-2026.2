from pathlib import Path
from typing import Iterable, List, Optional

import cv2
import numpy as np
from rich.progress import BarColumn, MofNCompleteColumn, Progress, SpinnerColumn, TextColumn

from ..core.console import console
from ..core.court_filter_step import CourtFilterStep
from ..core.frame_data import FrameData
from ..detectors.players.base_detector import BaseDetector
from ..segmentation.player_segmentation import PlayerSegmenter
from .base_team_classifier import BaseTeamClassifier


class CourtTeamCalibrator:
    """Ajusta o classificador de times com jogadores do próprio vídeo.

    Amostra frames espalhados pelo vídeo, detecta, mantém só quem está dentro
    da quadra (CourtFilterStep, para não misturar quem aquece na outra metade)
    e treina o classificador com os recortes segmentados dos jogadores.
    """

    def __init__(
        self,
        detector: BaseDetector,
        segmenter: PlayerSegmenter,
        court_filter: CourtFilterStep,
        homography,  # matriz fixa ou função (frame, detecções) -> matriz ou None
        player_class_ids: Iterable[int],
        n_frames: int = 40,
        min_confidence: float = 0.6,
    ):
        self.detector = detector
        self.segmenter = segmenter
        self.court_filter = court_filter
        self.homography = homography
        self.player_class_ids = set(player_class_ids)
        self.n_frames = n_frames
        self.min_confidence = min_confidence

    def collect_crops(self, video_path: str) -> List[np.ndarray]:
        cap = cv2.VideoCapture(video_path)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        crops = []
        # Evita as pontas do vídeo (aquecimento/intervalo costumam ficar ali)
        frame_ids = np.linspace(total * 0.05, total * 0.95, self.n_frames).astype(int)
        progress = Progress(SpinnerColumn(), TextColumn("[cyan]Amostrando jogadores para separar os times"),
                            BarColumn(), MofNCompleteColumn(), console=console, transient=True)
        with progress:
            for frame_idx in progress.track(frame_ids):
                self._collect_from_frame(cap, int(frame_idx), crops)
        cap.release()
        return crops

    def _collect_from_frame(self, cap: cv2.VideoCapture, frame_idx: int, crops: List[np.ndarray]) -> None:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, frame = cap.read()
        if not ok:
            return
        self._collect_crops(frame, int(frame_idx), crops)

    def _collect_crops(self, frame: np.ndarray, frame_idx: int, crops: List[np.ndarray]) -> None:
        detections = self.detector.detect(frame)
        H = self.homography(frame, detections) if callable(self.homography) else self.homography
        data = FrameData(frame_id=frame_idx, image=frame, homography_matrix=H)
        data.detections = detections
        data = self.court_filter.process(data)

        segments = None
        for det in data.detections:
            if det[4] < self.min_confidence or int(det[5]) not in self.player_class_ids:
                continue
            box = np.array(det[:4], dtype=np.float32)
            if (box[2] - box[0]) < 15 or (box[3] - box[1]) < 30:
                continue
            if segments is None:
                segments = self.segmenter.get_segments(frame)
            scaled_box = self.segmenter._scale_box(box)
            mask = self.segmenter.find_best_mask(scaled_box, segments)
            crop = self.segmenter.crop_masked_image(frame, scaled_box, mask)
            if crop is not None:
                crops.append(crop)

    def calibrate(self, video_path: str, classifier: BaseTeamClassifier, preview_path: Optional[str] = None) -> List[int]:
        """Ajusta o classificador e retorna quantos recortes caíram em cada time."""
        return self._fit(self.collect_crops(video_path), classifier, preview_path)

    def calibrate_frames(self, frames: Iterable[np.ndarray], classifier: BaseTeamClassifier,
                         preview_path: Optional[str] = None) -> List[int]:
        """Igual a `calibrate`, com frames já capturados (vídeo ao vivo não tem como voltar)."""
        crops: List[np.ndarray] = []
        for i, frame in enumerate(frames):
            self._collect_crops(frame, i, crops)
        return self._fit(crops, classifier, preview_path)

    def _fit(self, crops, classifier, preview_path) -> List[int]:
        classifier.fit(crops)
        teams, _ = classifier.predict_with_confidence(crops)
        if preview_path:
            self._save_preview(crops, teams, classifier.n_clusters, preview_path)
        return [int(np.sum(teams == t)) for t in range(classifier.n_clusters)]

    @staticmethod
    def _save_preview(crops, teams, n_teams: int, path: str, per_team: int = 16, size=(48, 96)) -> None:
        """Salva um mosaico com exemplos de cada time para conferência visual."""
        rows = []
        # -1 = recortes que o classificador deixou sem time (ex.: arbitragem); só aparece se houver
        shown = list(range(n_teams)) + ([-1] if np.any(teams == -1) else [])
        for team in shown:
            examples = [cv2.resize(c, size) for c, t in zip(crops, teams) if t == team][:per_team]
            examples += [np.zeros((size[1], size[0], 3), np.uint8)] * (per_team - len(examples))
            row = np.hstack(examples)
            label = f"Time {team + 1}" if team >= 0 else "Sem time"
            cv2.putText(row, f"{label} ({int(np.sum(teams == team))})", (4, 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)
            rows.append(row)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(path, np.vstack(rows))
