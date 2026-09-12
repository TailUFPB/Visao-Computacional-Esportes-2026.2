from pathlib import Path
from typing import Any, List

import cv2
import numpy as np
from rfdetr import RFDETRMedium
import supervision as sv

from src.trackers.bytetrack_tracker import ByteTrackTracker
from .base_detector import BaseDetector


class RFDETRDetector(BaseDetector):
    """Detector de jogadores com modelo RF-DETR fine-tuned para basquete."""

    def __init__(
        self,
        weights_path: str = "models/rfdetr-m-basketball.pth",
        confidence: float = 0.4,
        resolution: int = 576,
        optimize_inference: bool = True,
        track_activation_threshold: float = 0.5,
        lost_track_buffer: int = 50,
        minimum_consecutive_frames: int = 2,

        # Mantidos por compatibilidade com chamadas antigas do pipeline.
        # Não são utilizados pelo ByteTrack.
        high_conf_det_threshold: float = 0.5,
        minimum_iou_threshold_first_assoc: float = 0.15,
        minimum_iou_threshold_second_assoc: float = 0.10,
        minimum_iou_threshold_unconfirmed_assoc: float = 0.10,
        enable_cmc: bool = True,
        cmc_method: str = "sparseOptFlow",

        frame_rate: int = 30,
    ):
        resolved_path = Path(weights_path)

        if not resolved_path.exists():
            raise FileNotFoundError(
                f"Arquivo de pesos nao encontrado: {resolved_path}"
            )

        # ------------------------------------------------------------
        # Detector RF-DETR
        # ------------------------------------------------------------
        self.model = RFDETRMedium(
            pretrain_weights=str(resolved_path),
            resolution=resolution,
        )

        self.class_names = getattr(
            self.model,
            "class_names",
            {0: "Player"},
        )

        self.confidence = confidence

        if optimize_inference:
            self.model.optimize_for_inference()

        # ------------------------------------------------------------
        # Tracker
        # ------------------------------------------------------------
        self._tracker_kwargs = {
            "track_activation_threshold": track_activation_threshold,
            "lost_track_buffer": lost_track_buffer,
            "minimum_consecutive_frames": minimum_consecutive_frames,
            "minimum_matching_threshold": 0.8,
            "frame_rate": frame_rate,
        }

        self.tracker = ByteTrackTracker(**self._tracker_kwargs)

    @staticmethod
    def _to_rgb_image(image: np.ndarray) -> np.ndarray:
        """
        Converte imagem OpenCV para RGB antes de enviar ao RF-DETR.
        """

        if len(image.shape) == 2:
            return cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)

        if image.shape[2] == 4:
            return cv2.cvtColor(image, cv2.COLOR_BGRA2RGB)

        if image.shape[2] == 3:
            return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        raise ValueError(
            f"Formato de imagem nao suportado: {image.shape}"
        )

    @staticmethod
    def _sv_detections_to_list(
        detections: sv.Detections,
    ) -> List[Any]:
        """
        Converte supervision.Detections para:

        [
            [x1, y1, x2, y2, confidence, class_id],
            ...
        ]

        Esse é o formato esperado pelo ByteTrackTracker do projeto.
        """

        if detections is None or len(detections) == 0:
            return []

        result = []

        for i in range(len(detections)):
            x1, y1, x2, y2 = detections.xyxy[i].tolist()

            confidence = (
                float(detections.confidence[i])
                if detections.confidence is not None
                else 1.0
            )

            class_id = (
                int(detections.class_id[i])
                if detections.class_id is not None
                else 0
            )

            result.append(
                [
                    float(x1),
                    float(y1),
                    float(x2),
                    float(y2),
                    confidence,
                    class_id,
                ]
            )

        return result

    def detect(self, image: np.ndarray) -> List[Any]:
        """
        Detecção simples sem tracking.

        Retorna:
        [
            [x1, y1, x2, y2, confidence, class_id],
            ...
        ]
        """

        rgb_image = self._to_rgb_image(image)

        detections = self.model.predict(
            rgb_image,
            threshold=self.confidence,
        )

        if detections is None or len(detections) == 0:
            return []

        return self._sv_detections_to_list(detections)

    def track(self, image: np.ndarray) -> List[Any]:
        """
        Detecção RF-DETR + tracking ByteTrack.

        Retorna:
        [
            [x1, y1, x2, y2, confidence, class_id, track_id],
            ...
        ]
        """

        rgb_image = self._to_rgb_image(image)

        detections = self.model.predict(
            rgb_image,
            threshold=self.confidence,
        )

        if detections is None or len(detections) == 0:
            return []

        # RF-DETR retorna supervision.Detections.
        # O ByteTrackTracker do projeto espera uma lista numérica.
        detection_list = self._sv_detections_to_list(detections)

        tracked_detections = self.tracker.update(
            detection_list,
            image,
        )

        return tracked_detections

    def reset_tracker(self) -> None:
        """
        Reinicia o estado interno do tracker.

        ByteTrackTracker não possui reset() na implementação atual,
        portanto recriamos a instância.
        """

        self.tracker = ByteTrackTracker(**self._tracker_kwargs)