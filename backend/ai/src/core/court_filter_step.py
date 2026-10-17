from typing import Iterable, Optional

import cv2
import numpy as np

from .frame_data import FrameData
from .pipeline_step import PipelineStep


class CourtFilterStep(PipelineStep):
    """Descarta pessoas cujo pé cai fora da área de jogo.

    Projeta o ponto do pé ((x1+x2)/2, y2) com a homografia do frame e remove
    as detecções das classes em `person_class_ids` que ficam fora do polígono
    (em pixels táticos). Remove aquecimento, banco, cadeiras e torcida.
    Bola, aro e demais classes não são filtrados: estão no ar e o ponto do pé
    não vale para eles.

    Deve rodar logo depois do DetectionStep, antes dos steps que criam listas
    paralelas às detecções (poses, times, arremessos).
    """

    def __init__(self, play_area_px: np.ndarray, person_class_ids: Iterable[int]):
        self.play_area = np.asarray(play_area_px, dtype=np.float32).reshape(-1, 1, 2)
        self.person_class_ids = set(person_class_ids)

    def _is_inside(self, foot_px: np.ndarray, H: np.ndarray) -> bool:
        pt = cv2.perspectiveTransform(foot_px.reshape(1, 1, 2), H).reshape(2)
        if not np.all(np.isfinite(pt)):
            return False
        return cv2.pointPolygonTest(self.play_area, (float(pt[0]), float(pt[1])), False) >= 0

    def process(self, data: FrameData) -> FrameData:
        H: Optional[np.ndarray] = data.homography_matrix
        if H is None or not data.detections:
            return data

        kept = []
        for det in data.detections:
            class_id = int(det[5]) if len(det) > 5 else -1
            if class_id in self.person_class_ids:
                x1, _, x2, y2 = det[:4]
                foot = np.array([(x1 + x2) / 2.0, y2], dtype=np.float32)
                if not self._is_inside(foot, H):
                    continue
            kept.append(det)

        data.detections = kept
        return data
