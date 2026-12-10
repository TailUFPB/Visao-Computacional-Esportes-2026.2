from typing import Iterable, Optional

import cv2
import numpy as np

from .frame_data import FrameData
from .pipeline_step import PipelineStep


def feet_inside_court(boxes: np.ndarray, H: np.ndarray, play_area_px: np.ndarray) -> np.ndarray:
    """Para cada caixa (x1, y1, x2, y2): o pé ((x1+x2)/2, y2) projetado por H cai na área de jogo?

    Projeção não finita (ponto no horizonte da homografia) conta como fora.
    """
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    if len(boxes) == 0:
        return np.zeros(0, dtype=bool)
    feet = np.stack([(boxes[:, 0] + boxes[:, 2]) / 2.0, boxes[:, 3]], axis=1).reshape(-1, 1, 2)
    points = cv2.perspectiveTransform(feet, np.asarray(H, dtype=np.float64)).reshape(-1, 2)
    polygon = np.asarray(play_area_px, dtype=np.float32).reshape(-1, 1, 2)
    inside = np.zeros(len(points), dtype=bool)
    for i, (x, y) in enumerate(points):
        if np.isfinite(x) and np.isfinite(y):
            inside[i] = cv2.pointPolygonTest(polygon, (float(x), float(y)), False) >= 0
    return inside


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
        """Um ponto do pé só (usado por experiments/homography_improvement/task4)."""
        x, y = np.asarray(foot_px, dtype=np.float32).reshape(2)
        return bool(feet_inside_court(np.array([[x, y, x, y]]), H, self.play_area)[0])

    def process(self, data: FrameData) -> FrameData:
        H: Optional[np.ndarray] = data.homography_matrix
        if H is None or not data.detections:
            return data

        inside = feet_inside_court(np.array([det[:4] for det in data.detections]), H, self.play_area)
        kept = []
        for det, is_inside in zip(data.detections, inside):
            class_id = int(det[5]) if len(det) > 5 else -1
            if class_id in self.person_class_ids and not is_inside:
                continue
            kept.append(det)

        data.detections = kept
        return data
