"""Projeção de pontos da imagem para a quadra e filtros por posição.

Funções sem estado, independentes do pipeline: recebem a homografia H
(imagem -> plano da quadra) e arrays NumPy.
"""

from typing import Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np


def project_points(H: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Aplica H em pontos (N, 2). Devolve (N, 2) no sistema de destino de H."""
    if len(points) == 0:
        return np.empty((0, 2), dtype=np.float32)
    return cv2.perspectiveTransform(np.asarray(points, dtype=np.float32).reshape(-1, 1, 2), H).reshape(-1, 2)


def pixels_to_meters(H_px: np.ndarray, points: np.ndarray, px_per_m: float) -> np.ndarray:
    """Projeta com a H do pipeline (imagem -> pixels táticos) e converte para metros."""
    return project_points(H_px, points) / float(px_per_m)


def foot_points(
    detections: Sequence[Sequence[float]], class_ids: Optional[Iterable[int]] = None
) -> Tuple[np.ndarray, List[Sequence[float]]]:
    """Ponto de contato com o chão (centro da base da bbox) das detecções das classes pedidas.

    Cada detecção é [x1, y1, x2, y2, score, class_id]. O pé é o ponto certo para
    projetar: é o único que está no plano da quadra.
    """
    allowed = set(class_ids) if class_ids is not None else None
    kept = [d for d in detections if allowed is None or int(d[5]) in allowed]
    points = [((d[0] + d[2]) / 2, d[3]) for d in kept]
    return np.array(points, dtype=np.float32).reshape(-1, 2), kept


def court_region(court: np.ndarray, line_threshold: int = 128) -> np.ndarray:
    """Retângulo das linhas mais externas de uma imagem de template, em ordem horária.

    Serve para decidir quem está dentro da quadra. O fecho convexo dos pontos
    marcados não serve: quando a marcação cobre só o garrafão (como no frame da
    LPB, em que os cantos da quadra não aparecem), todo mundo cai "fora".
    """
    gray = court if court.ndim == 2 else cv2.cvtColor(court, cv2.COLOR_BGR2GRAY)
    ys, xs = np.nonzero(gray > line_threshold)
    if len(xs) == 0:
        raise ValueError("Template da quadra não tem nenhuma linha clara (nada acima do limiar)")
    x1, x2, y1, y2 = float(xs.min()), float(xs.max()), float(ys.min()), float(ys.max())
    return np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float32)


def points_inside_region(points: np.ndarray, region_points: np.ndarray) -> np.ndarray:
    """Indica quais pontos caem dentro do fecho convexo de `region_points`."""
    hull = cv2.convexHull(np.asarray(region_points, dtype=np.float32))
    return np.array(
        [cv2.pointPolygonTest(hull, (float(x), float(y)), False) >= 0 for x, y in points], dtype=bool
    )
