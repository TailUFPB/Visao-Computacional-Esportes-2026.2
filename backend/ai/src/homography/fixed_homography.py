"""Homografia fixa a partir de pontos marcados manualmente.

O HomographyStep depende do modelo de keypoints de quadra, que foi treinado
em quadra cheia (5x5) e não detecta pontos no 3x3. Com câmera fixa, dá para
calibrar uma vez: marcar pares de pontos (frame -> template da quadra) com
scripts/prepare_homography_points.py e usar a mesma matriz em todos os frames.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np

MIN_POINT_PAIRS = 4


@dataclass
class PointPairs:
    src: np.ndarray  # pontos no frame do vídeo, shape (N, 2)
    dst: np.ndarray  # pontos correspondentes no template da quadra, shape (N, 2)
    ids: List[int] = field(default_factory=list)  # id de cada par, como salvo no JSON
    original_image: Optional[str] = None
    target_image: Optional[str] = None


@dataclass
class FixedHomography:
    matrix: np.ndarray
    inlier_mask: np.ndarray
    reprojection_error: float  # erro médio (px do template) nos inliers

    @property
    def inliers(self) -> int:
        return int(self.inlier_mask.sum())


def load_point_pairs(path: Union[str, Path]) -> PointPairs:
    """Lê o JSON salvo por prepare_homography_points.py, pareando pontos por id."""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    src_by_id = {p["id"]: (p["x"], p["y"]) for p in data.get("pontos_original", [])}
    dst_by_id = {p["id"]: (p["x"], p["y"]) for p in data.get("pontos_target", [])}
    ids = sorted(src_by_id.keys() & dst_by_id.keys())

    if len(ids) < MIN_POINT_PAIRS:
        raise ValueError(
            f"{path}: {len(ids)} pares de pontos encontrados, são necessários pelo menos {MIN_POINT_PAIRS}"
        )

    return PointPairs(
        src=np.array([src_by_id[i] for i in ids], dtype=np.float32),
        dst=np.array([dst_by_id[i] for i in ids], dtype=np.float32),
        ids=ids,
        original_image=data.get("imagem_original"),
        target_image=data.get("imagem_target"),
    )


def compute_fixed_homography(
    src: np.ndarray, dst: np.ndarray, ransac_reproj_thresh: float = 5.0
) -> FixedHomography:
    """Calcula a homografia frame -> template com RANSAC (mesmo limiar da ferramenta de marcação)."""
    H, mask = cv2.findHomography(src, dst, cv2.RANSAC, ransac_reproj_thresh)
    if H is None or mask is None:
        raise ValueError("Não foi possível calcular a homografia (pontos colineares ou mal distribuídos?)")

    mask = mask.ravel().astype(bool)
    errors = np.linalg.norm(project_points(H, src[mask]) - dst[mask], axis=1)
    return FixedHomography(matrix=H, inlier_mask=mask, reprojection_error=float(errors.mean()))


def project_points(H: np.ndarray, points: np.ndarray) -> np.ndarray:
    if len(points) == 0:
        return np.empty((0, 2), dtype=np.float32)
    return cv2.perspectiveTransform(np.asarray(points, dtype=np.float32).reshape(-1, 1, 2), H).reshape(-1, 2)


def foot_points(
    detections: Sequence[Sequence[float]], class_ids: Optional[Iterable[int]] = None
) -> Tuple[np.ndarray, List[Sequence[float]]]:
    """Ponto de contato com o chão (centro da base da bbox) das detecções das classes pedidas."""
    allowed = set(class_ids) if class_ids is not None else None
    kept = [d for d in detections if allowed is None or int(d[5]) in allowed]
    points = [((d[0] + d[2]) / 2, d[3]) for d in kept]
    return np.array(points, dtype=np.float32).reshape(-1, 2), kept


def court_region(court: np.ndarray, line_threshold: int = 128) -> np.ndarray:
    """Retângulo das linhas mais externas do template, em ordem horária.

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
    """Indica quais pontos caem dentro do fecho convexo dos pontos marcados no template."""
    hull = cv2.convexHull(np.asarray(region_points, dtype=np.float32))
    return np.array(
        [cv2.pointPolygonTest(hull, (float(x), float(y)), False) >= 0 for x, y in points], dtype=bool
    )
