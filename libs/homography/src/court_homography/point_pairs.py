"""Homografia a partir de pares de pontos (frame -> template), com RANSAC.

Formato do JSON salvo por prepare_homography_points.py e pelo homography_tuner:
`pontos_original` (pixels no frame) e `pontos_target` (pixels no template),
pareados pelo campo `id`. É o caminho mais simples quando os 4+ pontos
aparecem no frame; para cantos cortados use `calibration.solve_homography`.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Union

import cv2
import numpy as np

from .projection import project_points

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
    """Lê o JSON de pares de pontos, pareando por id."""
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
    """Calcula a homografia frame -> template com RANSAC."""
    H, mask = cv2.findHomography(src, dst, cv2.RANSAC, ransac_reproj_thresh)
    if H is None or mask is None:
        raise ValueError("Não foi possível calcular a homografia (pontos colineares ou mal distribuídos?)")

    mask = mask.ravel().astype(bool)
    errors = np.linalg.norm(project_points(H, src[mask]) - dst[mask], axis=1)
    return FixedHomography(matrix=H, inlier_mask=mask, reprojection_error=float(errors.mean()))
