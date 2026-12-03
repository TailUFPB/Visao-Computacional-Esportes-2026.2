"""O que o detector já sabe do frame: pessoas (com pé e altura) e aro."""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .camera import WORK_WIDTH, floor_to_image, projection

PERSON_HEIGHT_M = 1.75
MIN_PEOPLE = 4


@dataclass
class SceneObservations:
    """Tudo em pixels da imagem de trabalho (1280 px de largura).

    people: (N, 4) caixas x1, y1, x2, y2 de jogadores e árbitros confiáveis
    rims: (M, 4) u, v do centro, largura e confiança de cada aro
    ignore: (K, 4) retângulos que não são quadra (placar, logos)
    """

    people: np.ndarray = field(default_factory=lambda: np.zeros((0, 4)))
    rims: np.ndarray = field(default_factory=lambda: np.zeros((0, 4)))
    ignore: np.ndarray = field(default_factory=lambda: np.zeros((0, 4)))

    @classmethod
    def from_detections(cls, detections, frame_size, person_ids, rim_id, min_person=0.5, min_rim=0.3,
                        ignore=()) -> "SceneObservations":
        """detections: linhas x1, y1, x2, y2, confiança, classe (formato do pipeline)."""
        s = WORK_WIDTH / frame_size[0]
        people, rims = [], []
        for d in detections:
            x1, y1, x2, y2 = (float(v) * s for v in d[:4])
            conf, cls_id = float(d[4]), int(d[5])
            if cls_id in person_ids and conf >= min_person:
                people.append([x1, y1, x2, y2])
            elif cls_id == rim_id and conf >= min_rim:
                rims.append([(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, conf])
        return cls(np.array(people).reshape(-1, 4), np.array(rims).reshape(-1, 4),
                   np.array(ignore, dtype=float).reshape(-1, 4) * s)

    def standing(self, height: int) -> np.ndarray:
        """(N, 3) x do pé, y do topo e y do pé de quem aparece inteiro e em pé."""
        p = self.people
        if not len(p):
            return np.zeros((0, 3))
        w, h = p[:, 2] - p[:, 0], p[:, 3] - p[:, 1]
        ok = (h > 1.4 * w) & (p[:, 3] < height - 12) & (p[:, 1] > 4)
        return np.c_[(p[ok, 0] + p[ok, 2]) / 2, p[ok, 1], p[ok, 3]]

    def ignore_mask(self, shape: tuple[int, int]) -> np.ndarray:
        mask = np.zeros(shape, np.uint8)
        for x1, y1, x2, y2 in np.vstack([self.people, self.ignore]):
            cv2.rectangle(mask, (int(x1), int(y1)), (int(x2), int(y2)), 1, -1)
        return mask


def people_fit(params: np.ndarray, size: tuple[int, int],
               standing: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Para cada câmera: |log(altura prevista / observada)| mediano, fração de pés na quadra e pé mediano.

    O pé mediano (metros) separa quadras vizinhas ou sobrepostas no mesmo piso: o
    jogo acontece dentro da quadra certa, e na borda ou fora da errada.
    """
    P = projection(params, size)
    G = np.linalg.inv(floor_to_image(params, size))
    foot = np.einsum("nij,mj->nmi", G, np.c_[standing[:, 0], standing[:, 2], np.ones(len(standing))])
    w = np.where(np.abs(foot[..., 2]) < 1e-9, 1e-9, foot[..., 2])
    X = foot[..., :2] / w[..., None]
    head = np.concatenate([X, np.full(X.shape[:2] + (1,), -PERSON_HEIGHT_M), np.ones(X.shape[:2] + (1,))], -1)
    q = np.einsum("nij,nmj->nmi", P, head)
    front = q[..., 2] > 0.3
    predicted = np.maximum(standing[:, 2] - q[..., 1] / np.where(front, q[..., 2], 1.0), 1.0)
    ratio = np.where(front, np.abs(np.log(predicted / (standing[:, 2] - standing[:, 1]))), 3.0)
    inside = front & (X[..., 0] > -2) & (X[..., 0] < 17) & (X[..., 1] > -2) & (X[..., 1] < 15)
    return np.median(ratio, 1), inside.mean(1), np.median(X, 1)


def game_is_here(feet_median: np.ndarray) -> np.ndarray:
    x, y = feet_median[..., 0], feet_median[..., 1]
    return (x > 2.0) & (x < 13.0) & (y > 0.3) & (y < 11.5)


def rim_error_m(params: np.ndarray, size: tuple[int, int], rims: np.ndarray) -> np.ndarray:
    """Distância (m, no plano do aro) entre o aro previsto e o detectado mais próximo; inf sem aro."""
    params = np.atleast_2d(params)
    if not len(rims):
        return np.full(len(params), np.inf)
    P = projection(params, size)
    from .camera import RIM_XYZ
    q = P @ np.r_[RIM_XYZ, 1.0]
    ok = q[:, 2] > 0.3
    uv = q[:, :2] / np.where(ok, q[:, 2], 1.0)[:, None]
    d = np.linalg.norm(uv[:, None] - rims[None, :, :2], axis=2).min(1)
    return np.where(ok, d * q[:, 2] / params[:, 0], np.inf)
