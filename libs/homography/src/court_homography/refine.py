"""Refino de uma homografia pelas linhas pintadas da quadra (ICP ponto -> curva).

Ideia do Pedro e do João (backend/ai/scripts/refine_homography_lines.py): em
vez de confiar só em 4-10 cliques, usa todos os pixels das linhas pintadas
visíveis. Cada pixel claro é projetado na quadra, associado ao ponto mais
próximo das linhas do modelo, e H é reajustada com um limiar que diminui a
cada rodada.

Também serve para recalibrar outro jogo da mesma câmera: passe a H de um jogo
já calibrado como chute inicial, sem clicar nada.

Tudo aqui trabalha em METROS: H vai de pixels da imagem para metros da quadra.
"""

from typing import Optional, Sequence, Tuple

import cv2
import numpy as np

from .court_model import HalfCourtModel
from .projection import project_points

DEFAULT_THRESHOLDS_M = (0.60, 0.45, 0.35, 0.25, 0.20, 0.15, 0.12, 0.10, 0.10)
WARM_START_THRESHOLDS_M = (0.40, 0.30, 0.20, 0.15, 0.12, 0.10, 0.10)
CLICK_WEIGHT = 30  # cada clique vale por N pixels de linha (mantém a âncora manual)
CHUNK = 2000
MARGIN_M = 1.0


def sample_court_lines(court: HalfCourtModel, step_m: float = 0.02) -> np.ndarray:
    """Amostra todas as linhas e arcos do modelo a cada `step_m` metros. Devolve (N, 2) em metros."""
    samples = []
    for polyline in court.court_lines_m():
        for a, b in zip(polyline[:-1], polyline[1:]):
            n = max(2, int(np.hypot(*(b - a)) / step_m))
            t = np.linspace(0.0, 1.0, n)[:, None]
            samples.append(a + (b - a) * t)
    return np.vstack(samples).astype(np.float32)


def line_pixels(image: np.ndarray, ignore_below: Optional[int] = None, contrast: int = 18) -> np.ndarray:
    """Pixels mais claros que a vizinhança (linhas pintadas). `ignore_below` corta o placar."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    background = cv2.medianBlur(gray, 15).astype(int)
    mask = (gray.astype(int) - background) > contrast
    if ignore_below is not None:
        mask[ignore_below:, :] = False
    ys, xs = np.where(mask)
    return np.float32(np.c_[xs, ys])


def _nearest(points: np.ndarray, curves: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    idx = np.empty(len(points), int)
    dist = np.empty(len(points))
    for i in range(0, len(points), CHUNK):
        d2 = ((points[i:i + CHUNK, None, :] - curves[None, :, :]) ** 2).sum(-1)
        idx[i:i + CHUNK] = d2.argmin(1)
        dist[i:i + CHUNK] = np.sqrt(d2.min(1))
    return idx, dist


def refine_with_lines(
    H_m: np.ndarray,
    image: np.ndarray,
    court: HalfCourtModel,
    clicks_px: Optional[np.ndarray] = None,
    clicks_m: Optional[np.ndarray] = None,
    thresholds_m: Sequence[float] = DEFAULT_THRESHOLDS_M,
    ignore_below: Optional[int] = None,
) -> np.ndarray:
    """Refina H (imagem -> metros) alinhando os pixels de linha às linhas do modelo.

    `clicks_px`/`clicks_m` são opcionais: se vierem, entram com peso alto para
    a solução não escorregar. Para recalibrar outro jogo da mesma câmera use
    `WARM_START_THRESHOLDS_M`.
    """
    curves = sample_court_lines(court)
    pixels = line_pixels(image, ignore_below=ignore_below)
    if len(pixels) == 0:
        raise ValueError("Nenhum pixel de linha encontrado na imagem")
    src_click = np.zeros((0, 2), np.float32) if clicks_px is None else np.float32(clicks_px)
    dst_click = np.zeros((0, 2), np.float32) if clicks_m is None else np.float32(clicks_m)

    H = np.asarray(H_m, dtype=np.float64)
    for thr in thresholds_m:
        projected = project_points(H, pixels)
        inside = ((projected[:, 0] > -MARGIN_M) & (projected[:, 0] < court.width_m + MARGIN_M)
                  & (projected[:, 1] > -MARGIN_M) & (projected[:, 1] < court.length_m + MARGIN_M / 2))
        idx, dist = _nearest(projected, curves)
        keep = inside & (dist < thr)
        if keep.sum() < 4:
            raise ValueError("Poucos pixels perto das linhas: o chute inicial de H está longe demais")
        src = np.vstack([pixels[keep]] + [src_click] * CLICK_WEIGHT)
        dst = np.vstack([curves[idx[keep]]] + [dst_click] * CLICK_WEIGHT)
        H_new, _ = cv2.findHomography(src, dst, cv2.RANSAC, 0.5 * thr, maxIters=5000)
        if H_new is None:
            raise ValueError("findHomography falhou durante o refino")
        H = H_new
    return H


def line_residuals_cm(H_m: np.ndarray, image: np.ndarray, court: HalfCourtModel,
                      window_m: float = 0.10, ignore_below: Optional[int] = None) -> dict:
    """Mediana e p90 (cm) da distância dos pixels de linha até o modelo — métrica sem cliques."""
    projected = project_points(H_m, line_pixels(image, ignore_below=ignore_below))
    _, dist = _nearest(projected, sample_court_lines(court))
    near = dist[dist < window_m] * 100
    if len(near) == 0:
        return {"n": 0, "median_cm": float("nan"), "p90_cm": float("nan")}
    return {"n": int(len(near)), "median_cm": float(np.median(near)), "p90_cm": float(np.percentile(near, 90))}
