"""Onde há marca pintada na imagem e quanto uma câmera concorda com essas marcas.

Máscara: cristas claras e pouco saturadas (linha pintada) e bordas fortes de cor
(piso de duas cores), com limiar relativo ao entorno, para funcionar com sol,
brilho no piso e quadra escura.

Nota: cada trecho da quadra projetado ganha pontos se há marca ali COM A MESMA
DIREÇÃO, e perde se também há marca 0,4 m para os lados. O desconto é o que
separa linha de textura: num encaixe verdadeiro só o lugar certo tem marca.
Cada elemento conta até um teto, então é preciso acertar vários elementos.
"""

from __future__ import annotations

import cv2
import numpy as np

from . import court
from .camera import WORK_WIDTH, floor_to_image, projection

BINS = 12
BIN_TOLERANCE = np.radians(18)
MAX_DIST = 60.0
SIDE_OFFSET_M = 0.4
CHANCE = 0.3  # contraste esperado por acaso: elemento abaixo disso tira pontos
ELEMENT_CAP_PX = 400.0
SCORE_SCALE = 60.0


def to_work(image: np.ndarray) -> np.ndarray:
    h, w = image.shape[:2]
    if w == WORK_WIDTH:
        return image
    interp = cv2.INTER_AREA if w > WORK_WIDTH else cv2.INTER_CUBIC
    return cv2.resize(image, (WORK_WIDTH, int(round(h * WORK_WIDTH / w))), interpolation=interp)


def _keep_long(mask: np.ndarray, min_length: float, must_touch: np.ndarray | None = None) -> np.ndarray:
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    keep = np.hypot(stats[:, 2], stats[:, 3]) >= min_length
    if must_touch is not None:
        touched = np.zeros(n, bool)
        touched[np.unique(labels[must_touch])] = True
        keep &= touched
    keep[0] = False
    return keep[labels]


def line_mask(image: np.ndarray) -> np.ndarray:
    """Máscara (0/1) de marcas pintadas na imagem de trabalho."""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV).astype(np.float32)
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    whiteness = lab[..., 0].astype(np.float32) - 0.35 * hsv[..., 1]
    out = np.zeros(whiteness.shape, bool)
    for sigma in (1.5, 3.0):
        g = cv2.GaussianBlur(whiteness, (0, 0), sigma)
        k = sigma * sigma
        xx = cv2.Sobel(g, cv2.CV_32F, 2, 0) / 4 * k
        yy = cv2.Sobel(g, cv2.CV_32F, 0, 2) / 4 * k
        xy = cv2.Sobel(g, cv2.CV_32F, 1, 1) / 4 * k
        t = np.sqrt(((xx - yy) / 2) ** 2 + xy ** 2)
        low, high = (xx + yy) / 2 - t, (xx + yy) / 2 + t
        ridge = np.where(np.abs(high) < 0.45 * np.abs(low), -low, 0)
        around = np.sqrt(cv2.GaussianBlur(ridge * ridge, (0, 0), 30))
        strong = (ridge > 9) & (ridge > 2.0 * around)
        weak = (ridge > 4) & (ridge > 1.2 * around)
        out |= _keep_long(weak, 26, strong)
    blur = cv2.GaussianBlur(lab, (0, 0), 1.5).astype(np.float32)
    for c in (1, 2):
        gx, gy = cv2.Sobel(blur[..., c], cv2.CV_32F, 1, 0), cv2.Sobel(blur[..., c], cv2.CV_32F, 0, 1)
        out |= _keep_long(cv2.Canny(gx.astype(np.int16), gy.astype(np.int16), 40, 110), 60)
    return out.astype(np.uint8)


def line_direction(mask: np.ndarray) -> np.ndarray:
    """Direção local (rad, [0, pi)) pelo tensor de estrutura."""
    smooth = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 1.0)
    gx, gy = cv2.Sobel(smooth, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(smooth, cv2.CV_32F, 0, 1, ksize=3)
    jxx, jxy, jyy = (cv2.GaussianBlur(v, (0, 0), 2.5) for v in (gx * gx, gx * gy, gy * gy))
    return np.mod(0.5 * np.arctan2(2 * jxy, jxx - jyy) + np.pi / 2, np.pi)


class LineEvidence:
    def __init__(self, image: np.ndarray, ignore: np.ndarray | None = None):
        mask = line_mask(to_work(image))
        self.height, self.width = mask.shape
        self.size = (self.width, self.height)
        self.valid = np.ones(mask.shape, bool) if ignore is None else ignore == 0
        self.mask = mask * self.valid
        angle = line_direction(self.mask)
        layers = []
        for b in range(BINS):
            diff = np.abs((angle - b * np.pi / BINS + np.pi / 2) % np.pi - np.pi / 2)
            m = (self.mask > 0) & (diff < BIN_TOLERANCE)
            layers.append(cv2.distanceTransform(1 - m.astype(np.uint8), cv2.DIST_L2, 5) if m.any()
                          else np.full(mask.shape, MAX_DIST, np.float32))
        self.distance = np.minimum(np.stack(layers), MAX_DIST).astype(np.float32)

    # ------------------------------------------------------------------ projeção
    @staticmethod
    def _project(H, pts):
        q = np.einsum("nij,mj->nmi", H, np.c_[pts, np.ones(len(pts))])
        ok = q[..., 2] > 0.3
        return q[..., :2] / np.where(ok, q[..., 2], 1.0)[..., None], ok

    @staticmethod
    def _bin(angle):
        return np.rint((angle % np.pi) / (np.pi / BINS)).astype(int) % BINS

    def _lookup(self, uv, ok, angle):
        x = np.rint(np.where(ok, uv[..., 0], -9)).clip(-9, 99999).astype(int)
        y = np.rint(np.where(ok, uv[..., 1], -9)).clip(-9, 99999).astype(int)
        visible = ok & (x >= 0) & (y >= 0) & (x < self.width) & (y < self.height)
        x, y = np.where(visible, x, 0), np.where(visible, y, 0)
        visible = visible & self.valid[y, x]
        return self.distance[self._bin(angle), y, x], visible

    # ---------------------------------------------------------------------- nota
    def score(self, params: np.ndarray, sigma: float = 3.0, step: int = 1, detail: bool = False):
        """Nota de um lote de câmeras. Com `detail`, também o apoio de cada elemento."""
        H = floor_to_image(params, self.size)
        X, T, L = court.POINTS[::step], court.TANGENTS[::step], court.LENGTHS[::step] * step
        uv, ok = self._project(H, X)
        ahead, ok2 = self._project(H, X + T * 0.05)
        delta = ahead - uv
        angle, ok = np.arctan2(delta[..., 1], delta[..., 0]), ok & ok2
        pixels = np.minimum(np.linalg.norm(delta, axis=-1) / 0.05 * L, 60.0)
        d, visible = self._lookup(uv, ok, angle)

        def support(dist):
            return np.exp(-dist * dist / (2 * sigma * sigma))

        on, side = support(d), 0.0
        for offset in (-SIDE_OFFSET_M, SIDE_OFFSET_M):
            u, k = self._project(H, X + court.NORMALS[::step] * offset)
            ds, vs = self._lookup(u, k, angle)
            side = side + np.where(vs, support(ds), 0.0) * 0.5
        weight, contrast = pixels * visible, on - side
        total, parts, element = np.zeros(len(H)), [], court.ELEMENT_OF[::step]
        for e in range(len(court.NAMES)):
            k = element == e
            W = weight[:, k].sum(1)
            q = (weight[:, k] * contrast[:, k]).sum(1) / np.maximum(W, 1e-6)
            total += np.sqrt(np.minimum(W, ELEMENT_CAP_PX)) * (q - CHANCE)
            if detail:
                parts.append((W, (weight[:, k] * on[:, k]).sum(1) / np.maximum(W, 1e-6), q))
        return (total / SCORE_SCALE, parts) if detail else total / SCORE_SCALE

    def residual_m(self, params: np.ndarray, max_px: float = 12.0) -> tuple[float, float]:
        """(mediana, p90) da distância até a marca mais próxima, em metros, só onde há marca por perto."""
        H = floor_to_image(params, self.size)
        uv, ok = self._project(H, court.POINTS)
        ahead, ok2 = self._project(H, court.POINTS + court.TANGENTS * 0.05)
        side, _ = self._project(H, court.POINTS + court.NORMALS * 0.05)
        delta = (ahead - uv)[0]
        d, visible = self._lookup(uv, ok & ok2, np.arctan2(delta[:, 1], delta[:, 0])[None])
        px_per_m = np.linalg.norm((side - uv)[0], axis=1) / 0.05
        k = visible[0] & (d[0] <= max_px) & (px_per_m > 1)
        if k.sum() < 20:
            return float("nan"), float("nan")
        m = d[0][k] / px_per_m[k]
        return float(np.median(m)), float(np.percentile(m, 90))

    # -------------------------------------------------------------------- refino
    def _bilinear(self, uv, angle, ok):
        x, y = uv[:, 0], uv[:, 1]
        ok = ok & (x >= 0) & (y >= 0) & (x < self.width - 1) & (y < self.height - 1)
        xx, yy = np.where(ok, x, 0), np.where(ok, y, 0)
        i, j = xx.astype(int), yy.astype(int)
        a, c = xx - i, yy - j
        ok &= self.valid[j, i]
        b, D = self._bin(angle), self.distance
        d = (D[b, j, i] * (1 - a) + D[b, j, i + 1] * a) * (1 - c) + (D[b, j + 1, i] * (1 - a) + D[b, j + 1, i + 1] * a) * c
        return d, ok

    def _matching_rim(self, params, rims, max_m: float = 1.5):
        """Aro detectado perto do previsto; uma cesta lateral longe dali não pode puxar o ajuste."""
        if rims is None or not len(rims):
            return None
        from .camera import RIM_XYZ
        z = projection(params, self.size)[0] @ np.r_[RIM_XYZ, 1.0]
        if z[2] <= 0.1:
            return None
        d = np.linalg.norm(rims[:, :2] - z[:2] / z[2], axis=1) * z[2] / params[0]
        i = int(np.argmin(d))
        return rims[i] if d[i] <= max_m else None

    def refine(self, params: np.ndarray, rims: np.ndarray | None = None, caps=(30, 15, 8, 4),
               max_evals: int = 25) -> np.ndarray:
        """Ajuste fino: aproxima a quadra projetada das marcas, do raio maior para o menor."""
        from scipy.optimize import least_squares

        from .camera import RIM_XYZ
        p = np.array(params, dtype=np.float64)
        scale = np.array([self.width * .9, 5, 5, 2, .2, .1, .03])
        rim = self._matching_rim(p, rims)
        for cap in caps:
            def residuals(q, cap=cap):
                H = floor_to_image(q, self.size)
                uv, ok = self._project(H, court.POINTS)
                ahead, ok2 = self._project(H, court.POINTS + court.TANGENTS * 0.05)
                delta = (ahead - uv)[0]
                d, seen = self._bilinear(uv[0], np.arctan2(delta[:, 1], delta[:, 0]), (ok & ok2)[0])
                pixels = np.minimum(np.linalg.norm(delta, axis=1) / 0.05 * court.LENGTHS, 25)
                robust = cap * np.sqrt(1 - np.exp(-np.minimum(d, MAX_DIST) ** 2 / (2 * cap * cap)))
                # fora da imagem custa um pouco: sem isso, sair de cena seria "encaixe perfeito"
                r = np.where(seen, np.sqrt(pixels / 6) * robust, np.sqrt(.3) * cap * .8)
                extra = [q[6] / 0.05 * 8]
                if rim is not None:
                    z = projection(q, self.size)[0] @ np.r_[RIM_XYZ, 1.0]
                    off = (z[:2] / z[2] - rim[:2]) if z[2] > 0.1 else np.full(2, 400.0)
                    extra += list(np.clip(off * 0.3, -40, 40))
                return np.r_[r, extra]
            try:
                p = least_squares(residuals, p, x_scale=scale, diff_step=1e-5, max_nfev=max_evals).x
            except (ValueError, np.linalg.LinAlgError):
                break
        return p


def quick_fit(image: np.ndarray, params: np.ndarray, people=(), reach_px: int = 14, step: int = 4) -> tuple[float, int]:
    """Conferência de ~2 ms: fração das marcas previstas com linha clara a até 4 px.

    Para cada ponto previsto lê um perfil de brilho perpendicular à marca e vê onde
    está o pico. Serve para parar de emitir quando a projeção escorrega num pan
    rápido, antes da verificação completa. Devolve também quantos pontos contaram.
    """
    h, w = image.shape[:2]
    H = floor_to_image(params, (w, h))[0]

    def project(pts):
        q = np.c_[pts, np.ones(len(pts))] @ H.T
        ok = q[:, 2] > 0.3
        return q[:, :2] / np.where(ok, q[:, 2], 1.0)[:, None], ok

    uv, ok = project(court.POINTS[::step])
    ahead, ok2 = project(court.POINTS[::step] + court.TANGENTS[::step] * 0.05)
    t = ahead - uv
    norm = np.linalg.norm(t, axis=1)
    m = reach_px + 2
    ok &= ok2 & (norm > 0.3) & (uv[:, 0] > m) & (uv[:, 1] > m) & (uv[:, 0] < w - m) & (uv[:, 1] < h - m)
    for x1, y1, x2, y2 in people:
        ok &= ~((uv[:, 0] > x1) & (uv[:, 0] < x2) & (uv[:, 1] > y1) & (uv[:, 1] < y2))
    if ok.sum() < 20:
        return 0.0, int(ok.sum())
    uv, n = uv[ok], np.c_[-t[ok, 1], t[ok, 0]] / norm[ok, None]
    offsets = np.arange(-reach_px, reach_px + 1)
    grid = uv[:, None, :] + n[:, None, :] * offsets[None, :, None]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    profile = cv2.remap(gray, grid.astype(np.float32), None, cv2.INTER_LINEAR).astype(np.float32)
    profile = cv2.GaussianBlur(profile, (5, 1), 1.0)
    peak = profile - np.median(profile, axis=1, keepdims=True)
    best = np.abs(offsets[peak.argmax(1)])
    clear = peak.max(1) > 12
    return float((clear & (best <= 4)).sum() / max(len(best), 1)), int(len(best))
