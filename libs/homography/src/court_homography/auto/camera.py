"""Câmera física: 7 números em vez das 8 incógnitas livres de uma homografia.

Uma homografia livre aceita formas que nenhuma câmera produz (quadra espelhada,
câmera debaixo do chão). Com a câmera física a busca fica restrita a vistas
possíveis, e a mesma câmera prevê onde o aro (3,05 m de altura) deve aparecer:
uma conferência que não usa as linhas do chão.

Sistema da quadra, em metros: x ao longo da linha de fundo (0 a 15), y da linha
de fundo para o meio da quadra e z PARA BAIXO (mão direita). O aro fica em z = -3,05.

Convenção de pixels: imagem de trabalho com 1280 px de largura (`WORK_WIDTH`),
pixels quadrados, centro óptico no meio da imagem e sem distorção de lente.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

WORK_WIDTH = 1280
RIM_XYZ = np.array([7.5, 1.575, -3.05])
# f, x, y, altura, yaw, tilt, roll
N_PARAMS = 7


def rotation(yaw, tilt, roll) -> np.ndarray:
    """Linhas = direita, baixo e frente da câmera, no sistema da quadra. Aceita vetores."""
    yaw, tilt, roll = np.broadcast_arrays(yaw, tilt, roll)
    cy, sy, ct, st = np.cos(yaw), np.sin(yaw), np.cos(tilt), np.sin(tilt)
    forward = np.stack([ct * cy, ct * sy, st], -1)
    right = np.stack([-sy, cy, np.zeros_like(cy)], -1)
    # frente x direita, escrito por extenso (np.cross domina o tempo da busca)
    down = np.stack([-st * cy, -st * sy, ct], -1)
    c, s = np.cos(roll)[..., None], np.sin(roll)[..., None]
    return np.stack([c * right + s * down, -s * right + c * down, forward], -2)


def projection(params: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Matrizes 3x4 (N, 3, 4) de um lote de câmeras (N, 7)."""
    params = np.atleast_2d(np.asarray(params, dtype=np.float64))
    f, x, y, height, yaw, tilt, roll = params.T
    R = rotation(yaw, tilt, roll)
    center = np.stack([x, y, -height], -1)
    K = np.zeros((len(params), 3, 3))
    K[:, 0, 0] = K[:, 1, 1] = f
    K[:, 0, 2], K[:, 1, 2], K[:, 2, 2] = size[0] / 2.0, size[1] / 2.0, 1.0
    return K @ np.concatenate([R, -(R @ center[..., None])], -1)


def floor_to_image(params: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    return projection(params, size)[:, :, [0, 1, 3]]


@dataclass(frozen=True)
class Camera:
    params: np.ndarray
    size: tuple[int, int]  # (largura, altura) da imagem de trabalho

    @property
    def image_to_court(self) -> np.ndarray:
        """Homografia imagem de trabalho -> quadra em metros."""
        G = np.linalg.inv(floor_to_image(self.params, self.size)[0])
        return G / G[2, 2]

    def homography_for(self, frame_size: tuple[int, int]) -> np.ndarray:
        """Homografia para o frame original (que pode ter outra resolução)."""
        sx, sy = self.size[0] / frame_size[0], self.size[1] / frame_size[1]
        G = self.image_to_court @ np.diag([sx, sy, 1.0])
        return G / G[2, 2]

    def project(self, xyz: np.ndarray) -> np.ndarray:
        """Pontos 3D da quadra (N, 3) -> pixels (N, 2); NaN atrás da câmera."""
        xyz = np.atleast_2d(np.asarray(xyz, dtype=np.float64))
        q = np.c_[xyz, np.ones(len(xyz))] @ projection(self.params, self.size)[0].T
        out = np.full((len(xyz), 2), np.nan)
        ok = q[:, 2] > 0.1
        out[ok] = q[ok, :2] / q[ok, 2:]
        return out

    def rim(self) -> tuple[np.ndarray, float]:
        """Centro previsto do aro em pixels e quantos pixels valem 1 m nessa distância."""
        q = projection(self.params, self.size)[0] @ np.r_[RIM_XYZ, 1.0]
        if q[2] <= 0.1:
            return np.array([np.nan, np.nan]), 0.0
        return q[:2] / q[2], float(self.params[0] / q[2])

    def footprint(self, court_size: tuple[float, float] = (15.0, 11.0), step: float = 0.5) -> np.ndarray:
        """Pontos da área de jogo (metros) que aparecem dentro da imagem."""
        xs, ys = np.meshgrid(np.arange(0, court_size[0] + 1e-6, step), np.arange(0, court_size[1] + 1e-6, step))
        pts = np.c_[xs.ravel(), ys.ravel()]
        uv = self.project(np.c_[pts, np.zeros(len(pts))])
        inside = np.isfinite(uv).all(1) & (uv >= 0).all(1) & (uv < np.array(self.size)).all(1)
        return pts[inside]

    def describe(self) -> dict:
        f, x, y, h, yaw, tilt, roll = (float(v) for v in self.params)
        fov = float(np.degrees(2 * np.arctan(self.size[0] / 2 / f)))
        return {"x_m": round(x, 2), "y_m": round(y, 2), "altura_m": round(h, 2), "campo_de_visao_graus": round(fov, 1),
                "yaw_graus": round(float(np.degrees(yaw)), 1), "tilt_graus": round(float(np.degrees(tilt)), 1),
                "roll_graus": round(float(np.degrees(roll)), 2)}


def disagreement_m(a: Camera, b: Camera) -> float:
    """Maior diferença em metros entre duas câmeras, nos pixels em que `a` vê a quadra."""
    pts = a.footprint(step=1.0)
    if len(pts) < 4:
        return float("inf")
    uv = a.project(np.c_[pts, np.zeros(len(pts))])
    q = np.c_[uv, np.ones(len(uv))] @ b.image_to_court.T
    with np.errstate(all="ignore"):
        other = q[:, :2] / q[:, 2:]
    if not np.isfinite(other).all():
        return float("inf")
    return float(np.percentile(np.linalg.norm(other - pts, axis=1), 95))


def camera_from_homography(image_to_court: np.ndarray, size: tuple[int, int],
                           start: np.ndarray | None = None) -> tuple[Camera, float]:
    """Câmera física mais próxima de uma homografia. Devolve também o resíduo p95 em pixels.

    Um resíduo alto quer dizer que a homografia não corresponde a nenhuma câmera
    sem distorção: lente grande-angular ou pontos marcados no lugar errado.
    """
    from scipy.optimize import least_squares

    Hi = np.linalg.inv(image_to_court)
    xs, ys = np.meshgrid(np.linspace(0, 15, 9), np.linspace(0, 11, 7))
    pts = np.c_[xs.ravel(), ys.ravel()]
    q = np.c_[pts, np.ones(len(pts))] @ Hi.T
    q *= np.sign(np.median(q[:, 2])) or 1.0
    ok = q[:, 2] > 1e-9
    uv = q[:, :2] / np.where(ok, q[:, 2], 1.0)[:, None]
    lim = np.array(size)
    ok &= (uv > -0.2 * lim).all(1) & (uv < 1.2 * lim).all(1)
    if ok.sum() < 6:
        raise ValueError("a homografia mostra pouca quadra dentro da imagem")
    uv = uv[ok]
    Xh = np.c_[pts[ok], np.zeros(ok.sum()), np.ones(ok.sum())]

    def residuals(p):
        z = Xh @ projection(p, size)[0].T
        w = np.where(np.abs(z[:, 2:]) < 1e-3, 1e-3, z[:, 2:])
        return np.clip(z[:, :2] / w - uv, -2000, 2000).ravel()

    if start is not None:
        starts = [np.asarray(start, dtype=np.float64)]
    else:
        starts = [np.array([size[0] * 0.9, 7.5 - d * np.cos(yaw), 5 - d * np.sin(yaw), 4.0, yaw, 0.3, 0.0])
                  for yaw in np.linspace(0, 2 * np.pi, 12, endpoint=False) for d in (9, 18)]
    best = None
    for p0 in starts:
        r = least_squares(residuals, p0, loss="soft_l1", x_scale=[300, 3, 3, 1, .2, .1, .05], max_nfev=200)
        if best is None or r.cost < best.cost:
            best = r
    if best.x[3] <= 0 or best.x[0] <= 0:
        raise ValueError("homografia espelhada: só uma câmera abaixo do chão veria a quadra assim")
    err = np.linalg.norm(residuals(best.x).reshape(-1, 2), axis=1)
    return Camera(best.x, size), float(np.percentile(err, 95))
