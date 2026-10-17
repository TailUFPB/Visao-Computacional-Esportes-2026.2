"""Homografia a partir de pontos, linhas e arcos marcados à mão.

Com câmera em ângulo, os cantos da quadra costumam ficar fora da imagem.
Por isso, além de keypoints (posição exata conhecida), a calibração aceita
cliques em qualquer lugar ao longo de uma linha ou arco conhecido. Cada um
desses cliques diz "este pixel está em algum lugar desta linha".

Resolução em duas etapas:
1. DLT linear com pontos e linhas (normalização de Hartley).
2. Refinamento não linear (scipy least_squares) minimizando os erros em
   metros de pontos, linhas e arcos.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np
from scipy.optimize import least_squares

from .court_model import HalfCourtModel

Pixel = Tuple[float, float]


@dataclass
class CalibrationObservations:
    points: Dict[int, Pixel] = field(default_factory=dict)       # keypoint id -> pixel
    lines: Dict[str, List[Pixel]] = field(default_factory=dict)  # nome da linha -> pixels sobre ela
    arcs: Dict[str, List[Pixel]] = field(default_factory=dict)   # nome do arco -> pixels sobre ele

    @classmethod
    def from_json(cls, data: dict) -> "CalibrationObservations":
        return cls(
            points={int(p["id"]): (float(p["u"]), float(p["v"])) for p in data.get("points", [])},
            lines={l["name"]: [tuple(map(float, uv)) for uv in l["pixels"]] for l in data.get("lines", [])},
            arcs={a["name"]: [tuple(map(float, uv)) for uv in a["pixels"]] for a in data.get("arcs", [])},
        )

    def to_json(self) -> dict:
        return {
            "points": [{"id": int(i), "u": float(u), "v": float(v)} for i, (u, v) in sorted(self.points.items())],
            "lines": [{"name": n, "pixels": [[float(u), float(v)] for u, v in px]} for n, px in self.lines.items() if px],
            "arcs": [{"name": n, "pixels": [[float(u), float(v)] for u, v in px]} for n, px in self.arcs.items() if px],
        }

    def constraint_count(self) -> int:
        """Restrições independentes para a parte linear (precisa de >= 8).

        Ponto = 2. Linha = 1 por clique, no máximo 2 (uma reta tem 2 graus de liberdade).
        Arcos só entram no refinamento.
        """
        return 2 * len(self.points) + sum(min(2, len(px)) for px in self.lines.values())

    def total(self) -> int:
        return len(self.points) + sum(len(p) for p in self.lines.values()) + sum(len(p) for p in self.arcs.values())


@dataclass
class CalibrationResult:
    H: np.ndarray                    # imagem -> pixels táticos (o que o pipeline usa)
    rms_m: float                     # erro RMS em metros de todas as observações
    errors_m: Dict[Tuple[str, object], float]  # ("point", id) / ("line", nome) / ("arc", nome) -> pior erro


def _normalization(pts: np.ndarray) -> np.ndarray:
    """Transformação de Hartley: centro na origem e distância média sqrt(2)."""
    c = pts.mean(axis=0)
    d = np.mean(np.linalg.norm(pts - c, axis=1))
    s = np.sqrt(2) / d if d > 1e-9 else 1.0
    return np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1]], dtype=np.float64)


def _h(p) -> np.ndarray:
    return np.array([p[0], p[1], 1.0], dtype=np.float64)


def _line_through(p1, p2) -> np.ndarray:
    L = np.cross(_h(p1), _h(p2))
    return L / np.linalg.norm(L[:2])  # normalizada: L·(x,y,1) = distância com sinal


def _linear_solve(obs: CalibrationObservations, court: HalfCourtModel) -> np.ndarray:
    """DLT com pontos e linhas. Retorna G: imagem -> metros."""
    img_all = list(obs.points.values()) + [uv for px in obs.lines.values() for uv in px]
    court_all = [court.keypoints_m[i] for i in obs.points] + [p for n in obs.lines for p in court.lines_m[n]]
    T_img = _normalization(np.array(img_all, dtype=np.float64))
    T_c = _normalization(np.array(court_all, dtype=np.float64))
    T_c_inv_T = np.linalg.inv(T_c).T

    rows = []
    for kp_id, uv in obs.points.items():
        x = T_img @ _h(uv)
        X = T_c @ _h(court.keypoints_m[kp_id])
        # X × (G x) = 0  ->  2 equações lineares nos 9 elementos de G
        rows.append(np.concatenate([np.zeros(3), -X[2] * x, X[1] * x]))
        rows.append(np.concatenate([X[2] * x, np.zeros(3), -X[0] * x]))
    for name, pixels in obs.lines.items():
        L = T_c_inv_T @ _line_through(*court.lines_m[name])
        for uv in pixels:
            x = T_img @ _h(uv)
            rows.append(np.kron(L, x))  # L^T G x = 0

    A = np.array(rows)
    _, S, Vt = np.linalg.svd(A)
    # Precisa de posto 8: o 8º valor singular não pode ser ~0 (senão há mais de uma perspectiva possível)
    if len(S) < 8 or S[7] < 1e-3 * S[0]:
        raise ValueError(
            "Marcacoes ambiguas (ex.: pontos todos na mesma linha). "
            "Marque elementos em outras partes da quadra."
        )
    Gn = Vt[-1].reshape(3, 3)
    G = np.linalg.inv(T_c) @ Gn @ T_img
    return G / G[2, 2]


def _residuals(G: np.ndarray, obs: CalibrationObservations, court: HalfCourtModel):
    """Resíduos em metros e o índice de cada observação."""
    res, owners = [], []

    def project(uv):
        p = G @ _h(uv)
        return p[:2] / p[2]

    for kp_id, uv in obs.points.items():
        d = project(uv) - np.array(court.keypoints_m[kp_id])
        res.extend(d)
        owners.extend([("point", kp_id)] * 2)
    for name, pixels in obs.lines.items():
        L = _line_through(*court.lines_m[name])
        for uv in pixels:
            res.append(float(L @ _h(project(uv))))
            owners.append(("line", name))
    for name, pixels in obs.arcs.items():
        (cx, cy), r, _, _ = court.arcs_m[name]
        for uv in pixels:
            res.append(float(np.linalg.norm(project(uv) - np.array([cx, cy])) - r))
            owners.append(("arc", name))
    return np.array(res), owners


def solve_homography(obs: CalibrationObservations, court: HalfCourtModel) -> CalibrationResult:
    if obs.constraint_count() < 8:
        raise ValueError(
            # Sem acentos: a mensagem também aparece na janela do OpenCV
            "Poucos dados: marque 4 pontos, ou pontos + linhas "
            "(ponto = 2, cada linha conta ate 2 cliques)."
        )

    G0 = _linear_solve(obs, court)

    def fun(g):
        return _residuals(np.append(g, 1.0).reshape(3, 3), obs, court)[0]

    sol = least_squares(fun, G0.flatten()[:8], method="lm" if len(fun(G0.flatten()[:8])) >= 8 else "trf")
    G = np.append(sol.x, 1.0).reshape(3, 3)

    # Todos os pixels observados precisam estar "na frente" da câmera (mesmo sinal de w)
    img_all = list(obs.points.values()) + [uv for d in (obs.lines, obs.arcs) for px in d.values() for uv in px]
    w = np.array([(G @ _h(uv))[2] for uv in img_all])
    if not (np.all(w > 0) or np.all(w < 0)) or abs(np.linalg.det(G)) < 1e-12:
        raise ValueError("Perspectiva invalida: confira se os elementos foram marcados nos lugares certos.")

    res, owners = _residuals(G, obs, court)
    errors: Dict[Tuple[str, object], float] = {}
    point_err = {}
    for r, owner in zip(res, owners):
        if owner[0] == "point":
            point_err[owner] = point_err.get(owner, 0.0) + r * r
        else:
            errors[owner] = max(errors.get(owner, 0.0), abs(float(r)))
    errors.update({k: float(np.sqrt(v)) for k, v in point_err.items()})
    rms = float(np.sqrt(np.mean(res ** 2) * (len(res) / max(obs.total(), 1))))

    S = np.diag([court.px_per_m, court.px_per_m, 1.0])
    return CalibrationResult(H=S @ G, rms_m=rms, errors_m=errors)


def load_calibration(path, px_per_m: float = 20.0) -> Tuple[CalibrationResult, HalfCourtModel]:
    """Lê um JSON salvo pelo calibrador (pontos, linhas, arcos e "court_template") e resolve H.

    Atalho para o caso comum: `result, court = load_calibration("jogo.json")`.
    """
    import json

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    court = HalfCourtModel(data.get("court_template", "half"), px_per_m=px_per_m)
    return solve_homography(CalibrationObservations.from_json(data), court), court
