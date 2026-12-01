"""Marcas da quadra usadas como evidência, em metros.

Só entram marcas que todo piso de basquete tem (oficial 3x3 e meia quadra de
5x5). Ficam fora a linha central e o círculo central: a distância delas até a
linha de fundo muda de ginásio para ginásio (na LPB as outras marcas apontam
para ~13 m, e não 14 m) e prender o ajuste a elas entorta o resto da quadra.
"""

from __future__ import annotations

import numpy as np

STEP_M = 0.15
# Coordenadas usadas para casar retas da imagem com retas da quadra
LINES_X = np.array([0.0, 5.05, 9.95, 15.0])
LINES_Y = np.array([0.0, 5.8, 11.0, 14.0])


def _segment(a, b):
    a, b = np.float64(a), np.float64(b)
    length = np.linalg.norm(b - a)
    n = max(2, int(length / STEP_M))
    t = (np.arange(n) + 0.5) / n
    return a + (b - a) * t[:, None], np.tile((b - a) / length, (n, 1)), np.full(n, length / n)


def _arc(center, radius, start_deg, end_deg):
    a0, a1 = np.radians([start_deg, end_deg])
    n = int(radius * (a1 - a0) / STEP_M)
    t = a0 + (a1 - a0) * (np.arange(n) + 0.5) / n
    return (np.array(center) + radius * np.c_[np.cos(t), np.sin(t)], np.c_[-np.sin(t), np.cos(t)],
            np.full(n, radius * (a1 - a0) / n))


ELEMENTS = {
    "linha de fundo": _segment((0, 0), (15, 0)),
    "lateral esq": _segment((0, 0), (0, 11)),
    "lateral dir": _segment((15, 0), (15, 11)),
    "garrafao esq": _segment((5.05, 0), (5.05, 5.8)),
    "garrafao dir": _segment((9.95, 0), (9.95, 5.8)),
    "lance livre": _segment((5.05, 5.8), (9.95, 5.8)),
    "reta do arco esq": _segment((.9, 0), (.9, 2.99)),
    "reta do arco dir": _segment((14.1, 0), (14.1, 2.99)),
    "arco": _arc((7.5, 1.575), 6.75, 12.1, 167.9),
}
NAMES = list(ELEMENTS)
POINTS = np.concatenate([e[0] for e in ELEMENTS.values()])
TANGENTS = np.concatenate([e[1] for e in ELEMENTS.values()])
LENGTHS = np.concatenate([e[2] for e in ELEMENTS.values()])
ELEMENT_OF = np.concatenate([np.full(len(e[0]), i) for i, e in enumerate(ELEMENTS.values())])
NORMALS = np.c_[-TANGENTS[:, 1], TANGENTS[:, 0]]
