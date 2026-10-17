"""Avaliação de uma homografia com pontos de referência independentes (holdout).

Regra herdada dos testes da equipe (Thiago, Chaves): medir o erro em METROS
em pontos que NÃO foram usados para calcular H. O erro nos próprios pontos de
calibração é sempre otimista.
"""

from dataclasses import dataclass
from typing import Dict, List, Sequence

import numpy as np

from .projection import project_points


@dataclass
class HoldoutReport:
    names: List[str]
    errors_m: np.ndarray  # (N,)

    def summary(self) -> Dict[str, float]:
        e = self.errors_m
        return {
            "count": int(len(e)),
            "mean": float(e.mean()),
            "median": float(np.median(e)),
            "rmse": float(np.sqrt(np.mean(e ** 2))),
            "p90": float(np.percentile(e, 90)),
            "max": float(e.max()),
        }


def evaluate_holdout(
    H_m: np.ndarray,
    image_px: Sequence[Sequence[float]],
    court_m: Sequence[Sequence[float]],
    names: Sequence[str] = (),
) -> HoldoutReport:
    """Erro (m) entre H(image_px) e a posição real conhecida `court_m` de cada referência.

    `H_m` vai de pixels da imagem para metros. Se a sua H termina em pixels
    táticos, divida antes: `np.diag([1/ppm, 1/ppm, 1]) @ H`.
    """
    src = np.asarray(image_px, dtype=np.float64)
    truth = np.asarray(court_m, dtype=np.float64)
    if src.shape != truth.shape or src.ndim != 2 or src.shape[1] != 2 or len(src) == 0:
        raise ValueError("image_px e court_m precisam ser listas não vazias de pares [x, y] do mesmo tamanho")
    projected = project_points(H_m, src)
    if not np.isfinite(projected).all():
        raise ValueError("A homografia gerou projeção não finita")
    labels = list(names) or [str(i + 1) for i in range(len(src))]
    return HoldoutReport(names=labels, errors_m=np.linalg.norm(projected - truth, axis=1))
