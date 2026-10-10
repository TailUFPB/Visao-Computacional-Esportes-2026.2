"""Mede uma calibração em cliques de conferência que não entraram no ajuste.

A calibração (scripts/calibrate_3x3_court.py) reporta o erro dos próprios
cliques usados no ajuste. Aqui, um segundo conjunto de cliques, feito à parte
sobre as linhas e arcos pintados (mesmo calibrador, com --out em outro
arquivo), é projetado pela calibração original e comparado, em metros, com a
linha onde cada clique deveria cair.

O número mistura erro da calibração e erro de clique, e supõe as dimensões
oficiais da quadra.

Uso:
    python scripts/check_calibration_holdout.py --calibration assets/calibration/jogo.json \
        --holdout assets/calibration/conferencia/jogo.json
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.homography.court_calibration import CalibrationObservations, _residuals, solve_homography  # noqa: E402
from src.homography.half_court import HalfCourtModel  # noqa: E402


def holdout_errors(calibration: dict, holdout: dict) -> dict:
    """Erro absoluto (m) de cada clique de conferência sob a calibração original, por elemento."""
    court = HalfCourtModel(calibration["court_template"])
    H = solve_homography(CalibrationObservations.from_json(calibration), court).H
    G = np.diag([1.0 / court.px_per_m, 1.0 / court.px_per_m, 1.0]) @ H  # imagem -> metros

    residuals, owners = _residuals(G, CalibrationObservations.from_json(holdout), court)
    errors = {}
    point_sq = {}
    for value, owner in zip(residuals, owners):
        if owner[0] == "point":  # ponto tem dois resíduos (x e y): vira uma distância
            point_sq[owner] = point_sq.get(owner, 0.0) + float(value) ** 2
        else:
            errors.setdefault(f"{owner[0]}: {owner[1]}", []).append(abs(float(value)))
    for owner, sq in point_sq.items():
        errors[f"{owner[0]}: {owner[1]}"] = [float(np.sqrt(sq))]
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--calibration", required=True, help="Calibração a conferir")
    parser.add_argument("--holdout", required=True, help="Cliques de conferência (JSON do mesmo calibrador)")
    args = parser.parse_args()

    with open(args.calibration, encoding="utf-8") as f:
        calibration = json.load(f)
    with open(args.holdout, encoding="utf-8") as f:
        holdout = json.load(f)
    if calibration["court_template"] != holdout["court_template"]:
        raise SystemExit("Calibração e conferência usam modelos de quadra diferentes.")

    errors = holdout_errors(calibration, holdout)
    values = np.array([e for group in errors.values() for e in group])
    print(f"{len(values)} cliques de conferência")
    print(f"  mediana {np.median(values) * 100:.1f} cm | média {values.mean() * 100:.1f} cm | "
          f"p90 {np.percentile(values, 90) * 100:.1f} cm | pior {values.max() * 100:.1f} cm")
    for name, group in sorted(errors.items(), key=lambda kv: -max(kv[1])):
        print(f"  {name:32s} n={len(group):2d}  mediana {np.median(group) * 100:5.1f} cm  pior {max(group) * 100:5.1f} cm")


if __name__ == "__main__":
    main()
