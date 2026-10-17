"""Compara métodos de calibração nos mesmos cliques de conferência (issue #23).

Métodos, todos produzindo ``camera_to_world`` (pixel -> metros, x 0-15 ao longo
da linha de fundo, y 0-11, cesta em (7,5; 1,575)):

- ``carlos``: solver de pontos + linhas + arcos (``src/homography/court_calibration.py``)
  sobre os cliques salvos em ``assets/calibration/<jogo>.json``;
- ``pontos``: só os pontos clicados, ``cv2.findHomography`` (núcleo do método do
  tuner do Marco, sem a etapa interativa de ajuste);
- ``thiago_auto``: garrafão amarelo automático + refinamento por linhas brancas;
- ``carlos_mais_linhas``: a do Carlos refinada pelas linhas brancas do Thiago.

O erro é medido nos cliques de ``assets/calibration/conferencia/<jogo>.json``,
que não entraram em nenhum ajuste: em metros (distância ao elemento oficial,
como ``scripts/check_calibration_holdout.py``) e em pixels (distância do clique
ao elemento oficial projetado na imagem).

Uso:
    .venv/bin/python experiments/homography_improvement/task4/calibration_compare.py
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE.parent))

from src.homography.court_calibration import CalibrationObservations, _residuals, solve_homography  # noqa: E402
from src.homography.half_court import HalfCourtModel  # noqa: E402

GAMES = {
    'Paulista_E2': 'Paulista_E2_DRIBLE_CERTO_IFC_vs_UNIMED_COHAB',
    'Paulista_Final': 'Paulista_Final_Jogo_00h25_BRANCO_vs_AZUL',
}


def court_model(calib):
    return HalfCourtModel(str(ROOT / calib.get('court_template', 'assets/court_3x3_fiba.json')))


def carlos_camera_to_world(calib):
    court = court_model(calib)
    H = solve_homography(CalibrationObservations.from_json(calib), court).H
    G = np.diag([1 / court.px_per_m, 1 / court.px_per_m, 1.]) @ H
    return G / G[2, 2]


def points_only_camera_to_world(calib):
    court = court_model(calib)
    obs = CalibrationObservations.from_json(calib)
    ids = sorted(obs.points)
    if len(ids) < 4:
        raise ValueError(f'só {len(ids)} pontos clicados; o método por pontos precisa de 4')
    src = np.float32([obs.points[i] for i in ids])
    dst = np.float32([court.keypoints_m[i] for i in ids])
    G, _ = cv2.findHomography(src, dst, 0)
    return G / G[2, 2]


def _image_point(G_inv, xy):
    p = G_inv @ np.array([xy[0], xy[1], 1.])
    return p[:2] / p[2]


def _summary(values):
    values = np.asarray(values, float)
    return {'n': int(values.size), 'mediana': float(np.median(values)), 'media': float(values.mean()),
            'max': float(values.max())}


def holdout_errors(G, holdout, court):
    """Erro de cada clique de conferência sob ``G`` (pixel -> metros), em m e em px."""
    obs = CalibrationObservations.from_json(holdout)
    residuals, owners = _residuals(G, obs, court)
    metres = []
    point_sq = {}
    for value, owner in zip(residuals, owners):
        if owner[0] == 'point':
            point_sq[owner] = point_sq.get(owner, 0.) + value * value
        else:
            metres.append(abs(float(value)))
    metres += [float(np.sqrt(v)) for v in point_sq.values()]

    G_inv = np.linalg.inv(G)
    pixels = []
    for kp, uv in obs.points.items():
        pixels.append(float(np.linalg.norm(_image_point(G_inv, court.keypoints_m[kp]) - np.array(uv))))
    for name, clicks in obs.lines.items():
        a, b = (_image_point(G_inv, p) for p in court.lines_m[name])
        direction = (b - a) / np.linalg.norm(b - a)
        normal = np.array([-direction[1], direction[0]])
        pixels += [abs(float((np.array(uv) - a) @ normal)) for uv in clicks]
    for name, clicks in obs.arcs.items():
        (cx, cy), r, _, _ = court.arcs_m[name]
        t = np.linspace(0, 2 * np.pi, 20000)  # passo de ~2 mm no arco de 6,75 m
        ring = np.c_[cx + r * np.cos(t), cy + r * np.sin(t), np.ones_like(t)] @ G_inv.T
        curve = ring[:, :2] / ring[:, 2:]
        pixels += [float(np.min(np.linalg.norm(curve - np.array(uv), axis=1))) for uv in clicks]
    return {'m': _summary(metres), 'px': _summary(pixels)}


def median_frame(video, samples=40):
    cap = cv2.VideoCapture(str(video))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = []
    for index in np.linspace(0, total - 1, samples).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
        ok, im = cap.read()
        if ok:
            frames.append(im)
    cap.release()
    if not frames:
        raise RuntimeError(f'sem frames em {video}')
    return np.median(frames, axis=0).astype(np.uint8)


def compare_game(key, name):
    calib = json.loads((ROOT / f'assets/calibration/{name}.json').read_text())
    holdout = json.loads((ROOT / f'assets/calibration/conferencia/{key}.json').read_text())
    court = court_model(calib)
    image = median_frame(ROOT / calib['video'])
    from line_refinement import refine
    from paint_calibration import yellow_lane

    methods = {}

    def attempt(label, build):
        try:
            G = build()
            methods[label] = {'camera_to_world': G.tolist(), 'conferencia': holdout_errors(G, holdout, court),
                              'ajuste': holdout_errors(G, calib, court)}
        except Exception as error:  # noqa: BLE001 - falha do método é resultado
            methods[label] = {'falhou': f'{type(error).__name__}: {error}'}

    carlos = carlos_camera_to_world(calib)
    attempt('carlos', lambda: carlos)
    attempt('pontos', lambda: points_only_camera_to_world(calib))
    attempt('thiago_auto', lambda: refine(image, yellow_lane(image)[0], 11)[0])
    attempt('carlos_mais_linhas', lambda: refine(image, carlos, 11)[0])
    return {'video': calib['video'], 'cliques_ajuste': CalibrationObservations.from_json(calib).total(),
            'cliques_conferencia': CalibrationObservations.from_json(holdout).total(), 'metodos': methods}


def main():
    report = {key: compare_game(key, name) for key, name in GAMES.items()}
    dest = ROOT.parents[1] / 'docs/relatorios/chaves/task4/calibracao.json'
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    for key, game in report.items():
        for label, result in game['metodos'].items():
            if 'falhou' in result:
                print(f'{key:15s} {label:20s} FALHOU {result["falhou"]}')
            else:
                c = result['conferencia']
                print(f'{key:15s} {label:20s} conferencia mediana {c["m"]["mediana"]*100:5.1f} cm '
                      f'{c["px"]["mediana"]:5.1f} px | max {c["m"]["max"]*100:5.1f} cm {c["px"]["max"]:5.1f} px')


if __name__ == '__main__':
    main()
