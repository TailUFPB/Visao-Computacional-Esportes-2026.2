"""Vídeo de demonstração: tracking com as linhas da quadra projetadas pela homografia sobre a câmera.

O vídeo padrão do tracking (``run_game.py render``) só usa a homografia no minimapa. Aqui as
linhas da quadra oficial são desenhadas sobre a imagem em cada frame, para mostrar a calibração.

Uso:
    .venv/bin/python experiments/homography_improvement/task4/render_overlay.py \\
        <trecho> <config.json> <tracking.jsonl> <saida.mp4> [título]
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE.parent))

import game_config  # noqa: E402
from broadcast_replay import render_row  # noqa: E402
from geometry import court_curves  # noqa: E402

LINE_BGR = (60, 20, 235)


def dense(curve, n=60):
    points = []
    for a, b in zip(curve[:-1], curve[1:]):
        points += list(np.linspace(a, b, n, endpoint=False))
    return np.array(points + [curve[-1]])


def draw_court(im, camera_to_world, curves):
    inv = np.linalg.inv(np.array(camera_to_world))
    inv = inv * np.sign((inv @ [7.5, 5.5, 1])[2])  # a escala da homografia pode vir negativa
    layer = im.copy()
    for c in curves:
        p = np.c_[c, np.ones(len(c))] @ inv.T
        keep = p[:, 2] > 1e-6
        px = (p[keep, :2] / p[keep, 2:]).round().astype(np.int32)
        cv2.polylines(layer, [px], False, LINE_BGR, 3, cv2.LINE_AA)
    return cv2.addWeighted(layer, .75, im, .25, 0)


def main(segment, config, tracking, out, title=None):
    game_config.activate(game_config.load(config))
    curves = [dense(c) if len(c) < 10 else c for c in court_curves(11)]
    rows = [json.loads(line) for line in Path(tracking).read_text().splitlines()]
    cap = cv2.VideoCapture(str(ROOT / 'videos/paulista/trechos' / f'{segment}.mp4'))
    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*'mp4v'), 15, (1560, 540))
    trails = {}
    try:
        for row in rows:
            ok, im = cap.read()
            if not ok:
                break
            if row['camera_to_world'] is not None:
                im = draw_court(im, row['camera_to_world'], curves)
            writer.write(render_row(im, row, title or f"{game_config.active()['name']}: linhas da quadra pela homografia", trails))
    finally:
        writer.release()
        cap.release()


if __name__ == '__main__':
    main(*sys.argv[1:])
