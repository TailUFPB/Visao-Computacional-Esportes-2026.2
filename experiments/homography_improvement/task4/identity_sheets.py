"""Folhas para anotar identidades às cegas: só detecções, nada do tracker.

Para cada instante fixo do trecho, grava o frame inteiro com o índice de cada
detecção (conf >= 0,4) e uma faixa com os recortes ampliados. A anotação vira
``task4/references/<trecho>.json`` no formato do Thiago
(``frame``, ``detection_index``, ``person``).

Uso:
    .venv/bin/python experiments/homography_improvement/task4/identity_sheets.py outputs/task4/<trecho>
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
FRAMES = [300, 352, 405, 457, 510]  # mesmos instantes de run_game.SHEET_FRAMES


def main(out):
    out = Path(out)
    rows = [json.loads(line) for line in (out / 'cache/detections.jsonl').read_text().splitlines()]
    video = ROOT / 'videos/paulista/trechos' / f'{out.name}.mp4'
    dest = out / 'sheets'
    dest.mkdir(exist_ok=True)
    cap = cv2.VideoCapture(str(video))
    index = 0
    while index <= max(FRAMES):
        ok, im = cap.read()
        if not ok:
            break
        if index in FRAMES:
            board = im.copy()
            cells = []
            for j, d in enumerate(rows[index]['detections']):
                if d[4] < .4:
                    continue
                x1, y1, x2, y2 = (int(v) for v in d[:4])
                cv2.rectangle(board, (x1, y1), (x2, y2), (0, 255, 255), 1)
                cv2.putText(board, str(j), (x1, max(12, y1 - 3)), cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 0, 0), 3)
                cv2.putText(board, str(j), (x1, max(12, y1 - 3)), cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 255, 255), 1)
                piece = im[max(0, y1):y2, max(0, x1):x2]
                if not piece.size:
                    continue
                cell = np.full((300, 160, 3), 235, np.uint8)
                scale = min(150 / piece.shape[1], 265 / piece.shape[0])
                small = cv2.resize(piece, None, fx=scale, fy=scale)
                cell[30:30 + small.shape[0], 5:5 + small.shape[1]] = small
                cv2.putText(cell, f'det {j}', (5, 22), cv2.FONT_HERSHEY_SIMPLEX, .6, (20, 20, 20), 2)
                cells.append(cell)
            strip = np.hstack(cells) if cells else np.full((300, 160, 3), 235, np.uint8)
            width = max(board.shape[1], strip.shape[1])
            pad = lambda a: np.pad(a, ((0, 0), (0, width - a.shape[1]), (0, 0)), constant_values=235)  # noqa: E731
            cv2.imwrite(str(dest / f'frame_{index:04d}.jpg'), np.vstack([pad(board), pad(strip)]))
        index += 1
    cap.release()


if __name__ == '__main__':
    main(sys.argv[1])
