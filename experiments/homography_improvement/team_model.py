"""Time por agrupamento de cor ajustado no próprio vídeo (rodada 2 da Task 4).

Alternativa às regras HSV fixas de ``game_config.classify``. Usa o
``TeamClassifierColor`` do Carlos (histograma Lab do tronco, KMeans), como a
Sarah faz no ``main_3x3.py``, mas sem fundo no recorte:

- ``mask: seg``: recorte mascarado pela segmentação YOLO26m-seg;
- ``mask: pose``: só o tronco, polígono ombros-quadris da pose já em cache.

Modo híbrido (padrão): a arbitragem sai pela regra de cor da config (verde) e
os 2 grupos de cor são ajustados só entre os demais, então não é preciso
escolher 2 ou 3 grupos por jogo. O ajuste é sem rótulo, com recortes do
próprio trecho. Grava ``cache/teams_<mask>.jsonl``: por frame, ``[time, confiança]``
para cada detecção, na ordem de ``cache/detections.jsonl``.

Config (``team_model`` no JSON do jogo)::

    {"light": "white", "dark": "black", "mask": "pose", "min_confidence": 0.0}
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

import game_config  # noqa: E402
from geometry import project  # noqa: E402

SHOULDERS_HIPS = [5, 6, 12, 11]  # COCO: ombro esq., ombro dir., quadril dir., quadril esq.
FIT_STEP = 15


def torso_crop(im, box, keypoints):
    """Tronco pelo polígono ombros-quadris; sem pose confiável, faixa central da caixa."""
    x1, y1, x2, y2 = (int(round(v)) for v in box[:4])
    x1, y1 = max(0, x1), max(0, y1)
    patch = im[y1:y2, x1:x2]
    if not patch.size:
        return patch
    points = None
    if keypoints is not None:
        k = np.asarray([[np.nan if v is None else v for v in p] for p in keypoints], float)
        if len(k) > 12 and np.all(k[SHOULDERS_HIPS, 2] >= .3):
            points = k[SHOULDERS_HIPS, :2] - [x1, y1]
            centre = points.mean(axis=0)
            points = centre + (points - centre) * [.85, .9]  # afasta braços e bordas da camisa
    if points is not None and not np.isfinite(points).all():
        points = None  # pose com NaN: usa o retângulo padrão
    if points is None:
        h, w = patch.shape[:2]
        points = np.array([[.3 * w, .2 * h], [.7 * w, .2 * h], [.7 * w, .5 * h], [.3 * w, .5 * h]])
    mask = np.zeros(patch.shape[:2], np.uint8)
    cv2.fillPoly(mask, [np.round(points).astype(np.int32)], 1)
    out = np.zeros_like(patch)
    out[mask.astype(bool)] = patch[mask.astype(bool)]
    return out


class Segmenter:
    def __init__(self):
        from ultralytics import YOLO
        self.model = YOLO(str(ROOT / 'models/seg/yolo26m-seg.pt'))

    def crops(self, im, boxes):
        result = self.model.predict(im, conf=.25, iou=.7, imgsz=640, classes=[0], verbose=False)[0]
        masks = []
        if result.masks is not None:
            for box, polygon in zip(result.boxes.xyxy.cpu().numpy(), result.masks.xy):
                if polygon is not None and len(polygon) >= 3:
                    m = np.zeros(im.shape[:2], np.uint8)
                    cv2.fillPoly(m, [np.round(polygon).astype(np.int32)], 1)
                    masks.append((box, m.astype(bool)))
        out = []
        for b in boxes:
            x1, y1, x2, y2 = (int(round(v)) for v in b[:4])
            x1, y1 = max(0, x1), max(0, y1)
            patch = im[y1:y2, x1:x2]
            best = max(masks, key=lambda bm: _iou(b, bm[0]), default=None)
            if best is None or _iou(b, best[0]) < .4 or not patch.size:
                out.append(patch)
                continue
            m = best[1][y1:y1 + patch.shape[0], x1:x1 + patch.shape[1]]
            masked = np.zeros_like(patch)
            masked[m] = patch[m]
            out.append(masked if m.any() else patch)
        return out


def _iou(a, b):
    a, b = np.asarray(a[:4], float), np.asarray(b[:4], float)
    inter = np.maximum(np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2]), 0).prod()
    union = np.maximum(a[2:] - a[:2], 0).prod() + np.maximum(b[2:] - b[:2], 0).prod() - inter
    return float(inter / max(union, 1e-8))


def run(out, frames):
    """Ajusta o classificador no trecho e grava ``cache/teams_<mask>.jsonl``."""
    from src.teams.team_classifier_color import TeamClassifierColor
    cfg = game_config.active()
    model = cfg['team_model']
    detections = [json.loads(l) for l in (out / 'cache/detections.jsonl').read_text().splitlines()]
    poses = [json.loads(l) for l in (out / 'cache/pose.jsonl').read_text().splitlines()]
    h = np.array(json.loads((out / 'config/refined.json').read_text())['camera_to_world'])
    segmenter = Segmenter() if model.get('mask', 'pose') == 'seg' else None
    band = (.15, .55) if segmenter else (0., 1.)

    rows, fit_crops = [], []
    for i, im in frames():
        boxes = detections[i]['detections']
        crops = segmenter.crops(im, boxes) if segmenter else [torso_crop(im, d, poses[i]['poses'][j]) for j, d in enumerate(boxes)]
        official = [game_config.classify(im, d) == 'official' for d in boxes]
        rows.append({'frame': i, 'crops': crops, 'official': official})
        if i % FIT_STEP == 0:
            for d, c, o in zip(boxes, crops, official):
                inside = game_config.in_court(project([[(d[0] + d[2]) / 2, d[3]]], h)[0])
                if d[4] >= .6 and inside and not o and c.size:
                    fit_crops.append(c)
    classifier = TeamClassifierColor(n_groups=2, torso_band=band)
    classifier.fit(fit_crops)
    names = {0: model['light'], 1: model['dark']}
    with open(cache_path(out), 'w') as f:
        for row in rows:
            labels = []
            valid = [c for c in row['crops'] if c.size]
            teams, conf = classifier.predict_with_confidence(valid) if valid else ([], [])
            it = iter(zip(teams, conf))
            for c, o in zip(row['crops'], row['official']):
                if not c.size:
                    labels.append(['unknown', 0.])
                    continue
                t, k = next(it)
                labels.append(['official', 1.] if o else [names[int(t)], float(k)])
            f.write(json.dumps({'frame': row['frame'], 'teams': labels}) + '\n')
    print('teams', out.name, 'recortes de ajuste', len(fit_crops))


def cache_path(out):
    return out / f"cache/teams_{game_config.active()['team_model'].get('mask', 'pose')}.jsonl"


def lookup(out):
    """Times em cache por frame, ou ``None`` quando a config não pede o modelo."""
    if 'team_model' not in game_config.active():
        return None
    path = cache_path(out)
    if not path.exists():
        raise SystemExit(f'falta {path}: rode a etapa teams')
    return [json.loads(l)['teams'] for l in path.read_text().splitlines()]


def label(teams, frame, index):
    """Time da detecção; abaixo de ``min_confidence`` vira ``unknown`` (não trava a associação)."""
    name, confidence = teams[frame][index]
    if name not in ('official', 'unknown') and confidence < game_config.active()['team_model'].get('min_confidence', 0.):
        return 'unknown'
    return name
