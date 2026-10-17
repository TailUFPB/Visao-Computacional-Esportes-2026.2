"""Config por jogo: cores de time, arbitragem, quota e limites de quadra.

Sem config ativada, vale o jogo original do Thiago (rosa/preto, verde = arbitragem,
quota 3/4), com as mesmas regras de cor que estavam fixas em ``recovery_tracking.team``.
Uma regra marca um pixel quando hue, saturação e valor caem nas faixas (HSV do
OpenCV: hue 0-179); o time é atribuído quando a fração de pixels marcados no
tronco passa de ``min_fraction``. A arbitragem é testada primeiro, depois os
times na ordem da lista (``team_selection: first``, o padrão) ou o time com a
maior fração relativa ao limiar (``team_selection: best``).
"""
import copy
import json
from pathlib import Path

import cv2
import numpy as np

DEFAULT = {
    'name': 'paulista_thiago',
    'teams': [
        {'name': 'pink', 'hue': [140, 179], 'sat_min': 95, 'val_min': 100, 'min_fraction': .13, 'draw_bgr': [170, 70, 210]},
        {'name': 'black', 'val_max': 94, 'min_fraction': .28, 'draw_bgr': [55, 55, 55]},
    ],
    'official': {'name': 'official', 'hue': [35, 95], 'sat_min': 60, 'val_min': 90, 'min_fraction': .12},
    'quota': {'pink': 3, 'black': 4},
    'court': {'width': 15., 'length': 11., 'margin': .6},
}

_active = DEFAULT


def load(path):
    """Lê um JSON de jogo; campos ausentes herdam do padrão. ``None`` devolve o padrão."""
    cfg = copy.deepcopy(DEFAULT)
    if path is None:
        return cfg
    data = json.loads(Path(path).read_text())
    cfg.update(data)
    cfg['court'] = {**DEFAULT['court'], **data.get('court', {})}
    return cfg


def activate(cfg):
    global _active
    _active = cfg


def active():
    return _active


def team_names():
    return [t['name'] for t in _active['teams']]


def draw_colour(name):
    for t in _active['teams']:
        if t['name'] == name:
            return tuple(t.get('draw_bgr', (55, 55, 55)))
    return (55, 55, 55)


def in_court(xy, margin=None):
    court = _active['court']
    m = court['margin'] if margin is None else margin
    return -m <= xy[0] <= court['width'] + m and -m <= xy[1] <= court['length'] + m


def rule_fraction(hsv, rule):
    hue, sat, val = cv2.split(hsv)
    mask = np.ones(hue.shape, bool)
    if rule.get('hue') is not None:
        lo, hi = rule['hue']
        mask &= (hue >= lo) & (hue <= hi)
    mask &= (sat >= rule.get('sat_min', 0)) & (sat <= rule.get('sat_max', 255))
    mask &= (val >= rule.get('val_min', 0)) & (val <= rule.get('val_max', 255))
    return float(mask.mean())


def torso_hsv(image, box):
    x1, y1, x2, y2 = box[:4]
    w = x2 - x1
    h = y2 - y1
    a, b = max(0, int(x1 + w * .22)), min(image.shape[1], int(x2 - w * .22))
    c, d = max(0, int(y1 + h * .20)), min(image.shape[0], int(y1 + h * .52))
    if b <= a or d <= c:
        return None
    return cv2.cvtColor(image[c:d, a:b], cv2.COLOR_BGR2HSV)


def classify(image, box):
    hsv = torso_hsv(image, box)
    if hsv is None:
        return 'unknown'
    official = _active.get('official')
    if official and rule_fraction(hsv, official) > official['min_fraction']:
        return 'official'
    if _active.get('team_selection', 'first') == 'best':
        # Time com a maior fração relativa ao próprio limiar: um número branco grande
        # numa camisa preta passa do limiar do branco, mas o preto domina o tronco.
        scores = [(rule_fraction(hsv, rule) / rule['min_fraction'], rule['name']) for rule in _active['teams']]
        best, name = max(scores)
        return name if best > 1 else 'unknown'
    for rule in _active['teams']:
        if rule_fraction(hsv, rule) > rule['min_fraction']:
            return rule['name']
    return 'unknown'
