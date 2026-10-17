"""Caminhos dos pesos usados pelo experimento, num lugar só.

Cada função devolve o primeiro candidato que existe: variável de ambiente,
layout do Drive (``models/pesos-modelos/...``) e layout local (``models/<tipo>/``).
Se nenhum existe, devolve o caminho original para o erro aparecer no carregamento.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _first(env, candidates):
    if os.environ.get(env):
        return Path(os.environ[env])
    for path in candidates:
        if path.exists():
            return path
    return candidates[0]


def detector_path():
    return _first('CV_DETECTOR_WEIGHTS', [
        ROOT / 'models/pesos-modelos/rotacao-passada/players-detection/rfdetr-m-basketball.pth',
        ROOT / 'models/detector/rfdetr-m-basketball.pth',
    ])


def pose_path():
    return _first('CV_POSE_WEIGHTS', [ROOT / 'models/pose/yolo11n-pose.pt'])


def reid_path(size='x0_25'):
    name = f'osnet_{size}_msmt17.pth'
    if os.environ.get('CV_REID_DIR'):
        return Path(os.environ['CV_REID_DIR']) / name
    return ROOT / 'models/reid' / name
