"""Rodada 2: classificador de time do Carlos sem fundo no recorte, nos rótulos CVAT.

Na rodada 1 (``team_compare.py``) o ``TeamClassifierColor`` recebeu recortes com
fundo: a quadra azul e o garrafão amarelo entravam no histograma. Ele foi feito
para recortes segmentados (``CourtTeamCalibrator``). Aqui ele é ajustado e
avaliado de três jeitos:

- ``fundo``: recorte da caixa inteira (como na rodada 1);
- ``seg``: recorte mascarado pela segmentação YOLO26m-seg (como no ``main_3x3.py``);
- ``pose``: só o tronco, polígono ombros-quadris da pose YOLO11n (sem modelo de
  segmentação); sem pose confiável, a faixa central da caixa.

Ajuste sem rótulo com recortes dos 6 trechos da rodada 1 (dentro da quadra,
conf >= 0,6). Com 3 grupos, o grupo de fora dos dois times conta como árbitro
(``--referee-by-color`` da Sarah). Saída: ``docs/task4-chaves/times_r2.json``.

Uso:
    .venv/bin/python experiments/homography_improvement/task4/team_compare2.py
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
sys.path.insert(0, str(HERE))

import game_config  # noqa: E402
import weights  # noqa: E402
from geometry import project  # noqa: E402
from src.teams.team_classifier_color import TeamClassifierColor  # noqa: E402
from team_compare import GAMES, crop, frames_at, read_annotations, score  # noqa: E402

ROUND1 = ['30s', '238s', '447s', '205s', '380s']
SEG_WEIGHTS = ROOT / 'models/seg/yolo26m-seg.pt'
SHOULDERS_HIPS = [5, 6, 12, 11]  # COCO: ombro esq., ombro dir., quadril dir., quadril esq.


class Masker:
    def __init__(self):
        from ultralytics import YOLO
        self.seg = YOLO(str(SEG_WEIGHTS))
        self.pose = YOLO(str(weights.pose_path()))

    def segments(self, im):
        result = self.seg.predict(im, conf=.25, iou=.7, imgsz=640, classes=[0], verbose=False)[0]
        if result.masks is None:
            return []
        out = []
        for box, polygon in zip(result.boxes.xyxy.cpu().numpy(), result.masks.xy):
            if polygon is None or len(polygon) < 3:
                continue
            mask = np.zeros(im.shape[:2], np.uint8)
            cv2.fillPoly(mask, [np.round(polygon).astype(np.int32)], 1)
            out.append((box, mask.astype(bool)))
        return out

    def poses(self, im):
        result = self.pose.predict(im, conf=.25, imgsz=960, verbose=False)[0]
        if result.keypoints is None:
            return []
        kp = result.keypoints.data.cpu().numpy()
        return list(zip(result.boxes.xyxy.cpu().numpy(), kp))


def iou(a, b):
    inter = np.maximum(np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2]), 0).prod()
    union = np.maximum(a[2:] - a[:2], 0).prod() + np.maximum(b[2:] - b[:2], 0).prod() - inter
    return float(inter / max(union, 1e-8))


def best_match(box, candidates, threshold=.4):
    scored = [(iou(np.asarray(box[:4], float), np.asarray(c[0], float)), c) for c in candidates]
    scored = [s for s in scored if s[0] >= threshold]
    return max(scored, key=lambda s: s[0])[1] if scored else None


def seg_crop(im, box, segments):
    patch = crop(im, box)
    match = best_match(box, segments)
    if match is None:
        return patch
    x1, y1 = max(0, int(round(box[0]))), max(0, int(round(box[1])))
    m = match[1][y1:y1 + patch.shape[0], x1:x1 + patch.shape[1]]
    if m.shape[:2] != patch.shape[:2] or not m.any():
        return patch
    out = np.zeros_like(patch)
    out[m] = patch[m]
    return out


def torso_crop(im, box, keypoints):
    """Tronco pelo polígono ombros-quadris; sem pose confiável, faixa central da caixa."""
    x1, y1, x2, y2 = (int(round(v)) for v in box[:4])
    x1, y1 = max(0, x1), max(0, y1)
    patch = im[y1:y2, x1:x2]
    if not patch.size:
        return patch
    mask = np.zeros(patch.shape[:2], np.uint8)
    points = None
    if keypoints is not None:
        k = np.asarray([[np.nan if v is None else v for v in p] for p in keypoints], float)
        if len(k) > 12 and np.all(k[SHOULDERS_HIPS, 2] >= .3):
            points = k[SHOULDERS_HIPS, :2] - [x1, y1]
            centre = points.mean(axis=0)
            points = centre + (points - centre) * [.85, .9]  # afasta braços e bordas da camisa
    if points is None:
        h, w = patch.shape[:2]
        points = np.array([[.3 * w, .2 * h], [.7 * w, .2 * h], [.7 * w, .5 * h], [.3 * w, .5 * h]])
    cv2.fillPoly(mask, [np.round(points).astype(np.int32)], 1)
    out = np.zeros_like(patch)
    out[mask.astype(bool)] = patch[mask.astype(bool)]
    return out


def fit_samples(stem, masker, step=30, limit=600):
    """Recortes sem rótulo dos trechos da rodada 1, dentro da quadra, nos três formatos."""
    samples = {'fundo': [], 'seg': [], 'pose': [], 'oficial': []}
    for out in sorted((ROOT / 'outputs/task4').glob(f'{stem}_*s')):
        if out.name.rsplit('_', 1)[1] not in ROUND1:
            continue
        detections = [json.loads(l) for l in (out / 'cache/detections.jsonl').read_text().splitlines()]
        poses = [json.loads(l) for l in (out / 'cache/pose.jsonl').read_text().splitlines()]
        h = np.array(json.loads((out / 'config/refined.json').read_text())['camera_to_world'])
        wanted = {r['frame']: r for r in detections[::step]}
        for frame, im in frames_at(ROOT / 'videos/paulista/trechos' / f'{out.name}.mp4', wanted):
            segments = None
            for j, d in enumerate(wanted[frame]['detections']):
                if d[4] < .6 or not game_config.in_court(project([[(d[0] + d[2]) / 2, d[3]]], h)[0]):
                    continue
                if not crop(im, d[:4]).size:
                    continue
                segments = masker.segments(im) if segments is None else segments
                samples['fundo'].append(crop(im, d[:4]))
                samples['seg'].append(seg_crop(im, d[:4], segments))
                samples['pose'].append(torso_crop(im, d[:4], poses[frame]['poses'][j]))
                samples['oficial'].append(game_config.classify(im, d[:4]) == 'official')
    return {k: v[:limit] for k, v in samples.items()}


def hybrid_fit(crops, official, band):
    """Árbitro pela regra de cor da config; 2 grupos de cor só entre os demais."""
    classifier = TeamClassifierColor(n_groups=2, torso_band=band)
    classifier.fit([c for c, o in zip(crops, official) if not o])
    return classifier


def compare_game(stem, xml, config, masker):
    cfg = game_config.load(HERE.parent / 'configs' / config)
    cfg['team_selection'] = 'best'
    game_config.activate(cfg)
    samples = fit_samples(stem, masker)
    classifiers = {}
    for kind in ('seg', 'pose'):
        band = (0., 1.) if kind == 'pose' else (.15, .55)
        classifiers[f'{kind}_hib'] = (kind, hybrid_fit(samples[kind], samples['oficial'], band))
    for kind, crops in samples.items():
        if kind == 'oficial':
            continue
        for k in (2, 3):
            band = (0., 1.) if kind == 'pose' else (.15, .55)
            classifier = TeamClassifierColor(n_groups=k, torso_band=band)
            classifier.fit(crops)
            classifiers[f'{kind}_k{k}'] = (kind, classifier)
    annotations = read_annotations(ROOT / 'docs/outras-ligas-dupla3/anotacoes' / xml)
    results = {name: [] for name in classifiers}
    for frame, im in frames_at(ROOT / 'videos/paulista/limpas' / f'{stem}.mp4', annotations):
        items = [(truth, box) for truth, box in annotations[frame] if crop(im, box).size]
        segments, poses = masker.segments(im), masker.poses(im)
        crops = {'fundo': [crop(im, b) for _, b in items],
                 'seg': [seg_crop(im, b, segments) for _, b in items],
                 'pose': [torso_crop(im, b, (best_match(b, poses) or (None, None))[1]) for _, b in items]}
        official = [game_config.classify(im, b) == 'official' for _, b in items]
        for name, (kind, classifier) in classifiers.items():
            teams, _ = classifier.predict_with_confidence(crops[kind])
            if name.endswith('_hib'):
                teams = [-1 if o else t for o, t in zip(official, teams)]
            results[name] += [(truth, {0: 'claro', 1: 'escuro'}.get(int(t), 'arbitro'))
                              for (truth, _), t in zip(items, teams)]
    game_config.activate(game_config.DEFAULT)
    return {'recortes_ajuste': len(samples['fundo']), **{name: score(pairs) for name, pairs in results.items()}}


def main():
    masker = Masker()
    report = {key: compare_game(*args, masker) for key, args in GAMES.items()}
    dest = ROOT / 'docs/task4-chaves/times_r2.json'
    dest.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n')
    for game, methods in report.items():
        for name, m in methods.items():
            if isinstance(m, dict):
                print(f"{game:15} {name:9} time {m['acerto_time']:.1%}  árbitro {m['recall_arbitro']:.1%}")


if __name__ == '__main__':
    main()
