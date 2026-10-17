"""Regras de cor por jogo (tracking v2) x TeamClassifierColor (Carlos), nos rótulos CVAT.

Referência: ``docs/relatorios/dupla3-joao-sarah/outras-ligas-dupla3/anotacoes/paulista-*.xml`` (jogador_claro,
jogador_escuro, arbitro), anotada sobre o vídeo limpo de 30 fps; ``frame_NNNNNN``
é o índice do frame nesse vídeo.

- ``regras``: ``game_config.classify`` com ``configs/paulista_*.json`` (primeiro time que passa);
- ``regras_margem``: mesmas regras com ``team_selection: best`` (maior fração relativa ao limiar);
- ``carlos_k2`` / ``carlos_k3``: ``TeamClassifierColor`` com 2 e 3 grupos, ajustado
  sem rótulos com recortes do detector nos trechos processados (time 0 = claro).

Uso:
    .venv/bin/python experiments/homography_improvement/task4/team_compare.py
"""
import json
import re
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE.parent))

import game_config  # noqa: E402
from src.teams.team_classifier_color import TeamClassifierColor  # noqa: E402

GAMES = {
    'Paulista_E2': ('Paulista_E2_DRIBLE_CERTO_IFC_vs_UNIMED_COHAB', 'paulista-etapa2.xml', 'paulista_e2.json'),
    'Paulista_Final': ('Paulista_Final_Jogo_00h25_BRANCO_vs_AZUL', 'paulista-final.xml', 'paulista_final.json'),
}
LABELS = {'jogador_claro': 'claro', 'jogador_escuro': 'escuro', 'arbitro': 'arbitro'}


def read_annotations(path):
    boxes = {}
    for image in ET.parse(path).getroot().iter('image'):
        frame = int(re.search(r'(\d+)', image.get('name')).group(1))
        for box in image.iter('box'):
            boxes.setdefault(frame, []).append(
                (LABELS[box.get('label')], [float(box.get(k)) for k in ('xtl', 'ytl', 'xbr', 'ybr')]))
    return boxes


def frames_at(video, wanted):
    cap = cv2.VideoCapture(str(video))
    index = 0
    wanted = set(wanted)
    try:
        while wanted:
            ok, im = cap.read()
            if not ok:
                break
            if index in wanted:
                wanted.discard(index)
                yield index, im
            index += 1
    finally:
        cap.release()


def crop(im, box):
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    return im[max(0, y1):min(im.shape[0], y2), max(0, x1):min(im.shape[1], x2)]


def fit_crops(stem, limit=600):
    """Recortes de pessoas (conf >= 0,5) dos trechos processados deste jogo, sem rótulo."""
    crops = []
    for out in sorted((ROOT / 'outputs/task4').glob(f'{stem}_*s')):
        detections = out / 'cache/detections.jsonl'
        if not detections.exists():
            continue
        rows = [json.loads(line) for line in detections.read_text().splitlines()]
        sample = {r['frame']: r['detections'] for r in rows[::30]}
        video = ROOT / 'videos/paulista/trechos' / f'{out.name}.mp4'
        for frame, im in frames_at(video, sample):
            crops += [crop(im, d[:4]) for d in sample[frame] if d[4] >= .5 and crop(im, d[:4]).size]
    return crops[:limit]


def score(pairs):
    """pairs: (verdade, previsto). Acerto de time entre jogadores; recall de árbitro."""
    players = [(t, p) for t, p in pairs if t != 'arbitro']
    referees = [(t, p) for t, p in pairs if t == 'arbitro']
    return {'jogadores': len(players), 'acerto_time': sum(t == p for t, p in players) / max(1, len(players)),
            'sem_time': sum(p == 'unknown' for _, p in players) / max(1, len(players)),
            'arbitros': len(referees), 'recall_arbitro': sum(p == 'arbitro' for _, p in referees) / max(1, len(referees)),
            'confusao': {f'{t}->{p}': n for (t, p), n in sorted(Counter(pairs).items())}}


def compare_game(stem, xml, config):
    cfg = game_config.load(HERE.parent / 'configs' / config)
    game_config.activate(cfg)
    first = cfg['teams'][0]['name']
    rule_map = {first: 'claro', 'official': 'arbitro', 'unknown': 'unknown'}
    annotations = read_annotations(ROOT.parents[1] / 'docs/relatorios/dupla3-joao-sarah/outras-ligas-dupla3/anotacoes' / xml)
    crops = fit_crops(stem)
    classifiers = {}
    for k in (2, 3):
        classifier = TeamClassifierColor(n_groups=k)
        classifier.fit(crops)
        classifiers[f'carlos_k{k}'] = classifier
    results = {name: [] for name in ['regras', 'regras_margem', *classifiers]}
    for frame, im in frames_at(ROOT / 'videos/paulista/limpas' / f'{stem}.mp4', annotations):
        items = [(truth, crop(im, box), box) for truth, box in annotations[frame] if crop(im, box).size]
        for name, selection in [('regras', 'first'), ('regras_margem', 'best')]:
            cfg['team_selection'] = selection
            for truth, _, box in items:
                results[name].append((truth, rule_map.get(game_config.classify(im, box), 'escuro')))
        for name, classifier in classifiers.items():
            teams, _ = classifier.predict_with_confidence([c for _, c, _ in items])
            results[name] += [(truth, {0: 'claro', 1: 'escuro'}.get(int(t), 'arbitro'))
                              for (truth, _, _), t in zip(items, teams)]
    game_config.activate(game_config.DEFAULT)
    return {'recortes_ajuste_carlos': len(crops), **{name: score(pairs) for name, pairs in results.items()}}


def main():
    report = {key: compare_game(*args) for key, args in GAMES.items()}
    dest = ROOT.parents[1] / 'docs/relatorios/chaves/task4/times.json'
    dest.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    for key, game in report.items():
        for name, s in game.items():
            if isinstance(s, dict):
                print(f'{key:15s} {name:14s} time {s["acerto_time"]:.1%} sem_time {s["sem_time"]:.1%} '
                      f'arbitro {s["recall_arbitro"]:.1%} (jog {s["jogadores"]}, arb {s["arbitros"]})')


if __name__ == '__main__':
    main()
