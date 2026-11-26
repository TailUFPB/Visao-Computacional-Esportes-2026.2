"""Tracking do main_3x3.py (BoT-SORT do RF-DETR) nas referências cegas da Task 4.

Roda o BoTSORTTracker com a configuração do main_3x3.py sobre o cache de detecções de cada trecho
(outputs/task4/<trecho>/cache/detections.jsonl, o mesmo em que as referências foram anotadas) e
mede certos / trocas / ? como o r4_eval.py, para comparar com o tracking v2 congelado da rodada 4
(144 de 182 certos nos três testes cegos).

Diferenças para o pipeline (o cache foi feito para o tracking v2):
- o cache só tem a classe player com conf >= 0,2; aqui entram as de conf >= --confidence (0,5 no
  main_3x3.py), mas no pipeline árbitros e as outras classes de jogador também vão ao rastreador;
- os trechos têm 15 fps: com frame_rate=15 o buffer de 90 frames continua valendo 3 s.

Uso:
    .venv/bin/python experiments/homography_improvement/task4/production_tracker_eval.py testes [--per-clip]
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import supervision as sv

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
ROOT = HERE.parents[2]

from assess_tracking_v2 import assess  # noqa: E402

E2, FINAL = 'Paulista_E2_DRIBLE_CERTO_IFC_vs_UNIMED_COHAB', 'Paulista_Final_Jogo_00h25_BRANCO_vs_AZUL'
# Os mesmos grupos do r4_eval.py
GROUPS = {
    'dev': [f'{E2}_30s', f'{E2}_238s', f'{E2}_447s', f'{FINAL}_30s', f'{FINAL}_205s', f'{FINAL}_380s'],
    'teste1': [f'{E2}_130s', f'{E2}_340s', f'{FINAL}_115s', f'{FINAL}_290s'],
    'teste2': [f'{E2}_180s', f'{E2}_290s', f'{FINAL}_160s', f'{FINAL}_340s'],
    'teste3': [f'{E2}_80s', f'{E2}_395s', f'{FINAL}_60s', f'{FINAL}_250s'],
}
GROUPS['testes'] = GROUPS['teste1'] + GROUPS['teste2'] + GROUPS['teste3']
GROUPS['todos'] = GROUPS['dev'] + GROUPS['testes']
FPS = 15
FIELDS = {'references': 'refs', 'consistent_identity_matches_optimal_mapping': 'certos',
          'manual_identity_changes': 'trocas', 'uncertain_references': '?', 'missing_references': 'perdidas'}


def production_tracker(fps=FPS):
    """BoTSORTTracker como o RFDETRDetector o monta, com os ajustes que o main_3x3.py passa."""
    from trackers import BoTSORTTracker
    return BoTSORTTracker(
        track_activation_threshold=0.5, lost_track_buffer=90, minimum_consecutive_frames=3,
        high_conf_det_threshold=0.5, minimum_iou_threshold_first_assoc=0.15,
        minimum_iou_threshold_second_assoc=0.10, minimum_iou_threshold_unconfirmed_assoc=0.10,
        enable_cmc=True, cmc_method='sparseOptFlow', frame_rate=fps)


def track(rows, frames, tracker, confidence=0.5):
    """Linhas no formato do assess(): cada jogador com o índice da detecção no cache e o ID (None = sem ID)."""
    out = []
    for row, frame in zip(rows, frames, strict=True):
        dets = np.array([d[:6] for d in row['detections']], dtype=float).reshape(-1, 6)
        keep = np.flatnonzero(dets[:, 4] >= confidence)
        players = []
        if len(keep):   # como RFDETRDetector.track: frame sem detecção não passa pelo rastreador
            tracked = tracker.update(sv.Detections(xyxy=dets[keep, :4], confidence=dets[keep, 4],
                                                   class_id=dets[keep, 5].astype(int),
                                                   data={'detection_index': keep}), frame=frame)
            players = [{'detection_index': int(i), 'id': int(t) if t >= 0 else None, 'projectable': True}
                       for i, t in zip(tracked.data['detection_index'], tracked.tracker_id)]
        out.append({'frame': row['frame'], 'valid': True, 'players': players})
    return out


def video_frames(path, n):
    cap = cv2.VideoCapture(str(path))
    try:
        for i in range(n):
            ok, frame = cap.read()
            if not ok:
                raise SystemExit(f'{path} acabou no frame {i}, antes do cache ({n} frames)')
            yield frame
    finally:
        cap.release()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('group', choices=sorted(GROUPS))
    p.add_argument('--confidence', type=float, default=0.5, help='o --confidence do main_3x3.py')
    p.add_argument('--videos', default='videos/paulista/trechos', help='trechos de 60 s a 15 fps (make_segments.sh)')
    p.add_argument('--per-clip', action='store_true')
    p.add_argument('--root', default=str(ROOT / 'outputs/task4'), help='raiz dos caches (padrão outputs/task4)')
    args = p.parse_args()
    total = dict.fromkeys(FIELDS.values(), 0)
    for stem in GROUPS[args.group]:
        rows = [json.loads(l) for l in (Path(args.root) / stem / 'cache/detections.jsonl').read_text().splitlines()]
        frames = video_frames(ROOT / args.videos / f'{stem}.mp4', len(rows))
        refs = json.loads((HERE / 'references' / f'{stem}.json').read_text())
        m = assess(track(rows, frames, production_tracker(), args.confidence), refs)
        r = {name: m[key] for key, name in FIELDS.items()}
        total = {k: total[k] + r[k] for k in total}
        if args.per_clip:
            print('   ', stem[-14:], r)
    print(args.group, total, f"({total['certos'] / max(1, total['refs']):.0%} certos)")


if __name__ == '__main__':
    main()
