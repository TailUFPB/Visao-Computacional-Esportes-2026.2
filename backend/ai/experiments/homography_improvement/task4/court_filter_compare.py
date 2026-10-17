"""CourtFilterStep (Carlos) x limite de quadra da config (tracking v2), nas mesmas detecções.

Os dois projetam o centro da base da caixa com a homografia do trecho e testam
contra o retângulo da quadra com margem. Aqui contamos, por trecho, quantas
pessoas (conf >= 0,25) cada um descarta e em quantas eles discordam.

Uso: .venv/bin/python experiments/homography_improvement/task4/court_filter_compare.py
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE.parent))

import game_config  # noqa: E402
from geometry import project  # noqa: E402
from src.core.court_filter_step import CourtFilterStep  # noqa: E402
from court_homography.court_model import HalfCourtModel  # noqa: E402


def compare(out):
    G = np.array(json.loads((out / 'config/refined.json').read_text())['camera_to_world'])
    court = HalfCourtModel(str(ROOT / 'assets/court_3x3_fiba.json'))
    margin = game_config.active()['court']['margin']
    step = CourtFilterStep(court.play_area_px(margin_m=margin, depth_m=11), person_class_ids=[0])
    H = np.diag([court.px_per_m, court.px_per_m, 1.]) @ G
    total = config_out = carlos_out = disagree = 0
    for line in (out / 'cache/detections.jsonl').read_text().splitlines():
        for d in json.loads(line)['detections']:
            if d[4] < .25:
                continue
            foot = np.array([(d[0] + d[2]) / 2, d[3]], np.float32)
            inside_config = game_config.in_court(project([foot], G)[0])
            inside_carlos = step._is_inside(foot, H)
            total += 1
            config_out += int(not inside_config)
            carlos_out += int(not inside_carlos)
            disagree += int(bool(inside_config) != bool(inside_carlos))
    return {'pessoas': total, 'fora_config': config_out, 'fora_court_filter_step': carlos_out, 'discordam': disagree}


def main():
    report = {out.name: compare(out) for out in sorted((ROOT / 'outputs/task4').glob('Paulista_*'))
              if (out / 'config/refined.json').exists()}
    dest = ROOT.parents[1] / 'docs/relatorios/chaves/task4/filtro_quadra.json'
    dest.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    for name, r in report.items():
        print(name, r)


if __name__ == '__main__':
    main()
