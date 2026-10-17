"""Junta as métricas de identidade dos trechos em docs/relatorios/chaves/task4/tracking.json e imprime a tabela.

Uso: .venv/bin/python experiments/homography_improvement/task4/summarize.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DEV = 'Paulista_E2_DRIBLE_CERTO_IFC_vs_UNIMED_COHAB_238s'
KEYS = {'tracking_v2/before': 'antes', 'tracking_v2_after/after': 'depois'}
FIELDS = ['references', 'consistent_identity_matches_optimal_mapping', 'manual_identity_changes',
          'uncertain_references', 'missing_references', 'distinct_ids', 'frames_with_more_than_six_projected']


def main():
    report = {}
    for out in sorted((ROOT / 'outputs/task4').glob('Paulista_*')):
        metrics = out / 'metrics/identity.json'
        if not metrics.exists():
            continue
        data = json.loads(metrics.read_text())
        report[out.name] = {label: {k: data[key][k] for k in FIELDS} for key, label in KEYS.items() if key in data}
        report[out.name]['papel'] = 'desenvolvimento' if out.name == DEV else 'cego'
    totals = {}
    for label in KEYS.values():
        for role in ['cego', 'desenvolvimento']:
            rows = [r[label] for r in report.values() if label in r and r['papel'] == role]
            totals[f'{label}_{role}'] = {k: sum(r[k] for r in rows) for k in FIELDS[:5]}
    (ROOT.parents[1] / 'docs/relatorios/chaves/task4/tracking.json').write_text(json.dumps({'trechos': report, 'totais': totals}, indent=2, ensure_ascii=False))
    print(f'{"trecho":52s} {"":7s} refs  certos trocas  ?  perdidas  ids  >6')
    for name, r in report.items():
        for label in KEYS.values():
            if label in r:
                m = r[label]
                print(f'{name:52s} {label:7s} {m["references"]:4d} {m["consistent_identity_matches_optimal_mapping"]:6d} '
                      f'{m["manual_identity_changes"]:6d} {m["uncertain_references"]:3d} {m["missing_references"]:6d} '
                      f'{m["distinct_ids"]:5d} {m["frames_with_more_than_six_projected"]:4d}')
    for name, m in totals.items():
        print(name, m)


if __name__ == '__main__':
    main()
