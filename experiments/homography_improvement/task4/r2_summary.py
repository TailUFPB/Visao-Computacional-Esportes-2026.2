"""Rodadas 2 e 3: junta as métricas de identidade por variante, separando desenvolvimento e testes.

Desenvolvimento = 6 trechos da rodada 1 (referências já vistas); teste = 4 trechos novos,
anotados antes de qualquer tracking (commit 6ff2195); teste r3 = mais 4 trechos inéditos,
anotados antes de rodar (commit c9eab94), para ver se o resultado do teste se sustenta.
Saída: docs/task4-chaves/tracking_r2.json.

Uso: .venv/bin/python experiments/homography_improvement/task4/r2_summary.py
"""
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
E2, FINAL = 'Paulista_E2_DRIBLE_CERTO_IFC_vs_UNIMED_COHAB', 'Paulista_Final_Jogo_00h25_BRANCO_vs_AZUL'
# O mesmo início aparece nas duas partidas em rodadas diferentes: compara o nome inteiro.
ROLES = {f'{E2}_130s': 'teste', f'{E2}_340s': 'teste', f'{FINAL}_115s': 'teste', f'{FINAL}_290s': 'teste',
         f'{E2}_180s': 'teste r3', f'{E2}_290s': 'teste r3', f'{FINAL}_160s': 'teste r3', f'{FINAL}_340s': 'teste r3'}
FIELDS = {'references': 'refs', 'consistent_identity_matches_optimal_mapping': 'certos',
          'manual_identity_changes': 'trocas', 'uncertain_references': '?', 'missing_references': 'perdidas'}
LABELS = {'tracking_v2/before': 'r1 antes (regras)', 'tracking_v2_after/after': 'r1 depois (margem)'}


def label(key):
    if key in LABELS:
        return LABELS[key]
    folder, name = key.split('/')
    return f"{folder.replace('tracking_v2_r2', '')} + {name}"


def main():
    rows = defaultdict(lambda: defaultdict(lambda: defaultdict(int)))
    per_clip = {}
    for out in sorted((ROOT / 'outputs/task4').glob('Paulista_*')):
        metrics = out / 'metrics/identity.json'
        if not metrics.exists():
            continue
        role = ROLES.get(out.name, 'desenvolvimento')
        game = 'E2' if '_E2_' in out.name else 'Final'
        data = json.loads(metrics.read_text())
        per_clip[out.name] = {label(k): {v: m[f] for f, v in FIELDS.items()} for k, m in data.items()}
        for key, m in data.items():
            for group in (role, f'{role} {game}'):
                for f, v in FIELDS.items():
                    rows[group][label(key)][v] += m[f]
    report = {'grupos': {g: dict(v) for g, v in rows.items()}, 'trechos': per_clip}
    (ROOT / 'docs/task4-chaves/tracking_r2.json').write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n')
    for group in sorted(rows):
        print(f'\n## {group}')
        print(f'{"variante":28s} refs certos trocas   ?  perdidas')
        for name, m in sorted(rows[group].items(), key=lambda kv: -kv[1]['certos']):
            print(f'{name:28s} {m["refs"]:4d} {m["certos"]:6d} {m["trocas"]:6d} {m["?"]:3d} {m["perdidas"]:8d}')


if __name__ == '__main__':
    main()
