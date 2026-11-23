"""Rodada 4: aplica a segunda passada (``offline_refine``) sobre a rodada 2 congelada e mede.

Carrega cada trecho uma vez e avalia várias combinações de parâmetros: identidade nas referências
(certos / trocas / ?) e piscada em todos os frames.

Uso:
    .venv/bin/python experiments/homography_improvement/task4/r4_eval.py dev [--grid] [--params r4_frozen.json]
    grupos: dev, teste1, teste2, teste3, testes, todos
    --write <nome> grava o resultado em outputs/task4/<trecho>/tracking_v2_r2pose/<nome>.jsonl
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
ROOT = HERE.parents[2]

import game_config  # noqa: E402
import offline_refine  # noqa: E402
from assess_tracking_v2 import assess  # noqa: E402

E2, FINAL = 'Paulista_E2_DRIBLE_CERTO_IFC_vs_UNIMED_COHAB', 'Paulista_Final_Jogo_00h25_BRANCO_vs_AZUL'
GROUPS = {
    'dev': [f'{E2}_30s', f'{E2}_238s', f'{E2}_447s', f'{FINAL}_30s', f'{FINAL}_205s', f'{FINAL}_380s'],
    'teste1': [f'{E2}_130s', f'{E2}_340s', f'{FINAL}_115s', f'{FINAL}_290s'],
    'teste2': [f'{E2}_180s', f'{E2}_290s', f'{FINAL}_160s', f'{FINAL}_340s'],
    'teste3': [f'{E2}_80s', f'{E2}_395s', f'{FINAL}_60s', f'{FINAL}_250s'],
}
GROUPS['testes'] = GROUPS['teste1'] + GROUPS['teste2'] + GROUPS['teste3']
GROUPS['todos'] = GROUPS['dev'] + GROUPS['testes']
CONFIGS = {E2: 'configs/paulista_e2.json', FINAL: 'configs/paulista_final.json'}

# Raiz das saídas e pasta das referências; --root e --references trocam as duas, para medir
# um conjunto de caches alternativo (ex.: o cache com todas as classes de jogador).
OUT_ROOT = ROOT / 'outputs/task4'
REF_DIR = HERE / 'references'


def activate(stem, min_confidence=.05):
    game = E2 if stem.startswith(E2) else FINAL
    cfg = game_config.load(str(HERE.parent / CONFIGS[game]))
    cfg['team_model'] = {**cfg['team_light_dark'], 'mask': 'pose', 'min_confidence': min_confidence}
    game_config.activate(cfg)


def load(stem, base='frozen'):
    """Tracking da rodada 2 congelada, features com o time do modelo e embeddings x1_0."""
    import team_model
    activate(stem)
    out = OUT_ROOT / stem
    folder = out / 'tracking_v2_r2pose'
    path = folder / f'{base}.jsonl'
    if not path.exists():
        # Nos trechos de desenvolvimento a mesma combinação se chama splice_x1_c05.
        path = folder / 'splice_x1_c05.jsonl'
    rows = [json.loads(l) for l in path.read_text().splitlines()]
    features = [json.loads(l) for l in (folder / 'features.jsonl').read_text().splitlines()]
    teams = team_model.lookup(out)
    for r in features:
        for d in r['items']:
            d['team'] = team_model.label(teams, r['frame'], d['index'])
    embeddings = [json.loads(l) for l in (out / 'tracking_v2/reid_embeddings_x1.jsonl').read_text().splitlines()]
    refs = json.loads((REF_DIR / f'{stem}.json').read_text())
    return {'rows': rows, 'features': features, 'embeddings': embeddings, 'refs': refs}


def refine(clip, params):
    rows, relinks = clip['rows'], 0
    if 'relink' in params:
        rows, relinks = offline_refine.relink(rows, clip['features'], clip['embeddings'], **params['relink'])
    if 'fill' in params:
        rows = offline_refine.fill(rows, clip['features'], **params['fill'])
    return rows, relinks


def measure(clip, rows):
    m = assess(rows, clip['refs'])
    f = offline_refine.flicker(rows)
    return {'refs': m['references'], 'certos': m['consistent_identity_matches_optimal_mapping'],
            'trocas': m['manual_identity_changes'], '?': m['uncertain_references'], 'perdidas': m['missing_references'],
            'piscadas': f['piscadas'], 'com_id': f['com_id'], 'frames_6ids': f['frames_6ids']}


def summary(results):
    total = {k: sum(r[k] for r in results) for k in ['refs', 'certos', 'trocas', '?', 'perdidas', 'piscadas']}
    for k in ['com_id', 'frames_6ids']:
        total[k] = round(sum(r[k] for r in results) / len(results), 3)
    return total


def grid():
    yield 'base', {}
    yield 'fill', {'fill': {}}
    for margin, iou, window in itertools.product([0., .02, .05, .1], [.05, .1, .2], [30, 45, 90]):
        yield f'relink m{margin} iou{iou} w{window}', {'relink': {'margin': margin, 'contact_iou': iou, 'window': window}}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('group', choices=sorted(GROUPS))
    p.add_argument('--grid', action='store_true')
    p.add_argument('--params', help='JSON com "parameters" de uma combinação')
    p.add_argument('--per-clip', action='store_true')
    p.add_argument('--write', help='grava o tracking refinado de cada trecho como tracking_v2_r2pose/<nome>.jsonl')
    p.add_argument('--root', help='raiz das saídas (padrão outputs/task4)')
    p.add_argument('--references', help='pasta das referências (padrão task4/references)')
    args = p.parse_args()
    global OUT_ROOT, REF_DIR
    if args.root:
        OUT_ROOT = Path(args.root) if Path(args.root).is_absolute() else ROOT / args.root
    if args.references:
        REF_DIR = Path(args.references) if Path(args.references).is_absolute() else ROOT / args.references
    clips = {stem: load(stem) for stem in GROUPS[args.group]}
    if args.params:
        combos = [('params', json.loads(Path(args.params).read_text())['parameters'])]
    elif args.grid:
        combos = list(grid())
    else:
        combos = [('base', {}), ('fill', {'fill': {}})]
    for name, params in combos:
        results = []
        for stem, clip in clips.items():
            activate(stem)
            rows, relinks = refine(clip, params)
            if args.write:
                out = OUT_ROOT / stem / 'tracking_v2_r2pose' / f'{args.write}.jsonl'
                out.write_text(''.join(json.dumps(r) + '\n' for r in rows))
            r = measure(clip, rows) | {'religacoes': relinks}
            results.append(r)
            if args.per_clip:
                print('   ', stem[-14:], r)
        print(name, summary(results), 'religacoes', sum(r['religacoes'] for r in results), flush=True)


if __name__ == '__main__':
    main()
