"""Busca pequena de parâmetros do tracking v2 SÓ no trecho de desenvolvimento.

Os demais trechos ficam cegos: os parâmetros escolhidos aqui são congelados em
task4/after_tracking.json antes de rodar neles.

Uso: .venv/bin/python experiments/homography_improvement/task4/tune_dev.py [variante, ex.: best]
"""
import itertools
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import run_game  # noqa: E402

DEV = 'Paulista_E2_DRIBLE_CERTO_IFC_vs_UNIMED_COHAB_238s'


def main(variant=None):
    argv = ['track', '--config', str(HERE.parent / 'configs/paulista_e2.json'), '--video', f'videos/paulista/trechos/{DEV}.mp4']
    args = run_game.parse(argv + (['--variant', variant] if variant else []))
    cfg, pipeline = run_game.setup(args)
    import tracking_v2
    tracking_v2.DEST = run_game.dest(pipeline, args)
    from assess_tracking_v2 import assess
    refs = json.loads((HERE / f'references/{DEV}.json').read_text())
    base = run_game.tracking_params(args, cfg)
    grid = {'quota': [{'white': 3, 'black': 3}, {'white': 4, 'black': 4}, None],
            'descriptor_gate': [.4, .5, .6, None], 'appearance_weight': [1., 2., 3.]}
    results = []
    for values in itertools.product(*grid.values()):
        params = base | dict(zip(grid, values))
        rows = tracking_v2.incremental('tune_tmp', **params)
        m = assess(rows, refs)
        results.append({'params': {k: params[k] for k in grid}, 'corretos': m['consistent_identity_matches_optimal_mapping'],
                        'trocas': m['manual_identity_changes'], 'incertos': m['uncertain_references'],
                        'ids': m['distinct_ids'], 'mais_de_6_projetados': m['frames_with_more_than_six_projected']})
        print(results[-1], flush=True)
    (pipeline.OUT / f'metrics/tune_dev_{variant or "first"}.json').write_text(json.dumps(results, indent=2))


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else None)
