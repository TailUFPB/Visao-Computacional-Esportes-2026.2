"""Concordância entre dois anotadores das referências de identidade.

Os nomes das pessoas são livres (cada anotador inventa os seus), então a comparação é feita
por pares de referências do mesmo trecho: os dois anotadores concordam quando ambos dizem
"mesma pessoa" ou ambos dizem "pessoas diferentes". Só entram referências (frame, detecção)
que os dois anotaram.

Uso:
    .venv/bin/python experiments/homography_improvement/task4/compare_annotators.py \\
        task4/references/<trecho>.json <outra pasta>/<trecho>.json [...]
    (argumentos em pares: anotador 1, anotador 2)
"""
import json
import sys
from itertools import combinations
from pathlib import Path


def load(path):
    refs = json.loads(Path(path).read_text())['references']
    return {(r['frame'], r['detection_index']): r['person'] for r in refs}


def agreement(a, b):
    """Pares (mesma pessoa?) em que os dois concordam, e as referências em comum."""
    common = sorted(set(a) & set(b))
    pairs = list(combinations(common, 2))
    agree = sum((a[x] == a[y]) == (b[x] == b[y]) for x, y in pairs)
    same_both = sum(a[x] == a[y] and b[x] == b[y] for x, y in pairs)
    same_any = sum(a[x] == a[y] or b[x] == b[y] for x, y in pairs)
    return {'refs_1': len(a), 'refs_2': len(b), 'em_comum': len(common), 'pares': len(pairs),
            'concordancia_pares': agree / max(1, len(pairs)),
            # Jaccard do "mesma pessoa": mais exigente, ignora os muitos pares de pessoas diferentes.
            'jaccard_mesma_pessoa': same_both / max(1, same_any)}


def main(paths):
    if len(paths) % 2:
        raise SystemExit('passe os arquivos em pares: anotador 1, anotador 2')
    for first, second in zip(paths[::2], paths[1::2]):
        print(Path(first).stem, agreement(load(first), load(second)))


if __name__ == '__main__':
    main(sys.argv[1:])
