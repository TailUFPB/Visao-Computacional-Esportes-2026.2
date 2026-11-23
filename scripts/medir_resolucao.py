"""Quanto o detector acelera com resolução menor, e quantos jogadores ele perde.

O detector (RF-DETR Medium, treinado a 576 px) é ~80% do custo do ao vivo no PC: 0,083 de 0,115 s
por frame. Ele aceita qualquer resolução múltipla de 32, e o tempo cai com o número de pixels. O
risco é perder jogador pequeno (o de longe, do outro lado da quadra).

Para cada resolução, mede o tempo por frame em regime (depois de uma passada de aquecimento) e
compara as caixas de jogador com as da própria resolução de 576 no mesmo frame:
  - achados: fração das caixas de 576 que a resolução menor também acha (IoU >= 0,5);
  - achados pequenos: o mesmo, só para o terço de caixas mais baixas (os jogadores de longe);
  - sobras: caixas que só a resolução menor acha;
  - IoU médio dos pares: se as caixas ficam no mesmo lugar.
A referência é 576, não o gabarito: mede quanto se perde ao trocar, não o acerto absoluto.

Uso, na raiz do repositório (Windows):
    .venv\\Scripts\\python scripts\\medir_resolucao.py
Grava medir_resolucao.txt na raiz.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'experiments/homography_improvement'), str(ROOT / 'scripts')]

TRECHO = 'Paulista_E2_DRIBLE_CERTO_IFC_vs_UNIMED_COHAB_130s'
REFERENCIA = 576
RESTO_PC = 0.032  # ao vivo no PC sem o detector (9007271): 0,115 - 0,083 s/frame


def resolucoes(texto):
    """Lista pedida, com 576 na frente (é a referência). Só múltiplos de 32: o RF-DETR Medium
    recusa o resto ('divisible by 32')."""
    pedidas = [int(x) for x in texto.split(',') if x.strip()]
    ruins = [r for r in pedidas if r % 32 or r <= 0]
    if ruins:
        raise SystemExit(f'resolução precisa ser múltipla de 32: {ruins}')
    return [REFERENCIA] + [r for r in dict.fromkeys(pedidas) if r != REFERENCIA]


def iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    uniao = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / uniao if uniao > 0 else 0.0


def casar(ref, cand, minimo=.5):
    """Pares (i_ref, j_cand, iou) um a um, do maior IoU para o menor, só acima de `minimo`."""
    todos = sorted(((iou(r, c), i, j) for i, r in enumerate(ref) for j, c in enumerate(cand)), reverse=True)
    usados_r, usados_c, pares = set(), set(), []
    for v, i, j in todos:
        if v < minimo:
            break
        if i not in usados_r and j not in usados_c:
            usados_r.add(i); usados_c.add(j); pares.append((i, j, v))
    return pares


def comparar(ref_frames, cand_frames, minimo=.5):
    alturas = [b[3] - b[1] for f in ref_frames for b in f]
    corte = np.percentile(alturas, 100 / 3) if alturas else 0
    total = achados = pequenos = pequenos_achados = sobras = 0
    ious = []
    for ref, cand in zip(ref_frames, cand_frames):
        pares = casar(ref, cand, minimo)
        casados = {i for i, _, _ in pares}
        total += len(ref); achados += len(pares); sobras += len(cand) - len(pares)
        ious += [v for _, _, v in pares]
        for i, b in enumerate(ref):
            if b[3] - b[1] <= corte:
                pequenos += 1
                pequenos_achados += i in casados
    return {'ref': total, 'achados': achados / total if total else 1.0,
            'achados_pequenos': pequenos_achados / pequenos if pequenos else 1.0,
            'altura_pequenos_px': float(corte), 'sobras': sobras,
            'iou_medio': float(np.mean(ious)) if ious else 0.0}


def auto():
    import torch
    if torch.cuda.is_available():
        return 'cuda'
    return 'mps' if torch.backends.mps.is_available() else 'cpu'


def carregar_frames(trecho, quantos, passo):
    from diagnostico_pc import ler_frames
    video = ROOT / 'videos/paulista/trechos' / f'{trecho}.mp4'
    imagens = ler_frames(video, quantos, passo)
    if len(imagens) < quantos:
        raise SystemExit(f'{video}: só {len(imagens)} frames legíveis de {quantos}')
    return imagens


def medir(resolucao, imagens, dev, limiar):
    """(segundos por frame em regime, caixas de jogador por frame)."""
    import cv2
    import torch
    from PIL import Image
    from rfdetr import RFDETRMedium
    import weights
    modelo = RFDETRMedium(pretrain_weights=str(weights.detector_path()), resolution=resolucao, device=dev)
    ids = {int(k) for k, v in modelo.class_names.items() if str(v).lower() == 'player'}
    rgb = [Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)) for im in imagens]

    def caixas(im):
        d = modelo.predict(im, threshold=limiar)
        return d.xyxy[np.isin(d.class_id, list(ids))].tolist()

    for im in rgb:  # aquecimento: uma passada inteira, como no diagnóstico
        caixas(im)
    t0 = time.perf_counter()
    saida = [caixas(im) for im in rgb]
    tempo = (time.perf_counter() - t0) / len(rgb)
    del modelo
    if dev.startswith('cuda'):
        torch.cuda.empty_cache()
    return tempo, saida


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--resolucoes', default='576,512,448,384,320')
    p.add_argument('--trecho', default=TRECHO)
    p.add_argument('--frames', type=int, default=150)
    p.add_argument('--passo', type=int, default=2, help='1 de cada N frames, para cobrir mais jogo')
    p.add_argument('--limiar', type=float, default=.2, help='o mesmo --confianca do demo')
    p.add_argument('--dispositivo', default=None)
    a = p.parse_args()
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(errors='replace')
    lista = resolucoes(a.resolucoes)
    dev = a.dispositivo or auto()
    imagens = carregar_frames(a.trecho, a.frames, a.passo)

    linhas = [f'medir_resolucao  {a.trecho}, {a.frames} frames (1 de cada {a.passo}), {dev}, limiar {a.limiar}',
              'referência: as caixas da própria resolução 576; tempo em regime, depois de uma passada de aquecimento',
              '',
              f'{"resolução":>9} {"s/frame":>8} {"x 576":>6} {"ao vivo*":>9} {"achados":>8} {"pequenos":>9} '
              f'{"sobras":>7} {"IoU":>5}']
    ref = None
    tempo_ref = None
    for r in lista:
        print(f'rodando {r} ...', flush=True)
        try:
            tempo, caixas = medir(r, imagens, dev, a.limiar)
        except Exception as e:  # uma resolução que falha não derruba as outras
            linhas.append(f'{r:>9} FALHOU: {type(e).__name__}: {str(e)[:200]}')
            print(linhas[-1], flush=True)
            continue
        if r == REFERENCIA:
            ref, tempo_ref = caixas, tempo
        if ref is None:
            linhas.append(f'{r:>9} sem a referência de 576 para comparar')
            continue
        c = comparar(ref, caixas)
        vivo = tempo + RESTO_PC
        linhas.append(f'{r:>9} {tempo:8.3f} {tempo / tempo_ref:6.2f} {1 / vivo:6.1f} fps {100 * c["achados"]:7.1f}% '
                      f'{100 * c["achados_pequenos"]:8.1f}% {c["sobras"]:7d} {c["iou_medio"]:5.2f}')
        print(linhas[-1], flush=True)
    if ref is not None:
        c = comparar(ref, ref)
        linhas += ['', f'{c["ref"]} caixas de jogador na referência; "pequenos" = altura até {c["altura_pequenos_px"]:.0f} px '
                       '(o terço mais baixo, os de longe)',
                   f'* ao vivo = detector + {RESTO_PC} s/frame do resto (pose, tronco, times, desenho), medido no PC']
    (ROOT / 'medir_resolucao.txt').write_text('\n'.join(linhas) + '\n', encoding='utf-8')
    print('\n'.join(linhas))
    print(f'\nRelatório: {ROOT / "medir_resolucao.txt"}')


if __name__ == '__main__':
    main()
