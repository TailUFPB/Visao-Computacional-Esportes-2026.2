"""Por que pose e Re-ID ficam mais lentos na GPU que na CPU? Mede as hipóteses uma a uma.

Hipótese: cada frame tem um número diferente de jogadores, então o lote muda de tamanho e a GPU
(MIOpen, no ROCm) procura ou compila kernels a cada tamanho novo. O detector não sofre isso porque
a imagem dele tem sempre o mesmo tamanho. Se for isso:
  - no modo "variável", o primeiro frame de cada tamanho de lote é muito mais lento que os repetidos;
  - "lote fixo" (completa o lote até um tamanho só) e "pré-aquecido" (passa por todos os tamanhos
    antes de medir) ficam muito mais rápidos que "variável";
  - MIOPEN_FIND_MODE=FAST, que encurta essa procura, também ajuda.
Se nada disso mudar o tempo, a hipótese cai e a causa é outra (custo fixo por chamada, cópia, etc.).

Cada variante roda num processo novo (senão a segunda herda o aquecimento da primeira) e passa duas
vezes pelos mesmos frames: a 1ª passada mostra o custo frio, a 2ª o regime, que é o que vale num jogo
longo. O diagnostico_pc.py mede 15 frames espaçados, quase todos com tamanho de lote novo: se o custo
for só de primeira vez, ele exagera o tempo da GPU.

Usa as caixas do cache da Task 4 (outputs/task4/<trecho>/cache/detections.jsonl), as mesmas que o
pipeline usa, e os frames seguidos do vídeo, como no jogo. Não precisa do peso do detector.
Também confere que lote fixo dá a mesma saída que lote variável.

Uso, na raiz do repositório (Windows):
    .venv\\Scripts\\python scripts\\medir_gpu.py
Grava medir_gpu.txt na raiz.
"""
import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'experiments/homography_improvement'), str(ROOT / 'scripts')]

TRECHO = 'Paulista_E2_DRIBLE_CERTO_IFC_vs_UNIMED_COHAB_130s'
LOTE_FIXO = 16
VARIANTES = ['variável', 'lote fixo', 'pré-aquecido']
AMBIENTES = [('padrão', {}), ('MIOPEN_FIND_MODE=FAST', {'MIOPEN_FIND_MODE': 'FAST'})]


def lote_fixo(n, tamanho=LOTE_FIXO):
    """Tamanhos de chamada para n recortes com lote fixo: pedaços de `tamanho`, o último completado."""
    return [tamanho] * (-(-n // tamanho)) if n else []


def resumo(tempos, tamanhos):
    """Mediana, média e p90 em segundos; e, separando a primeira vez de cada tamanho de lote, a média
    das primeiras e a das repetidas. É aí que aparece custo de compilação por tamanho."""
    vistos, primeiras, repetidas = set(), [], []
    for t, n in zip(tempos, tamanhos):
        (repetidas if n in vistos else primeiras).append(t)
        vistos.add(n)
    ordenados = sorted(tempos)
    return {'mediana': statistics.median(tempos), 'media': statistics.fmean(tempos),
            'p90': ordenados[min(len(ordenados) - 1, int(.9 * len(ordenados)))],
            'tamanhos': len(vistos),
            'primeira_vez': statistics.fmean(primeiras) if primeiras else None,
            'repetida': statistics.fmean(repetidas) if repetidas else None}


def veredito(r):
    """Lê os resumos da 1ª passada e separa as duas perguntas: (1) cada tamanho novo de lote custa
    caro na primeira vez? (2) lote fixo ou pré-aquecimento mudam a mediana? A (1) pode ser sim e a (2)
    não: o custo some depois que o tamanho aparece uma vez, e num jogo longo isso é pouco."""
    linhas = []
    for etapa in ('reid', 'pose'):
        var, fixo, aq = r.get(f'{etapa} variável'), r.get(f'{etapa} lote fixo'), r.get(f'{etapa} pré-aquecido')
        if not var:
            continue
        melhor = min(x['mediana'] for x in (var, fixo, aq) if x)
        salto = (var['primeira_vez'] / var['repetida']) if var.get('primeira_vez') and var.get('repetida') else None
        if salto and salto > 3:
            custo = (f'custo de 1ª vez CONFIRMADO: cada tamanho novo de lote custa {var["primeira_vez"]:.2f} s '
                     f'({salto:.0f}× o repetido)')
        else:
            custo = 'sem custo de 1ª vez' + (f' ({salto:.1f}×)' if salto else '')
        if melhor < .5 * var['mediana']:
            efeito = f'lote fixo/pré-aquecido caem de {var["mediana"]:.3f} para {melhor:.3f} s/frame'
        else:
            efeito = f'lote fixo/pré-aquecido não mudam a mediana ({var["mediana"]:.3f} s/frame)'
        linhas.append(f'{etapa}: {custo}; {efeito}')
    return linhas


def regime(gpu, cpu):
    """Compara a 2ª passada (regime) da melhor variante na GPU com a da CPU sem truque, por etapa."""
    linhas = []
    for etapa in ('reid', 'pose'):
        g = {k: v for k, v in gpu.items() if k.startswith(etapa) and v}
        c = cpu.get(f'{etapa} variável')
        if not g or not c:
            continue
        nome, melhor = min(g.items(), key=lambda kv: kv[1]['mediana'])
        quem = 'GPU' if melhor['mediana'] < c['mediana'] else 'CPU'
        linhas.append(f'{etapa}: em regime, GPU ({nome}) {melhor["mediana"]:.3f} × CPU {c["mediana"]:.3f} s/frame -> {quem}')
    return linhas


def sincronizar(dev):
    import torch
    if dev.startswith('cuda'):
        torch.cuda.synchronize()
    elif dev == 'mps':
        torch.mps.synchronize()


def carregar(trecho, quantos):
    import cv2
    from diagnostico_pc import video_real
    video = ROOT / 'videos/paulista/trechos' / f'{trecho}.mp4'
    cache = ROOT / 'outputs/task4' / trecho / 'cache/detections.jsonl'
    if not video_real(video) or not video.is_file() or not cache.is_file():
        raise SystemExit(f'falta {video} ou {cache}')
    linhas = [json.loads(l) for l in cache.read_text().splitlines()[:quantos]]
    cap = cv2.VideoCapture(str(video))
    frames = []
    for _ in linhas:
        ok, im = cap.read()
        if not ok:
            break
        frames.append(im)
    cap.release()
    return frames, [l['detections'] for l in linhas[:len(frames)]]


def medir(dev, frames, caixas, aquecer, etapa, variante):
    import cv2
    import numpy as np
    import torch
    from cache_reid import crop_tensor, load_model
    from src.pose.pose_estimator import PoseEstimator
    torch.set_num_threads(2)
    r = {}

    entradas = [torch.stack([crop_tensor(im, b) for b in bs]) if bs else None for im, bs in zip(frames, caixas)]
    modelo = load_model('x1_0').to(dev) if etapa == 'reid' else None

    def reid(x, fixo):
        if x is None:
            return None
        if not fixo:
            return modelo(x.to(dev)).cpu()
        partes = []
        for i in range(0, len(x), LOTE_FIXO):
            p = x[i:i + LOTE_FIXO]
            cheio = torch.cat([p, p.new_zeros((LOTE_FIXO - len(p), *p.shape[1:]))]) if len(p) < LOTE_FIXO else p
            partes.append(modelo(cheio.to(dev)).cpu()[:len(p)])
        return torch.cat(partes)

    recortes = []
    for im, bs in zip(frames, caixas):
        crops, origens, caixas_f = [], [], []
        for x1, y1, x2, y2 in (b[:4] for b in bs):  # mesma margem do cache_inference.pose
            w, h = x2 - x1, y2 - y1
            a, b_ = max(0, int(x1 - w * .12)), max(0, int(y1 - h * .08))
            c, d = min(im.shape[1], int(x2 + w * .12)), min(im.shape[0], int(y2 + h * .08))
            if c > a and d > b_:
                crops.append(im[b_:d, a:c]); origens.append((a, b_)); caixas_f.append(np.array([x1, y1, x2, y2]))
        recortes.append((crops, origens, caixas_f))
    estimador = PoseEstimator(weights_path=str(ROOT / 'models/pose/yolo11n-pose.pt'), image_size=256,
                              keypoint_conf_threshold=.4, device=dev) if etapa == 'pose' else None
    falso = np.zeros((64, 32, 3), np.uint8)
    velocidade = []

    def pose(rec, fixo):
        crops, origens, cx = rec
        if not crops:
            return []
        if fixo:
            alvo = sum(lote_fixo(len(crops)))
            crops = crops + [falso] * (alvo - len(crops))
            origens = origens + [(0, 0)] * (alvo - len(origens))
            cx = cx + [None] * (alvo - len(cx))
        res = estimador.model.predict(source=crops, conf=estimador.confidence, imgsz=estimador.image_size,
                                      device=dev, verbose=False)
        velocidade.append(res[0].speed)
        n = len(rec[0])
        return [None if k.keypoints is None else k.keypoints.data.cpu().numpy() for k in res[:n]]

    def rodar(nome, fn, itens, tamanhos, pre=None):
        with torch.inference_mode():
            for it in itens[:aquecer]:
                fn(it)
            if pre:
                pre()
            for passada in (1, 2):
                velocidade.clear()
                tempos, saida = [], []
                for it in itens[aquecer:]:
                    sincronizar(dev)
                    t0 = time.perf_counter()
                    saida.append(fn(it))
                    sincronizar(dev)
                    tempos.append(time.perf_counter() - t0)
                r[passada] = resumo(tempos, tamanhos[aquecer:])
                if velocidade:
                    r[passada]['ultralytics_ms'] = {k: statistics.fmean(v[k] for v in velocidade) for k in velocidade[0]}
        r['saida'] = saida

    tam_reid = [0 if x is None else len(x) for x in entradas]
    tam_pose = [len(c) for c, _, _ in recortes]
    maior_r, maior_p = max(tam_reid), max(tam_pose)

    def pre_reid():
        for n in range(1, maior_r + 1):
            modelo(torch.zeros((n, 3, 256, 128)).to(dev)).cpu()

    def pre_pose():
        for n in range(1, maior_p + 1):
            estimador.model.predict(source=[falso] * n + [np.zeros((80, 40, 3), np.uint8)], imgsz=256, device=dev,
                                    verbose=False)
            estimador.model.predict(source=[falso] * n, imgsz=256, device=dev, verbose=False)

    fixo = variante == 'lote fixo'
    pre = variante == 'pré-aquecido'
    if etapa == 'reid':
        rodar(variante, lambda x: reid(x, fixo), entradas, tam_reid, pre_reid if pre else None)
        r['saida'] = [None if x is None else x.numpy().tolist() for x in r['saida']]
    else:
        rodar(variante, lambda x: pose(x, fixo), recortes, tam_pose, pre_pose if pre else None)
        r['saida'] = [[None if k is None else k[..., :2].tolist() for k in quadro] for quadro in r['saida']]
    r['lotes'] = sorted(set(tam_reid if etapa == 'reid' else tam_pose))
    return r


def filho(a):
    import torch
    frames, caixas = carregar(a.trecho, a.aquecer + a.frames)
    r = medir(a.dispositivo, frames, caixas, a.aquecer, a.etapa, a.variante)
    print(json.dumps({'torch': torch.__version__, **r}))


def diferenca(a, b, etapa):
    """Maior diferença entre a saída de duas variantes. Re-ID: valor do vetor, por frame.
    Pose: pixels, por recorte (recorte sem pessoa, ou com número de pessoas diferente, fica de fora)."""
    import numpy as np
    m = 0.0
    for x, y in zip(a, b):
        if x is None or y is None:
            continue
        pares = zip(x, y) if etapa == 'pose' else [(x, y)]
        for u, v in pares:
            if u is not None and v is not None and np.shape(u) == np.shape(v) and np.size(u):
                m = max(m, float(np.nanmax(np.abs(np.array(u, float) - np.array(v, float)))))
    return m


def auto():
    import torch
    if torch.cuda.is_available():
        return 'cuda'
    return 'mps' if getattr(torch.backends, 'mps', None) and torch.backends.mps.is_available() else 'cpu'


def formatar(rotulo, r):
    linhas = [f'\n== {rotulo}']
    for nome, por_passada in r.items():
        for passada, v in por_passada.items():
            extra = ''
            if v.get('primeira_vez') is not None and v.get('repetida') is not None:
                extra = f'  | 1ª vez de cada tamanho {v["primeira_vez"]:.3f}, repetido {v["repetida"]:.3f}'
            linhas.append(f'  {nome:<20} passada {passada}: mediana {v["mediana"]:.3f}  média {v["media"]:.3f}'
                          f'  p90 {v["p90"]:.3f} s/frame{extra}')
            if v.get('ultralytics_ms'):
                linhas.append('      ultralytics por imagem (ms): ' +
                              ', '.join(f'{k} {x:.1f}' for k, x in v['ultralytics_ms'].items()))
    return linhas


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--trecho', default=TRECHO)
    p.add_argument('--frames', type=int, default=90, help='frames medidos, seguidos, como no jogo')
    p.add_argument('--aquecer', type=int, default=5)
    p.add_argument('--dispositivo', default=None, help='padrão: cuda (AMD aparece assim), senão mps, senão cpu')
    p.add_argument('--sem-cpu', action='store_true', help='pula a linha de base em CPU')
    p.add_argument('--filho', action='store_true', help=argparse.SUPPRESS)
    p.add_argument('--etapa', choices=['reid', 'pose'], help=argparse.SUPPRESS)
    p.add_argument('--variante', choices=VARIANTES, help=argparse.SUPPRESS)
    a = p.parse_args()
    if a.filho:
        return filho(a)
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(errors='replace')

    dev = a.dispositivo or auto()
    rodadas = [(f'{dev}, ambiente {r}', dev, env) for r, env in AMBIENTES] if dev.startswith('cuda') else \
        [(dev, dev, {})]
    if not a.sem_cpu and dev != 'cpu':
        rodadas.append(('cpu (linha de base)', 'cpu', {}))
    saida = [f'medir_gpu  trecho {a.trecho}, {a.frames} frames seguidos, {a.aquecer} de aquecimento, 2 passadas']
    por_rodada = {}
    for rotulo, d, env in rodadas:
        r, saidas, lotes, versao = {}, {}, {}, ''
        for etapa in ('reid', 'pose'):
            for variante in (VARIANTES if d != 'cpu' else ['variável']):
                nome = f'{etapa} {variante}'
                print(f'rodando: {rotulo}, {nome} ...', flush=True)
                cmd = [sys.executable, __file__, '--filho', '--dispositivo', d, '--trecho', a.trecho, '--etapa', etapa,
                       '--variante', variante, '--frames', str(a.frames), '--aquecer', str(a.aquecer)]
                out = subprocess.run(cmd, capture_output=True, text=True, encoding='utf-8', errors='replace',
                                     env={**os.environ, **env}, cwd=ROOT)
                ultima = next((l for l in reversed(out.stdout.splitlines()) if l.startswith('{')), None)
                if out.returncode or not ultima:
                    saida += [f'\n== {rotulo}, {nome}: FALHOU (código {out.returncode})',
                              (out.stderr or out.stdout).strip()[-1500:]]
                    continue
                dados = json.loads(ultima)
                versao = dados['torch']
                r[nome] = {1: dados['1'], 2: dados['2']}  # o JSON transforma as chaves 1 e 2 em texto
                saidas[nome], lotes[etapa] = dados['saida'], dados['lotes']
        saida += formatar(f'{rotulo}  (torch {versao})', r)
        if lotes:
            saida.append('  lotes vistos: ' + ', '.join(f'{k} {v}' for k, v in lotes.items()))
        for etapa in ('reid', 'pose'):
            if f'{etapa} lote fixo' in saidas and f'{etapa} variável' in saidas:
                saida.append(f'  {etapa}: lote fixo × variável difere no máximo '
                             f'{diferenca(saidas[f"{etapa} variável"], saidas[f"{etapa} lote fixo"], etapa):.2e}')
        if d != 'cpu':
            saida += ['  ' + l for l in veredito({k: v[1] for k, v in r.items()})]
        por_rodada[rotulo] = (d, {k: v[2] for k, v in r.items()})
        print('\n'.join(saida[-14:]), flush=True)
    cpu = next((v for d, v in por_rodada.values() if d == 'cpu'), None)
    if cpu:
        saida.append('\nREGIME (2ª passada)')
        for rotulo, (d, v) in por_rodada.items():
            if d != 'cpu':
                saida += [f'  [{rotulo}] ' + l for l in regime(v, cpu)]
    (ROOT / 'medir_gpu.txt').write_text('\n'.join(saida) + '\n', encoding='utf-8')
    print(f'\nRelatório: {ROOT / "medir_gpu.txt"}')


if __name__ == '__main__':
    main()
