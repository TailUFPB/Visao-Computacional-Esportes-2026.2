"""Demo em jogo ao vivo: captura um trecho da transmissão, detecta, separa os times e renderiza.

Para mostrar o pipeline num jogo que ninguém calibrou — numa reunião, por exemplo. Por isso
**não usa homografia**: a etapa `teams` do run_game.py filtra os recortes de ajuste pelo
polígono da quadra, o que exige `config/refined.json`, e esse arquivo só existe para câmera
calibrada à mão. Aqui o ajuste de cor usa todos os recortes de alta confiança do próprio
trecho, então roda em qualquer transmissão.

O que sai: posição e time de cada pessoa em vídeo. O que não sai: coordenada em metros,
distância percorrida, nada que dependa de projetar o pé no plano da quadra.

Este script grava um trecho e só depois processa. Para mostrar o jogo enquanto acontece,
processando sempre o frame mais recente, use scripts/ao_vivo.py.

Uso:
    # 1. capturar 60 s de uma transmissão ao vivo
    python scripts/demo_ao_vivo.py capturar <url> --segundos 60 --saida videos/aovivo/jogo.mp4

    # 2. processar e renderizar
    python scripts/demo_ao_vivo.py rodar videos/aovivo/jogo.mp4 --saida outputs/aovivo/jogo

    # medir a velocidade antes, em 30 frames
    python scripts/demo_ao_vivo.py rodar videos/aovivo/jogo.mp4 --medir 30
"""
import argparse
import json
import shutil
import subprocess
import sys
import time

T_INICIO = time.perf_counter()  # antes das importações pesadas: fecha a conta do processo inteiro
from contextlib import contextmanager
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'experiments/homography_improvement'))

PASSO_AJUSTE = 15
VAZIO_APOS = 60  # frames processados antes de julgar se há jogo


def programa(nome, pasta=None, procurar=shutil.which):
    """Caminho do executável: primeiro ao lado do Python em uso (o venv, onde o pip do projeto põe o
    yt-dlp, e que fica fora do PATH se o venv não estiver ativado), depois o PATH."""
    pasta = Path(sys.executable).parent if pasta is None else pasta
    for candidato in (pasta / f'{nome}.exe', pasta / nome):
        if candidato.is_file():
            return str(candidato)
    return procurar(nome)
VAZIO_MEDIA = 1.0  # pessoas por frame abaixo das quais não é jogo
CORES = {0: (80, 80, 240), 1: (90, 220, 90), 2: (240, 200, 80), -1: (160, 160, 160)}


# Fases que um ao vivo de verdade paga a cada frame. Ficam de fora a carga inicial (modelos,
# aquecimento, ajuste das cores) e a segunda leitura do vídeo, que só existe porque este demo
# infere tudo primeiro e desenha depois.
POR_FRAME = ['ler', 'detector', 'pose', 'tronco', 'classificar times', 'desenhar', 'gravar vídeo']
# O primeiro frame paga a compilação do detector (13 s com --otimizar no PC) e não entra nestas.
INFERENCIA = ['detector', 'pose', 'tronco']


class Cronometro:
    """Soma o tempo gasto em cada fase."""

    def __init__(self, relogio=time.perf_counter):
        self.relogio, self.t = relogio, {}

    @contextmanager
    def parte(self, nome):
        t0 = self.relogio()
        try:
            yield
        finally:
            self.t[nome] = self.t.get(nome, 0.0) + self.relogio() - t0


def cronometrado(itens, cron, nome):
    """Repassa os itens de um gerador contando o tempo de produzir cada um (ler e decodificar o frame)."""
    it = iter(itens)
    while True:
        with cron.parte(nome):
            try:
                item = next(it)
            except StopIteration:
                return
        yield item


def ao_vivo(tempos, n, fps_fonte, quadros=None):
    """Custo por frame de um ao vivo que lê, infere, classifica e desenha cada frame na hora:
    (segundos por frame, frames por segundo, 1 de cada quantos frames da fonte dá para processar).
    `quadros` diz em quantos frames cada fase foi medida, quando não foram os `n` (a inferência não
    conta o primeiro, que fica em 'primeiro frame')."""
    if not n:
        return 0.0, 0.0, 1
    quadros = quadros or {}
    por_frame = sum(tempos.get(f, 0.0) / max(quadros.get(f, n), 1) for f in POR_FRAME)
    pular = max(1, int(np.ceil(por_frame * fps_fonte - 1e-9)))
    return por_frame, (1 / por_frame if por_frame else 0.0), pular


def relatorio_tempos(cron, n, fps_fonte, destino, extra):
    total = sum(cron.t.values())
    quadros = {f: n - 1 for f in INFERENCIA} if 'primeiro frame' in cron.t and n > 1 else {}
    print('\nTEMPOS POR FASE  (segundos no total, por frame, % do tempo medido)')
    for nome, s in cron.t.items():
        por = f'{s / max(quadros.get(nome, n), 1):.4f}' if n and nome in POR_FRAME + ['ler (desenho)'] else '      '
        print(f'  {nome:<20} {s:8.2f} s  {por}  {100 * s / total if total else 0:5.1f}%')
    por_frame, fps, pular = ao_vivo(cron.t, n, fps_fonte, quadros)
    faltam = [f for f in POR_FRAME if f not in cron.t]
    print(f'AO VIVO, frame a frame: {por_frame:.3f} s/frame = {fps:.1f} fps; fonte a {fps_fonte:.0f} fps -> '
          f'processa 1 de cada {pular} (--pular {pular})'
          + (f'  [sem {", ".join(faltam)}: só a inferência]' if faltam else ''))
    destino.write_text(json.dumps({'fases_s': cron.t, 'frames': n, 'fps_fonte': fps_fonte,
                                   'ao_vivo_s_por_frame': por_frame, 'ao_vivo_fps': fps,
                                   'pular_para_acompanhar': pular, 'fora_da_conta': faltam, **extra},
                                  indent=2, ensure_ascii=False), encoding='utf-8')
    processo = time.perf_counter() - T_INICIO
    print(f'processo inteiro até aqui: {processo:.1f} s; fora das fases acima: {processo - total:.1f} s '
          '(importar bibliotecas, abrir o vídeo, gravar os caches)')
    dados = json.loads(destino.read_text(encoding='utf-8'))
    dados['processo_s'] = processo
    destino.write_text(json.dumps(dados, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'tempos: {destino}')


def aquecer_pose(estimador, ate=16):
    """Passa a pose por lotes de 1 a `ate` recortes antes do jogo. Na GPU AMD (ROCm), o primeiro
    lote de cada tamanho custa ~1 s; ao vivo, isso vira travadas no começo da transmissão, uma a
    cada número novo de jogadores em quadro. Os recortes têm formas diferentes, como num frame real,
    para o ultralytics levar todos a 256x256 e montar exatamente os kernels que o jogo vai usar."""
    for n in range(1, ate + 1):
        crops = [np.zeros((120 + 7 * i, 60 + 3 * i, 3), np.uint8) for i in range(n)]
        estimador.estimate_on_crops(crops, [(0, 0)] * n)


def frames(video, limite=None, passo=1):
    """Frames do vídeo, opcionalmente 1 de cada `passo`. O índice é o do vídeo original."""
    cap = cv2.VideoCapture(str(video))
    i = lidos = 0
    try:
        while limite is None or lidos < limite:
            ok, im = cap.read()
            if not ok:
                break
            if i % passo == 0:
                yield i, im
                lidos += 1
            i += 1
    finally:
        cap.release()


def erro(*linhas):
    """Sai com mensagem legível. Isto roda em demo ao vivo: traceback não ajuda ninguém."""
    for l in linhas:
        print(l, file=sys.stderr)
    raise SystemExit(1)


def capturar(args):
    """Baixa um trecho do stream ao vivo. yt-dlp resolve o HLS, ffmpeg corta a duração."""
    if not args.url.startswith(('http://', 'https://')):
        erro(f'isso não é uma URL: {args.url!r}',
             'passe o endereço da transmissão, por exemplo:',
             '  python scripts/demo_ao_vivo.py capturar https://www.youtube.com/watch?v=XXXX')
    saida = Path(args.saida)
    saida.parent.mkdir(parents=True, exist_ok=True)

    r = subprocess.run([programa('yt-dlp') or 'yt-dlp', '-g', '-f', args.formato, args.url],
                       capture_output=True, text=True)
    if r.returncode != 0:
        erro(f'yt-dlp não resolveu a transmissão (código {r.returncode}).',
             (r.stderr or r.stdout).strip(),
             '',
             f'O formato pedido foi {args.formato!r}. Se a transmissão não tiver essa altura,'
             ' veja o que existe com:',
             f'  yt-dlp -F {args.url}',
             'e escolha outro com --formato.')
    linhas = [l for l in r.stdout.strip().splitlines() if l.startswith('http')]
    if not linhas:
        erro('yt-dlp respondeu sem nenhuma URL de mídia.', r.stdout.strip())

    # `-nostdin`: sem isso, qualquer tecla digitada no terminal durante a captura vai para o
    # ffmpeg, e algumas o encerram. Colar o próximo comando enquanto ele roda mata a captura.
    # `frag_keyframe+empty_moov`: mp4 fragmentado, que fica legível mesmo interrompido. Um mp4
    # comum só escreve o índice (moov) no fim, então um corte no meio deixa o arquivo inútil.
    f = subprocess.run([programa('ffmpeg') or 'ffmpeg', '-nostdin', '-y', '-i', linhas[0], '-t', str(args.segundos),
                        '-c', 'copy', '-movflags', 'frag_keyframe+empty_moov', str(saida)],
                       capture_output=True, text=True)
    if f.returncode != 0:
        erro(f'ffmpeg falhou (código {f.returncode}).', f.stderr.strip()[-2000:])

    cap = cv2.VideoCapture(str(saida))
    n, fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS)
    largura, altura = int(cap.get(3)), int(cap.get(4))
    ok = cap.read()[0]
    cap.release()
    if not ok or n < 1:
        erro(f'{saida} saiu ilegível — a transmissão pode ter caído no meio da captura.')
    print(f'{saida}: {n} frames, {fps:.0f} fps, {largura}x{altura}')
    print(f'agora: python scripts/demo_ao_vivo.py rodar {saida} --medir 90')


def rodar(args):
    import torch
    torch.set_num_threads(args.threads)
    from src.detectors.players.rfdetr_detector import RFDETRDetector
    from src.pose.pose_estimator import PoseEstimator
    from src.teams.team_classifier_color import TeamClassifierColor
    from team_model import torso_crop
    import weights

    out = Path(args.saida)
    for sub in ['cache', 'videos']:
        (out / sub).mkdir(parents=True, exist_ok=True)

    # O pipeline da Task 4 roda sem otimizar, para o cache ficar bit-a-bit reprodutível. Numa
    # demo isso não importa e a otimização vale: meça com --medir antes e depois.
    cron = Cronometro()
    with cron.parte('carregar detector'):
        detector = RFDETRDetector(weights_path=str(weights.detector_path()), confidence=args.confianca,
                                  optimize_inference=args.otimizar, resolution=args.resolucao)
    # Mesmo filtro do pipeline: só `player`. Ver docs/task4-chaves/filtro-de-classe.md.
    nomes = detector.class_names
    pares = nomes.items() if isinstance(nomes, dict) else enumerate(nomes)
    ids_jogador = {int(k) for k, v in pares if str(v).lower() == 'player'}
    from devices import torch_device
    with cron.parte('carregar pose'):
        estimador = PoseEstimator(weights_path=str(weights.pose_path()), image_size=256,
                                  keypoint_conf_threshold=.4, device=torch_device('pose'))
    if estimador.device != 'cpu':  # na CPU não há esse custo
        print('aquecendo a pose para lotes de 1 a 16 jogadores...', flush=True)
        with cron.parte('aquecer pose'):
            aquecer_pose(estimador)

    limite = args.medir or None
    t0 = time.perf_counter()
    t_regime = None  # tempo após o primeiro frame, que carrega o warm-up dos modelos
    quadros, deteccoes, poses, recortes_ajuste, frames_proc = [], [], [], [], []
    for k, (i, im) in enumerate(cronometrado(frames(args.video, limite, args.pular), cron, 'ler')):
        if k == 1:
            t_regime = time.perf_counter()
        with cron.parte('detector' if k else 'primeiro frame'):
            ds = [d for d in detector.detect(im) if int(d[5]) in ids_jogador]
        crops, origens, caixas, indices = [], [], [], []
        for j, d in enumerate(ds):
            x1, y1, x2, y2 = d[:4]
            w, h = x2 - x1, y2 - y1
            a, b = max(0, int(x1 - w * .12)), max(0, int(y1 - h * .08))
            c, e = min(im.shape[1], int(x2 + w * .12)), min(im.shape[0], int(y2 + h * .08))
            if c <= a or e <= b:
                continue
            crops.append(im[b:e, a:c]); origens.append((a, b))
            caixas.append(np.array(d[:4])); indices.append(j)
        ps = [None] * len(ds)
        with cron.parte('pose' if k else 'primeiro frame'):
            for idx, p in zip(indices, estimador.estimate_on_crops(crops, origens, caixas)):
                ps[idx] = p
        with cron.parte('tronco' if k else 'primeiro frame'):
            troncos = [torso_crop(im, d, p) for d, p in zip(ds, ps)]
        deteccoes.append(ds); poses.append(ps); quadros.append(troncos); frames_proc.append(i)
        if k % PASSO_AJUSTE == 0:
            recortes_ajuste += [t for d, t in zip(ds, troncos) if d[4] >= .6 and t.size]
        if k % 30 == 0:
            print(f'frame {i}  pessoas {len(ds)}  {time.perf_counter() - t0:.1f}s', flush=True)
        # Transmissão em vinheta, intervalo ou "next game" não tem jogo em quadra. Sem isto o
        # trecho inteiro é processado para só então faltar recorte e tudo ser perdido. Num 3x3
        # esperam-se 6 jogadoras mais arbitragem, então menos de uma pessoa por frame na média
        # não é jogo — nem com alguém de público aparecendo em alguns frames.
        if k == VAZIO_APOS - 1:
            media = sum(len(d) for d in deteccoes) / len(deteccoes)
            if media < args.vazio_media:
                erro(f'quase ninguém detectado nos primeiros {VAZIO_APOS} frames processados '
                     f'(média de {media:.1f} pessoa por frame).',
                     'A transmissão provavelmente está em vinheta, intervalo ou "next game".',
                     'Confira o que está no ar e capture de novo com a bola rolando.',
                     'Se o trecho for mesmo assim, rode com --vazio-media 0 para seguir.')

    n = len(deteccoes)
    fim = time.perf_counter()
    total = fim - t0
    # Em regime: sem o primeiro frame, que paga o carregamento dos pesos. É esse o número que
    # vale para estimar quanto tempo um trecho vai levar.
    regime = (fim - t_regime) / max(n - 1, 1) if t_regime else total / max(n, 1)
    fps_video = cv2.VideoCapture(str(args.video)).get(cv2.CAP_PROP_FPS) or 30
    fps_saida = fps_video / args.pular
    fator = regime * fps_saida  # <=1 significa que acompanha a transmissão
    print(f'\ninferência: {n} frames em {total:.1f}s (1 de cada {args.pular})')
    print(f'  com warm-up: {total / max(n, 1):.3f}s/frame')
    print(f'  em regime:   {regime:.3f}s/frame')
    print(f'fonte a {fps_video:.0f} fps, processando {fps_saida:.1f} fps: {fator:.1f}x o tempo real'
          f' — {"acompanha ao vivo" if fator <= 1 else "NÃO acompanha ao vivo"}')
    if fator > 1:
        print(f'  para acompanhar, use --pular {int(np.ceil(regime * fps_video))}'
              f' (saída a {fps_video / np.ceil(regime * fps_video):.1f} fps)')
    print(f'estimativa: 60 s de transmissão levam ~{60 * fator / 60:.1f} min para processar')
    if args.medir:
        relatorio_tempos(cron, n, fps_video, out / 'tempos.json', {'otimizar': args.otimizar, 'resolucao': args.resolucao, 'pular': args.pular, 'dispositivo_pose': estimador.device})
        return

    # Sem recortes de tronco suficientes não há como agrupar cor. Isso não justifica perder a
    # inferência inteira: o vídeo sai com todo mundo em cinza e o aviso fica explícito.
    clf = None
    if len(recortes_ajuste) >= args.grupos:
        clf = TeamClassifierColor(n_groups=args.grupos, torso_band=(0., 1.))
        try:
            with cron.parte('ajustar times'):
                clf.fit(recortes_ajuste)
            print(f'times ajustados em {len(recortes_ajuste)} recortes')
        except ValueError as e:
            clf = None
            print(f'ajuste de time falhou ({e})', file=sys.stderr)
    if clf is None:
        print(f'SEM SEPARAÇÃO DE TIMES: só {len(recortes_ajuste)} recortes de tronco válidos.',
              'O vídeo sai com as caixas em cinza.', file=sys.stderr)

    rotulos = []
    for troncos in quadros:
        if clf is None:
            rotulos.append([-1] * len(troncos))
            continue
        validos = [t for t in troncos if t.size]
        with cron.parte('classificar times'):
            times, _ = clf.predict_with_confidence(validos) if validos else ([], [])
        it = iter(times)
        rotulos.append([int(next(it)) if t.size else -1 for t in troncos])

    # `frame` é o índice no vídeo original, não a posição na lista — com --pular eles diferem.
    with (out / 'cache/detections.jsonl').open('w') as f:
        for i, ds in zip(frames_proc, deteccoes):
            f.write(json.dumps({'frame': i, 'detections': ds}) + '\n')
    with (out / 'cache/teams_cor.jsonl').open('w') as f:
        for i, r in zip(frames_proc, rotulos):
            f.write(json.dumps({'frame': i, 'grupos': r}) + '\n')

    destino = str(out / 'videos/demo.mp4')
    escritor = None
    for k, (i, im) in enumerate(cronometrado(frames(args.video, n, args.pular), cron, 'ler (desenho)')):
        if escritor is None:
            escritor = cv2.VideoWriter(destino, cv2.VideoWriter_fourcc(*'mp4v'), fps_saida,
                                       (im.shape[1], im.shape[0]))
        with cron.parte('desenhar'):
            for d, g in zip(deteccoes[k], rotulos[k]):
                x1, y1, x2, y2 = (int(round(v)) for v in d[:4])
                cor = CORES.get(g, CORES[-1])
                cv2.rectangle(im, (x1, y1), (x2, y2), cor, 2)
                cv2.putText(im, f'g{g}', (x1, y1 - 4), 0, .5, cor, 2)
        with cron.parte('gravar vídeo'):
            escritor.write(im)
    if escritor:
        with cron.parte('gravar vídeo'):
            escritor.release()

    por_frame = [len(d) for d in deteccoes]
    print(f'pessoas por frame: média {np.mean(por_frame):.1f}  mediana {np.median(por_frame):.0f}  '
          f'mín {min(por_frame)}  máx {max(por_frame)}')
    print(f'vídeo: {destino}')
    relatorio_tempos(cron, n, fps_video, out / 'tempos.json', {'otimizar': args.otimizar, 'resolucao': args.resolucao, 'pular': args.pular, 'dispositivo_pose': estimador.device})


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='comando', required=True)

    c = sub.add_parser('capturar', help='baixa um trecho de uma transmissão ao vivo')
    c.add_argument('url')
    c.add_argument('--segundos', type=int, default=60)
    c.add_argument('--saida', default='videos/aovivo/jogo.mp4')
    # `bestvideo` e não `best`: transmissão do YouTube serve vídeo e áudio separados, então
    # `best` não encontra nada. A demo não usa áudio.
    c.add_argument('--formato', default='bestvideo[height<=720]')
    c.set_defaults(func=capturar)

    r = sub.add_parser('rodar', help='detecta, separa os times e renderiza')
    r.add_argument('video')
    r.add_argument('--saida', default='outputs/aovivo/jogo')
    r.add_argument('--grupos', type=int, default=3, help='grupos de cor: 2 times + arbitragem')
    r.add_argument('--confianca', type=float, default=.2)
    r.add_argument('--threads', type=int, default=2)
    r.add_argument('--otimizar', action='store_true',
                   help='otimiza o detector (no Mac ficou MAIS LENTO; na GPU, meça antes de usar)')
    r.add_argument('--resolucao', type=int, default=576, metavar='PX',
                   help='lado da imagem do detector, múltiplo de 32 (treinado a 576). Menor é mais rápido '
                        'e perde jogador de longe: meça com scripts/medir_resolucao.py antes de baixar')
    r.add_argument('--vazio-media', type=float, default=VAZIO_MEDIA, dest='vazio_media',
                   metavar='X', help='desiste se os primeiros frames tiverem menos de X pessoas '
                                     'por frame; 0 desliga a checagem')
    r.add_argument('--pular', type=int, default=1, metavar='N',
                   help='processa 1 de cada N frames, para acompanhar uma transmissão ao vivo')
    r.add_argument('--medir', type=int, metavar='N',
                   help='só mede a velocidade em N frames, sem renderizar')
    r.set_defaults(func=rodar)

    args = p.parse_args()
    if getattr(args, 'resolucao', 576) % 32:
        p.error(f'--resolucao {args.resolucao} não é múltiplo de 32 (o RF-DETR Medium recusa)')
    args.func(args)


if __name__ == '__main__':
    main()
