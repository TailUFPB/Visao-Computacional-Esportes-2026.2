"""Ao vivo de verdade: lê a transmissão, detecta, separa os times e mostra cada frame na hora.

O demo_ao_vivo.py grava um trecho e só depois processa: quem assiste vê o jogo de um minuto atrás.
Aqui um leitor em segundo plano puxa os frames da transmissão sem parar e guarda só o mais recente;
o processamento pega sempre esse, e os que chegaram enquanto ele trabalhava são descartados. Assim
toda a velocidade do PC vira frame na tela (no PC, ~8,7 fps a 576 px), em vez de pular um número
fixo de frames e deixar folga parada.

Mede, e imprime no fim:
  - fps na tela (frames processados por segundo de relógio) e quantos frames foram descartados;
  - atraso: da chegada do frame ao leitor até ele aparecer na tela. O atraso da própria
    transmissão (buffer do YouTube, rede) vem antes disso e não depende do PC: não entra aqui;
  - o tempo de cada fase, inclusive "mostrar" (a janela) e "esperar frame".

Sem homografia, como o demo: posição e time de cada pessoa, nada em metros.

Uso, na raiz do repositório (Windows):
    .venv\\Scripts\\python scripts\\ao_vivo.py https://www.youtube.com/watch?v=XXXX --segundos 120
    .venv\\Scripts\\python scripts\\ao_vivo.py videos\\paulista\\trechos\\<trecho>.mp4   # arquivo tocado em tempo real
Na janela, q ou Esc encerra. --gravar salva o vídeo anotado com a duração da transmissão.
"""
import argparse
import json
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'experiments/homography_improvement'), str(ROOT / 'scripts')]

from demo_ao_vivo import CORES, Cronometro, aquecer_pose, erro, programa  # noqa: E402
from tracking import deduplicate  # noqa: E402

AJUSTE_RECORTES = 150  # recortes de tronco para ajustar as cores dos times (o demo usou ~180)
AJUSTE_A_CADA = 3      # junta recortes de 1 a cada N frames processados, para variar as jogadas
JANELA = 'ao vivo  (q para sair)'
PREPARO = ('carregar detector', 'carregar pose', 'aquecer pose', 'aquecer detector', 'importar times')


class UltimoQuadro:
    """Guarda só o frame mais recente. O leitor sobrescreve; o processamento leva o mais novo, e
    o que foi sobrescrito sem ser levado conta como descartado. A conta sempre fecha:
    lidos = levados + descartados + o que sobrou no lugar."""

    def __init__(self):
        self._cond = threading.Condition()
        self._item, self._fim = None, False
        self.lidos = self.descartados = 0
        self.motivo = None

    def por(self, i, im, chegada):
        with self._cond:
            if self._item is not None:
                self.descartados += 1
            self._item = (i, im, chegada)
            self.lidos += 1
            self._cond.notify()

    def encerrar(self, motivo=None):
        with self._cond:
            self._fim, self.motivo = True, self.motivo or motivo
            self._cond.notify_all()

    def pegar(self, timeout):
        """O frame mais novo; None quando a fonte acabou e não sobrou nada. TimeoutError se a
        fonte ficar `timeout` segundos sem mandar frame (transmissão travada)."""
        with self._cond:
            if not self._cond.wait_for(lambda: self._item is not None or self._fim, timeout):
                raise TimeoutError(f'a fonte ficou {timeout:.0f} s sem mandar frame')
            item, self._item = self._item, None
            return item

    def fotografia(self):
        """(lidos, descartados, sobrou no lugar), lidos juntos: o leitor segue lendo depois do laço."""
        with self._cond:
            return self.lidos, self.descartados, int(self._item is not None)


class Gravador:
    """Grava na cadência da fonte: o frame anotado fica repetido no lugar dos que foram
    descartados, e o vídeo sai com a mesma duração da transmissão. Abre o arquivo com o tamanho
    do primeiro frame (uma transmissão pode informar 0x0 antes de ler) e redimensiona os que
    vierem diferentes: frame de outro tamanho o OpenCV joga fora sem aviso, e o mp4 sai ilegível.
    Se o arquivo não abrir, desliga a gravação e guarda o motivo em `falha`, sem derrubar o ao vivo."""

    def __init__(self, abrir):
        self.abrir, self.escritor, self.tamanho = abrir, None, None
        self.ultimo_i, self.ultimo, self.falha = None, None, None

    def _escrever(self, im):
        if self.escritor is None:
            self.tamanho = (im.shape[1], im.shape[0])
            self.escritor = self.abrir(self.tamanho)
            if not self.escritor.isOpened():
                self.falha = f'o OpenCV não abriu o arquivo de vídeo ({self.tamanho[0]}x{self.tamanho[1]})'
                return
        if (im.shape[1], im.shape[0]) != self.tamanho:
            im = cv2.resize(im, self.tamanho)
        self.escritor.write(im)

    def escrever(self, i, im):
        if self.falha:
            return
        if self.ultimo_i is not None:
            for _ in range(i - self.ultimo_i - 1):
                self._escrever(self.ultimo)
        self._escrever(im)
        self.ultimo_i, self.ultimo = i, im

    def fechar(self):
        if self.escritor is not None and not self.falha:
            self.escritor.release()


def sem_duplicadas(ds, limiar):
    """Adapta o deduplicate da Task 4 (que trabalha com dicionários) às caixas do demo, listas
    [x1, y1, x2, y2, confiança, classe]. Tira caixa quase igual a outra mais confiável; 0 desliga."""
    if not limiar:
        return ds
    itens = [{'bbox': np.array(d[:4], float), 'confidence': d[4], 'origem': k} for k, d in enumerate(ds)]
    ficam = {it['origem'] for it in deduplicate(itens, limiar)}
    return [d for k, d in enumerate(ds) if k in ficam]


def espera(k, fps, inicio, agora):
    """Quanto esperar para o frame k de um arquivo sair na hora em que sairia numa transmissão."""
    return max(0.0, inicio + k / fps - agora)


def interpretar_ytdlp(saida):
    """(é ao vivo, URL da mídia) da saída de `yt-dlp --print is_live --print urls`. É ao vivo:
    True, False ou None quando o site não diz."""
    linhas = [l.strip() for l in saida.splitlines() if l.strip()]
    ao_vivo = next((l == 'True' for l in linhas if l in ('True', 'False')), None)
    return ao_vivo, next((l for l in linhas if l.startswith('http')), None)


def abrir(fonte, formato):
    """(captura do OpenCV, fps, toca no relógio). Transmissão: o yt-dlp resolve o endereço da mídia
    e o OpenCV lê direto. Arquivo, ou vídeo da internet que não está ao vivo: tocado no relógio,
    senão é lido na velocidade do disco e quase tudo vira descarte."""
    if fonte.startswith(('http://', 'https://')):
        r = subprocess.run([programa('yt-dlp') or 'yt-dlp', '-f', formato, '--print', 'is_live', '--print', 'urls',
                            fonte], capture_output=True, text=True, encoding='utf-8', errors='replace')
        ao_vivo, midia = interpretar_ytdlp(r.stdout)
        if r.returncode or not midia:
            erro(f'yt-dlp não resolveu a transmissão (código {r.returncode}).', (r.stderr or r.stdout).strip(),
                 f'Veja os formatos com: yt-dlp -F {fonte}  e escolha outro com --formato.')
        cap, relogio = cv2.VideoCapture(midia, cv2.CAP_FFMPEG), ao_vivo is not True
        print(f'yt-dlp: {"ao vivo" if ao_vivo else "não está ao vivo, tocado no relógio" if ao_vivo is False else "não disse se é ao vivo; tocado no relógio"}')
    else:
        if not Path(fonte).is_file():
            erro(f'não achei o arquivo {fonte}')
        cap, relogio = cv2.VideoCapture(fonte), True
    if not cap.isOpened():
        erro(f'o OpenCV não abriu {fonte}.')
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not 1 <= fps <= 120:
        print(f'AVISO: a fonte informou {fps} fps, que não faz sentido; uso 30. O vídeo gravado pode sair '
              'com duração errada.', file=sys.stderr)
        fps = 30.0
    return cap, fps, relogio


def ler(cap, fps, relogio, ultimo, parar):
    """Leitor em segundo plano: põe cada frame no UltimoQuadro com a hora em que chegou, e diz
    no `motivo` por que parou."""
    inicio = time.perf_counter()
    k, motivo = 0, 'parada pedida'
    try:
        while not parar.is_set():
            ok, im = cap.read()
            if not ok:
                motivo = 'a fonte terminou (fim do arquivo, ou a transmissão caiu ou expirou)'
                break
            if relogio:
                time.sleep(espera(k, fps, inicio, time.perf_counter()))
            ultimo.por(k, im, time.perf_counter())
            k += 1
    except Exception as e:  # sem isto, um erro na leitura só aparece como traceback da thread
        motivo = f'erro na leitura: {type(e).__name__}: {e}'
    finally:
        cap.release()
        ultimo.encerrar(motivo)


def processar(ultimo, analisar, mostrar, gravar, cron, limite_s, timeout):
    """Laço principal. Sempre devolve o que mediu, qualquer que seja a parada: fim da fonte,
    --segundos, q ou X na janela (`mostrar` devolve False), Ctrl+C ou fonte travada."""
    inicio = time.perf_counter()
    r = {'processados': 0, 'pegos': 0, 'atrasos': [], 'parada': None}
    try:
        while True:
            if limite_s is not None and time.perf_counter() - inicio >= limite_s:
                r['parada'] = f'--segundos {limite_s:g}'
                break
            try:
                with cron.parte('esperar frame'):
                    item = ultimo.pegar(timeout)
            except TimeoutError as e:
                r['parada'] = str(e)
                break
            if item is None:
                r['parada'] = ultimo.motivo or 'a fonte terminou'
                break
            r['pegos'] += 1
            i, im, chegada = item
            anotado = analisar(i, im)
            with cron.parte('mostrar'):
                seguir = mostrar(anotado)
            r['atrasos'].append(time.perf_counter() - chegada)
            r['processados'] += 1
            with cron.parte('gravar vídeo'):
                gravar(i, anotado)
            if not seguir:
                r['parada'] = 'pedido na janela'
                break
    except KeyboardInterrupt:
        r['parada'] = 'Ctrl+C'
    r['duracao_s'] = time.perf_counter() - inicio
    r['lidos'], r['descartados'], r['sobrou'] = ultimo.fotografia()
    return r


def resumo(r, fps_fonte, esperando):
    """Números do relatório. `capacidade_fps` desconta a espera por frame novo: é quanto o PC
    aguentaria com uma fonte mais rápida; `fps_na_tela` é o que de fato apareceu."""
    a = r['atrasos']
    d = r['duracao_s']
    trabalho = d - esperando
    return {'parada': r['parada'], 'processados': r['processados'], 'lidos': r['lidos'],
            'descartados': r['descartados'], 'sem_processar_no_fim': r['lidos'] - r['processados'] - r['descartados'],
            'duracao_s': d, 'fps_fonte': fps_fonte,
            'fps_na_tela': r['processados'] / d if d else 0.0,
            'capacidade_fps': r['processados'] / trabalho if trabalho > 0 else 0.0,
            'fps_lidos': r['lidos'] / d if d else 0.0,
            'atraso_mediana_s': float(np.median(a)) if a else None,
            'atraso_p90_s': float(np.percentile(a, 90)) if a else None}


class Analisador:
    """Detecta, tira duplicadas, estima a pose, recorta o tronco, classifica o time e desenha."""

    def __init__(self, args, cron):
        import torch
        torch.set_num_threads(args.threads)
        from src.detectors.players.rfdetr_detector import RFDETRDetector
        from src.pose.pose_estimator import PoseEstimator
        from devices import torch_device
        import weights
        self.args, self.cron = args, cron
        with cron.parte('carregar detector'):
            self.detector = RFDETRDetector(weights_path=str(weights.detector_path()), confidence=args.confianca,
                                           optimize_inference=args.otimizar, resolution=args.resolucao)
        nomes = self.detector.class_names
        pares = nomes.items() if isinstance(nomes, dict) else enumerate(nomes)
        self.ids = {int(k) for k, v in pares if str(v).lower() == 'player'}
        with cron.parte('carregar pose'):
            self.pose = PoseEstimator(weights_path=str(weights.pose_path()), image_size=256,
                                      keypoint_conf_threshold=.4, device=torch_device('pose'))
        if self.pose.device != 'cpu':
            print('aquecendo a pose para lotes de 1 a 16 jogadores...', flush=True)
            with cron.parte('aquecer pose'):
                aquecer_pose(self.pose)
        with cron.parte('aquecer detector'):  # o 1º frame compila: melhor antes da transmissão
            self.detector.detect(np.zeros((720, 1280, 3), np.uint8))
        # Importar o classificador de times puxa src/teams, que compila numba: 9,5 s no Mac. Feito
        # na hora de ajustar as cores, congelava a tela no meio da transmissão.
        with cron.parte('importar times'):
            from src.teams.team_classifier_color import TeamClassifierColor
            from team_model import torso_crop
        self.TeamClassifierColor, self.torso_crop = TeamClassifierColor, torso_crop
        self.clf, self.recortes, self.n = None, [], 0
        self.medidor = {'t': time.perf_counter(), 'n': 0, 'fps': 0.0}

    def _ajustar(self):
        clf = self.TeamClassifierColor(n_groups=self.args.grupos, torso_band=(0., 1.))
        with self.cron.parte('ajustar times'):
            try:
                clf.fit(self.recortes)
            except Exception as e:
                print(f'ajuste de time falhou ({e}); tento de novo com mais recortes', file=sys.stderr)
                self.recortes = self.recortes[len(self.recortes) // 2:]
                return
        self.clf = clf
        print(f'times ajustados em {len(self.recortes)} recortes', flush=True)

    def __call__(self, i, im):
        c = self.cron
        with c.parte('detector'):
            ds = [d for d in self.detector.detect(im) if int(d[5]) in self.ids]
        with c.parte('tirar duplicadas'):
            ds = sem_duplicadas(ds, self.args.duplicadas)
        crops, origens, caixas, indices = [], [], [], []
        for j, d in enumerate(ds):
            x1, y1, x2, y2 = d[:4]
            w, h = x2 - x1, y2 - y1
            a, b = max(0, int(x1 - w * .12)), max(0, int(y1 - h * .08))
            cc, e = min(im.shape[1], int(x2 + w * .12)), min(im.shape[0], int(y2 + h * .08))
            if cc > a and e > b:
                crops.append(im[b:e, a:cc]); origens.append((a, b)); caixas.append(np.array(d[:4])); indices.append(j)
        ps = [None] * len(ds)
        with c.parte('pose'):
            for idx, p in zip(indices, self.pose.estimate_on_crops(crops, origens, caixas)):
                ps[idx] = p
        with c.parte('tronco'):
            troncos = [self.torso_crop(im, d, p) for d, p in zip(ds, ps)]
        self.n += 1
        if self.clf is None and self.n % AJUSTE_A_CADA == 0:
            self.recortes += [t for d, t in zip(ds, troncos) if d[4] >= .6 and t.size and t.any()]
            if len(self.recortes) >= AJUSTE_RECORTES:
                self._ajustar()
        with c.parte('classificar times'):
            grupos = [-1] * len(ds)
            validos = [k for k, t in enumerate(troncos) if t.size]
            if self.clf is not None and validos:
                times, _ = self.clf.predict_with_confidence([troncos[k] for k in validos])
                for k, g in zip(validos, times):
                    grupos[k] = int(g)
        with c.parte('desenhar'):
            for d, g in zip(ds, grupos):
                x1, y1, x2, y2 = (int(round(v)) for v in d[:4])
                cor = CORES.get(g, CORES[-1])
                cv2.rectangle(im, (x1, y1), (x2, y2), cor, 2)
                cv2.putText(im, f'g{g}', (x1, y1 - 4), 0, .5, cor, 2)
            m = self.medidor
            m['n'] += 1
            agora = time.perf_counter()
            if agora - m['t'] >= 1:
                m['fps'], m['n'], m['t'] = m['n'] / (agora - m['t']), 0, agora
            texto = f"{m['fps']:.1f} fps  {len(ds)} pessoas" + ('' if self.clf else '  (ajustando times)')
            cv2.putText(im, texto, (12, 28), 0, .8, (0, 0, 0), 4)
            cv2.putText(im, texto, (12, 28), 0, .8, (255, 255, 255), 2)
        return im


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('fonte', help='URL da transmissão ou arquivo de vídeo (tocado em tempo real)')
    p.add_argument('--segundos', type=float, default=None, help='para depois de N s; sem isso, até acabar ou q')
    p.add_argument('--sem-janela', action='store_true', help='não abre janela (só mede e grava)')
    p.add_argument('--gravar', default=None, metavar='MP4', help='grava o vídeo anotado neste arquivo')
    p.add_argument('--saida', default='outputs/aovivo/ao_vivo', help='pasta do tempos.json')
    p.add_argument('--resolucao', type=int, default=576, metavar='PX', help='lado do detector, múltiplo de 32')
    p.add_argument('--duplicadas', type=float, default=.6, metavar='IOU',
                   help='tira caixa com sobreposição acima disto com outra mais confiável; 0 desliga')
    p.add_argument('--grupos', type=int, default=3, help='grupos de cor: 2 times + arbitragem')
    p.add_argument('--confianca', type=float, default=.2)
    p.add_argument('--threads', type=int, default=2)
    p.add_argument('--otimizar', action='store_true')
    p.add_argument('--formato', default='bestvideo[height<=720]')
    p.add_argument('--timeout', type=float, default=15, help='encerra se a fonte ficar N s sem frame')
    a = p.parse_args()
    if a.resolucao % 32:
        p.error(f'--resolucao {a.resolucao} não é múltiplo de 32 (o RF-DETR Medium recusa)')
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(errors='replace')

    cron = Cronometro()
    analisar = Analisador(a, cron)  # carrega e aquece tudo antes de abrir a transmissão
    cap, fps, relogio = abrir(a.fonte, a.formato)
    largura, altura = int(cap.get(3)), int(cap.get(4))
    print(f'fonte: {"tocada no relógio" if relogio else "transmissão ao vivo"}, {fps:.0f} fps, '
          f'{largura}x{altura} (informado)', flush=True)

    gravador = None
    if a.gravar:
        Path(a.gravar).parent.mkdir(parents=True, exist_ok=True)
        gravador = Gravador(lambda tamanho: cv2.VideoWriter(a.gravar, cv2.VideoWriter_fourcc(*'mp4v'), fps, tamanho))

    def mostrar(im):
        if a.sem_janela:
            return True
        cv2.imshow(JANELA, im)
        tecla = cv2.waitKey(1) & 0xFF
        # fechar pelo X também encerra: sem isto o imshow recria a janela
        return tecla not in (ord('q'), 27) and cv2.getWindowProperty(JANELA, cv2.WND_PROP_VISIBLE) >= 1

    ultimo, parar = UltimoQuadro(), threading.Event()
    leitor = threading.Thread(target=ler, args=(cap, fps, relogio, ultimo, parar), daemon=True)
    leitor.start()
    try:
        r = processar(ultimo, analisar, mostrar, (gravador.escrever if gravador else (lambda i, im: None)),
                      cron, a.segundos, a.timeout)
    finally:
        parar.set()
        leitor.join(timeout=2)
        if gravador:
            gravador.fechar()
        if not a.sem_janela:
            cv2.destroyAllWindows()

    s = resumo(r, fps, cron.t.get('esperar frame', 0.0))
    print(f'\nAO VIVO: parou por: {s["parada"]}')
    print(f'  {s["processados"]} frames na tela em {s["duracao_s"]:.1f} s = {s["fps_na_tela"]:.1f} fps '
          f'(fonte a {fps:.0f} fps; o leitor recebeu {s["fps_lidos"]:.1f} fps)')
    print(f'  capacidade do PC, sem contar a espera por frame novo: {s["capacidade_fps"]:.1f} fps')
    print(f'  lidos {s["lidos"]} = na tela {s["processados"]} + descartados {s["descartados"]} '
          f'+ sem processar no fim {s["sem_processar_no_fim"]}')
    if s['atraso_mediana_s'] is None:
        print('  atraso: sem dados (nenhum frame chegou à tela)')
    else:
        print(f'  atraso da chegada à tela: mediana {s["atraso_mediana_s"]:.3f} s, p90 {s["atraso_p90_s"]:.3f} s '
              '(sem o atraso da própria transmissão)')
    if leitor.is_alive():
        print('  AVISO: a leitura ficou presa e a captura não foi liberada (comum com transmissão travada)')
    if gravador and gravador.falha:
        print(f'  AVISO: vídeo não gravado: {gravador.falha}')
    n = max(s['processados'], 1)
    no_laco = sum(v for k, v in cron.t.items() if k not in PREPARO)
    print(f'\nPREPARO (uma vez, antes de abrir a fonte)')
    for nome in PREPARO:
        if nome in cron.t:
            print(f'  {nome:<20} {cron.t[nome]:8.2f} s')
    print(f'LAÇO  ({s["duracao_s"]:.1f} s, dos quais {s["duracao_s"] - no_laco:.1f} s fora das fases)  '
          'segundos no total, por frame na tela')
    for nome, v in cron.t.items():
        if nome not in PREPARO:
            print(f'  {nome:<20} {v:8.2f} s  {v / n:.4f}')
    saida = Path(a.saida)
    saida.mkdir(parents=True, exist_ok=True)
    (saida / 'tempos.json').write_text(json.dumps({'resumo': s, 'fases_s': cron.t, 'resolucao': a.resolucao,
                                                   'duplicadas': a.duplicadas, 'janela': not a.sem_janela,
                                                   'fonte': a.fonte if not a.fonte.startswith('http') else 'url'},
                                                  indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'tempos: {saida / "tempos.json"}' + (f'\nvídeo: {a.gravar}' if a.gravar and not gravador.falha else ''))


if __name__ == '__main__':
    main()
