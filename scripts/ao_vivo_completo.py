"""Ao vivo com o pipeline completo da Task 4: identidade, time, Re-ID e posição na quadra.

O scripts/ao_vivo.py mostra só caixa e cor de time. Este roda, a cada frame que chega, as mesmas
etapas do run_game.py (detect, pose, registro da câmera, teams, features, reid, track, render),
com a receita congelada da Task 4 (task4/r2_params/frozen.json):

  detector -> pose -> registro da câmera (CameraGuard) -> projeção em metros -> time pela pose
  -> Re-ID (OSNet) -> RecoveryTracker -> câmera anotada com o ID + minimapa da quadra.

O leitor, a janela, a gravação e o relatório são os do ao_vivo.py: processa sempre o frame mais
recente e descarta os que chegaram enquanto trabalhava.

O que muda em relação ao pipeline em arquivo, porque ao vivo não existe "o trecho inteiro":
  - referência da câmera: mediana dos primeiros ~10 s (em arquivo, dos primeiros 150 frames).
    A câmera precisa estar na posição da calibração nesse começo;
  - cores dos times: ajustadas nos primeiros recortes de dentro da quadra (em arquivo, em
    recortes do trecho todo). Até ajustar, as pessoas aparecem sem ID;
  - frames descartados: o rastreador conta o tempo em frames de 15 fps; os descartados entram
    como frames sem observação, para as janelas de distância e velocidade continuarem certas;
  - emendas do vídeo limpo (splice_cut): não existem ao vivo.

Precisa da config do jogo com a calibração da câmera (configs/*.json). Sem calibração não há
posição na quadra, e sem ela o rastreador da Task 4 não roda.

Uso, na raiz do repositório (Windows):
    .venv\\Scripts\\python scripts\\ao_vivo_completo.py <url ou arquivo> ^
        --config experiments\\homography_improvement\\configs\\paulista_e2.json --segundos 120
Na janela, q ou Esc encerra.
"""
import argparse
import json
import queue
import sys
import threading
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / 'experiments/homography_improvement'
sys.path[:0] = [str(ROOT), str(EXP), str(EXP / 'task4'), str(ROOT / 'scripts')]

from ao_vivo import Gravador, UltimoQuadro, abrir, ler  # noqa: E402
from demo_ao_vivo import Cronometro, aquecer_pose, erro  # noqa: E402

JANELA = 'ao vivo completo  (q para sair)'
FPS_RASTREADOR = 15       # o RecoveryTracker e os parâmetros congelados contam o tempo em frames de 15 fps
REFERENCIA_AMOSTRAS = 30  # como o prepare do pipeline: 30 frames espalhados em ~10 s
AJUSTE_INICIAL = 60       # recortes de tronco do primeiro ajuste das cores dos times (~3 s de jogo)
AJUSTE_RECORTES = 150     # recortes do ajuste definitivo, juntados a cada meio segundo
LOTE_REID = 12            # lote fixo do Re-ID: na GPU AMD cada tamanho novo de lote custa ~0,5 s
TELA = ('fechar lacunas', 'desenhar', 'mostrar', 'gravar vídeo')  # rodam na thread da tela
PREPARO = ('carregar detector', 'carregar pose', 'carregar reid', 'importar times', 'aquecer pose',
           'aquecer detector', 'aquecer reid')


class Completo:
    """Um frame por chamada: devolve a imagem anotada (câmera + minimapa da quadra)."""

    def __init__(self, args, cron, fps_fonte=None):
        import torch
        torch.set_num_threads(args.threads)
        import game_config
        cfg = game_config.load(args.config)
        if 'team_light_dark' not in cfg:
            erro('a config do jogo precisa de "team_light_dark" (time claro e time escuro)')
        cfg['team_model'] = {**cfg['team_light_dark'], 'mask': 'pose', 'min_confidence': args.confianca_time}
        margem = getattr(args, 'margem_quadra', None)
        if margem is not None:  # só no ao vivo: a config do jogo (e o pipeline em arquivo) fica como está
            cfg['court'] = {**cfg['court'], 'margin': margem}
        game_config.activate(cfg)
        calibracao = args.calibracao or cfg.get('calibration')
        if not calibracao:
            erro('informe --calibracao ou "calibration" na config do jogo')
        calibracao = Path(calibracao) if Path(calibracao).is_absolute() else ROOT / calibracao
        if not calibracao.is_file():
            erro(f'não achei a calibração {calibracao}')
        from calibration_compare import carlos_camera_to_world
        self.G = carlos_camera_to_world(json.loads(calibracao.read_text(encoding='utf-8')))
        self.params = dict(json.loads(Path(args.params).read_text(encoding='utf-8'))['parameters'])
        self.cfg, self.gc, self.args, self.cron, self.torch = cfg, game_config, args, cron, torch
        self.nomes = {0: cfg['team_model']['light'], 1: cfg['team_model']['dark']}

        from src.detectors.players.rfdetr_detector import RFDETRDetector
        from src.pose.pose_estimator import PoseEstimator
        from devices import torch_device
        import weights
        # Meia precisão (float16) no detector: no PC (RX 9070 XT) cai de 0,068 para 0,021 s/frame e
        # acha as mesmas caixas (100% das de confiança >= 0,25, IoU mediano 0,994, em 150 frames).
        # Só existe em GPU; em CPU (o Mac) fica a precisão cheia.
        meia = torch.cuda.is_available() if args.meia_precisao == 'auto' else args.meia_precisao == 'sim'
        with cron.parte('carregar detector'):
            self.detector = RFDETRDetector(weights_path=str(weights.detector_path()), confidence=.2,
                                           optimize_inference=False, resolution=args.resolucao)
            if meia:
                self.detector.model.optimize_for_inference(dtype=torch.float16)
            elif args.otimizar:
                self.detector.model.optimize_for_inference()
        self.meia_precisao = meia
        nomes = self.detector.class_names
        pares = nomes.items() if isinstance(nomes, dict) else enumerate(nomes)
        self.ids = {int(k) for k, v in pares if str(v).lower() == 'player'}
        with cron.parte('carregar pose'):
            self.pose = PoseEstimator(weights_path=str(weights.pose_path()), image_size=256,
                                      keypoint_conf_threshold=.4, device=torch_device('pose'),
                                      half=args.pose_meia and meia)
        if args.reid == 'nenhum':
            self.params['neural'] = False
        elif args.reid != 'receita':
            self.params.update(neural=True, reid_size=args.reid)
        self.neural = bool(self.params.get('neural'))
        if self.neural:
            with cron.parte('carregar reid'):
                import cache_reid
                self.crop_tensor = cache_reid.crop_tensor
                self.reid_device = torch_device('reid')
                self.reid = cache_reid.load_model(self.params.get('reid_size', 'x0_25')).to(self.reid_device)
        with cron.parte('importar times'):
            from src.teams.team_classifier_color import TeamClassifierColor
            from team_model import torso_crop
            from broadcast_replay import item, render_row, serial
            from camera_guard import CameraGuard
            from recovery_tracking import RecoveryTracker
            from tracking import deduplicate
            from tracking_v2 import box_iou, descriptor, optical_boxes
        self.TeamClassifierColor, self.torso_crop, self.CameraGuard = TeamClassifierColor, torso_crop, CameraGuard
        self.item, self.render_row, self.serial, self.deduplicate = item, render_row, serial, deduplicate
        self.box_iou, self.descriptor, self.optical_boxes = box_iou, descriptor, optical_boxes
        p = self.params
        # Em arquivo a quota (3 por time) vale para o trecho inteiro. Num jogo longo isso impediria
        # o substituto de ganhar ID; aqui só contam os atletas vistos na janela recente.
        if getattr(args, 'flow_weight', None) is not None:
            p['flow_weight'] = args.flow_weight  # reid_auto E31: 0,5 melhorou a identidade (offline 111/99)
        if args.quota_janela_s > 0:
            p['active_quota_frames'] = round(args.quota_janela_s * FPS_RASTREADOR)
        self.tracker = RecoveryTracker(
            smooth=True, max_per_team=cfg['quota'], descriptor_weight=p.get('appearance_weight', 1.),
            flow_weight=p.get('flow_weight', 0.), cascade=p.get('cascade', False),
            descriptor_gate=p.get('descriptor_gate'), long_gap_motion_weight=p.get('long_gap_motion_weight', 1.),
            active_quota_frames=p.get('active_quota_frames'), team_mismatch_cost=p.get('team_mismatch_cost'),
            team_vote_decay=p.get('team_vote_decay'), swap_check=p.get('swap_check'),
            # reencontro exigente (reid_auto TRK3): mesmo limite de tempo do laboratório (5 frames a 30 fps)
            lost_descriptor_gate=args.gate_reencontro or None, lost_after=max(1, round(5 * FPS_RASTREADOR / 30)))

        # O paulista_pipeline limita o OpenCV a 2 threads (pensado para o Mac); o registro da câmera
        # (ORB + casamento) é a segunda fase mais cara do laço e aproveita mais núcleos.
        cv2.setNumThreads(args.threads_cv)
        from concurrent.futures import ThreadPoolExecutor
        self.pool, self.registro, self.n_analise, self.n_fluxo = ThreadPoolExecutor(1), None, 0, 0
        self.pool_reid = ThreadPoolExecutor(1) if self.neural and getattr(args, 'reid_paralelo', False) else None
        self.fps_fonte = fps_fonte or FPS_RASTREADOR
        # Referência da câmera: começa no primeiro frame, para a projeção aparecer na hora, e é
        # trocada pela mediana de ~10 s (sem jogadoras) assim que houver amostras.
        self.guard, self.amostras, self.proxima_amostra = None, [], 0
        self.referencia_final = False
        if args.referencia:
            ref = cv2.imread(args.referencia)
            if ref is None:
                erro(f'não abri a imagem de referência {args.referencia}')
            self.guard, self.referencia_final = CameraGuard(ref), True
        # Cores dos times: um primeiro ajuste rápido e outro com mais recortes, mais espalhados.
        self.clf, self.recortes, self.ultimo_ajuste = None, [], None
        self.ajustes = [AJUSTE_INICIAL, AJUSTE_RECORTES]
        self.anterior = None  # (i, imagem em cinza, registro válido) do último frame analisado
        self.passo_ant = 0     # passo do rastreador (relógio de 15 fps) do último frame analisado
        self.h_ant, self.entrada = None, None  # última homografia válida; frames guardados pelo leitor
        self.n_intermediarios = self.n_propagadas = 0
        from geometry import project
        self.project = project
        self.linhas = []
        self.medidor = {'t': time.perf_counter(), 'n': 0, 'fps': 0.0}

        # Visual de transmissão da Task 4 (task4/render_broadcast.py).
        import render_broadcast as rb
        from geometry import court_curves
        self.rb, self.curvas, self.minimapa = rb, court_curves(11), rb.Minimap()
        chave = next((k for k in rb.TITLES if k.lower() == str(cfg['name']).lower()), None)
        self.titulo = rb.TITLES[chave] if chave else (str(cfg['name']).upper(), 'AO VIVO')
        self.titulo = (self.titulo[0] + ' · AO VIVO', self.titulo[1])
        rotulos = rb.TEAM_LABEL.get(chave, {t: t.upper() for t in game_config.team_names()})
        self.rotulos = {t: n for t, n in rotulos.items() if t in rb.STYLE}
        self.fontes = {'tag': rb.font(17, True), 'dot': rb.font(12, True), 'title': rb.font(22, True),
                       'small': rb.font(14), 'small_bold': rb.font(13, True)}

    def aquecer(self):
        """Primeira passada de cada modelo, para não travar no começo da transmissão. Tem de rodar
        na thread que vai analisar: na GPU AMD (ROCm) o primeiro lote de cada tamanho custa ~1 s
        de novo em cada thread (medido: pose a 0,026 s/frame aquecida na mesma thread, 0,05 a 0,07
        aquecida em outra)."""
        torch = self.torch
        torch.set_num_threads(self.args.threads)  # o limite de threads também vale por thread
        if self.pose.device != 'cpu':
            print('aquecendo a pose para lotes de 1 a 16 jogadores...', flush=True)
            with self.cron.parte('aquecer pose'):
                aquecer_pose(self.pose)
        with self.cron.parte('aquecer detector'):
            self.detector.detect(np.zeros((720, 1280, 3), np.uint8))
        if self.neural:
            def aquecer_reid():
                torch.set_num_threads(self.args.threads)
                with torch.inference_mode():
                    self.reid(torch.zeros((LOTE_REID, 3, 256, 128), device=self.reid_device))
            with self.cron.parte('aquecer reid'):
                aquecer_reid()
                if self.pool_reid is not None:  # o custo de primeira vez é por thread
                    self.pool_reid.submit(aquecer_reid).result()

    # --- preparo que em arquivo é feito no trecho inteiro ---

    def _referencia(self, i, im, ds):
        """Primeiro frame: referência provisória (jogadoras mascaradas). Depois junta amostras e,
        com todas, troca pela mediana, que é a referência do pipeline em arquivo."""
        if self.guard is None:
            self.guard = self.CameraGuard(im)
            self.guard.kp, self.guard.desc = self.guard.orb.detectAndCompute(im, self.guard.mask(im, ds))
        if self.referencia_final:
            return
        if i >= self.proxima_amostra:
            self.amostras.append(im.copy())
            self.proxima_amostra = i + max(1, round(self.fps_fonte / 3))
        if len(self.amostras) >= REFERENCIA_AMOSTRAS:
            with self.cron.parte('referência da câmera'):
                mediana = np.median(self.amostras, axis=0).astype(np.uint8)
                novo = self.CameraGuard(mediana)
                novo.good_streak = self.guard.good_streak  # a troca não suspende a projeção
                self.guard, self.referencia_final, self.amostras = novo, True, []
            saida = Path(self.args.saida)
            saida.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(saida / 'referencia.jpg'), mediana)
            print(f'referência da câmera (mediana) montada no frame {i}', flush=True)

    def _ajustar_times(self):
        clf = self.TeamClassifierColor(n_groups=2, torso_band=(0., 1.))
        with self.cron.parte('ajustar times'):
            try:
                clf.fit(self.recortes)
            except Exception as e:
                print(f'ajuste de time falhou ({e}); tento de novo com mais recortes', file=sys.stderr)
                return
        self.clf = clf
        self.ajustes.pop(0)
        print(f'times ajustados em {len(self.recortes)} recortes', flush=True)

    # --- um frame ---

    def _poses(self, im, ds):
        crops, origens, caixas, indices = [], [], [], []
        for j, d in enumerate(ds):
            x1, y1, x2, y2 = d[:4]
            w, h = x2 - x1, y2 - y1
            a, b = max(0, int(x1 - w * .12)), max(0, int(y1 - h * .08))
            c, e = min(im.shape[1], int(x2 + w * .12)), min(im.shape[0], int(y2 + h * .08))
            if c > a and e > b:
                crops.append(im[b:e, a:c]); origens.append((a, b)); caixas.append(np.array(d[:4])); indices.append(j)
        ps = [None] * len(ds)
        for j, p in zip(indices, self.pose.estimate_on_crops(crops, origens, caixas)):
            if p is not None:
                ps[j] = [[float(v) if np.isfinite(v) else None for v in k] for k in p]
        return ps

    def _times(self, i, im, ds, ps, itens, h):
        """Time de cada item como o team_model.run: arbitragem pela regra de cor, os dois times
        pelo agrupamento de cor do tronco; abaixo da confiança mínima vira unknown."""
        troncos = {p['index']: self.torso_crop(im, ds[p['index']], ps[p['index']]) for p in itens}
        if self.ajustes:
            # até o primeiro ajuste, todo frame; depois, um a cada meio segundo, para variar as jogadas
            passo = 1 if self.clf is None else max(1, round(self.fps_fonte / 2))
            if self.ultimo_ajuste is None or i - self.ultimo_ajuste >= passo:
                self.ultimo_ajuste = i
                self.recortes += [troncos[p['index']] for p in itens
                                  if p['confidence'] >= .6 and p['team'] != 'official' and troncos[p['index']].size]
                if len(self.recortes) >= self.ajustes[0]:
                    self._ajustar_times()
        validos = [p for p in itens if p['team'] != 'official' and troncos[p['index']].size]
        for p in itens:
            if p['team'] != 'official':
                p['team'] = 'unknown'
        if self.clf is not None and validos:
            times, conf = self.clf.predict_with_confidence([troncos[p['index']] for p in validos])
            minimo = self.cfg['team_model']['min_confidence']
            for p, t, k in zip(validos, times, conf):
                p['team'] = self.nomes[int(t)] if float(k) >= minimo else 'unknown'

    def _reid_caixas(self, im, caixas):
        """Vetor de Re-ID de cada caixa, em lote fixo de LOTE_REID (o vetor de um recorte não
        depende de quem mais está no lote)."""
        torch = self.torch
        tensores = []
        for caixa in caixas:
            try:
                tensores.append(self.crop_tensor(im, caixa))
            except ValueError:
                tensores.append(torch.zeros((3, 256, 128)))
        # Sempre lotes de LOTE_REID, também com mais caixas que isso: no ROCm um tamanho de lote
        # novo custa ~1 s na primeira vez.
        n = len(tensores)
        tensores += [torch.zeros((3, 256, 128))] * (-n % LOTE_REID)
        partes = []
        with torch.inference_mode():
            for k in range(0, len(tensores), LOTE_REID):
                lote = torch.stack(tensores[k:k + LOTE_REID]).to(self.reid_device)
                partes.append(torch.nn.functional.normalize(self.reid(lote), dim=1).cpu().numpy())
        return np.concatenate(partes)[:n] if partes else np.zeros((0, 0), np.float32)

    def _reid(self, im, itens):
        for p, v in zip(itens, self._reid_caixas(im, [p['bbox'] for p in itens])):
            p['descriptor'] = v

    def _reid_adiantado(self, im, caixas):
        t = time.perf_counter()
        vetores = self._reid_caixas(im, caixas)
        self.cron.t['reid'] = self.cron.t.get('reid', 0.) + time.perf_counter() - t
        return vetores

    def _registrar(self, im, ds):
        t = time.perf_counter()
        resultado = self.guard.estimate(im, ds)
        self.cron.t['registro da câmera'] = self.cron.t.get('registro da câmera', 0.) + time.perf_counter() - t
        return resultado

    def _passo(self, i):
        """Passo do rastreador (relógio de 15 fps) do frame i da fonte, contado desde o começo:
        somar diferenças arredondadas acumularia erro em fontes de 20, 25 ou 60 fps."""
        return int(i * FPS_RASTREADOR / self.fps_fonte + .5)

    def _propagar(self, i, passos, base):
        """Leva pelo fluxo óptico, frame a frame entre o último analisado e i, as atletas que
        estavam vistas (ideia do StableTrack: rastreio visual barato entre duas detecções). Só
        os frames que caem num passo novo do rastreador entram, para o tempo ficar certo.

        Nunca propaga quem está encostado em outra atleta vista há pouco, mesmo coberta, nem
        aceita uma caixa levada para cima de outra: num cruzamento o fluxo segue quem está na
        frente e levaria o número da coberta junto (reproduzido em cena sintética; ver testes).
        Essas esperam a próxima detecção, com a predição do rastreador.
        Devolve quantos passos foram cobertos e o último quadro usado."""
        i_ant = self.anterior[0]
        quadros = self.entrada.entre(i_ant, i) if self.entrada is not None else {}
        estados, feitos = self.tracker.states, 0
        for k in sorted(quadros):
            delta = self._passo(k) - (self.passo_ant + feitos)
            if delta <= 0:
                continue
            if feitos + delta >= passos:
                break
            quadro = cv2.cvtColor(quadros[k], cv2.COLOR_BGR2GRAY)
            self.tracker.skip(delta)
            feitos += delta
            vistos = [s for s in estados if s.missed == delta]
            recentes = [s for s in estados if s.missed <= 5 + delta]
            livres = [s for s in vistos
                      if not any(q is not s and self.box_iou(s.bbox, q.bbox) > 0 for q in recentes)]
            movidos = []
            for s, f in zip(livres, self.optical_boxes(base, quadro, [s.bbox for s in livres])):
                if f is not None:
                    movidos.append((s, np.array(f['bbox'], np.float32)))
            for s, caixa in movidos:
                if not any(q is not s and self.box_iou(caixa, q.bbox) > 0 for q in recentes):
                    self._observar_fluxo(s, caixa)
            base = quadro
            self.n_intermediarios += 1
        return feitos, base

    def _observar_fluxo(self, s, caixa):
        """Leva a atleta para onde o fluxo óptico pôs a caixa. A posição em metros sai da base da
        caixa pela última homografia válida; a do pé, do último pé medido mais o mesmo
        deslocamento. A conta de movimento e exibição é a do RecoveryTracker (observe_flow)."""
        ponto = self.project([[(caixa[0] + caixa[2]) / 2, caixa[3]]], self.h_ant)[0].astype(np.float32)
        if not self.gc.in_court(ponto):
            return
        base = s.raw_world if s.raw_world is not None else s.display
        self.tracker.observe_flow(s, ponto, (base + (ponto - s.position)).astype(np.float32), caixa)
        self.n_propagadas += 1

    def analisar(self, i, im):
        """Um frame pelo pipeline; devolve a linha do rastreamento (o desenho é à parte)."""
        c = self.cron
        with c.parte('detector'):
            ds = [d for d in self.detector.detect(im) if int(d[5]) in self.ids]
        self._referencia(i, im, ds)
        # O registro da câmera (CPU) roda junto com a pose (GPU). Com --registro-a-cada N, só 1 de
        # cada N frames analisados é registrado; os outros reaproveitam a última homografia.
        self.n_analise += 1
        registrar = self.registro is None or (self.n_analise - 1) % self.args.registro_a_cada == 0
        futuro = None
        if registrar and self.args.registro_paralelo:
            futuro = self.pool.submit(self._registrar, im, ds)
        elif registrar:
            self.registro = self._registrar(im, ds)
        # O Re-ID só precisa das caixas, então sai junto com a pose e o registro, numa terceira
        # thread, em vez de esperar o filtro de quadra: no PC a GPU sobrepõe as duas redes e o
        # tempo dele some dentro do tempo do registro. Entram as detecções que podem chegar ao
        # rastreador (confiança >= 0,3); as que o filtro tirar depois só ocupam vaga do lote fixo.
        reid_adiantado, reid_indices = None, []
        pool_reid = getattr(self, 'pool_reid', None)
        if pool_reid is not None and self.guard is not None:
            reid_indices = [j for j, d in enumerate(ds) if d[4] >= .3]
            if reid_indices:
                reid_adiantado = pool_reid.submit(self._reid_adiantado, im, [ds[j][:4] for j in reid_indices])
        with c.parte('pose'):
            # --pose-a-cada N: nos outros frames, sem pose (pé pela base da caixa, tronco pelo retângulo padrão)
            if (self.n_analise - 1) % self.args.pose_a_cada == 0:
                ps = self._poses(im, ds)
            else:
                ps = [None] * len(ds)
        if futuro is not None:
            with c.parte('esperar registro'):
                self.registro = futuro.result()
        h_reg, info = self.registro
        valido = bool(info['valid']) and h_reg is not None
        atual = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)

        # Tempo do rastreador em frames de 15 fps. Entre o último frame analisado e este houve
        # `passos - 1` frames sem análise: com --fluxo-intermediario, cada atleta que estava vista
        # é levada por eles pelo fluxo óptico; os que sobrarem contam como frames sem observação.
        passos, feitos, base, valido_ant = 1, 0, None, False
        if self.anterior is not None:
            _, base, valido_ant = self.anterior
            # análise acima de 15 fps: o update anda 1 passo mesmo assim (o rastreador não tem meio passo)
            passos = max(1, self._passo(i) - self.passo_ant)
            if self.args.fluxo_intermediario and passos > 1 and valido_ant and self.h_ant is not None:
                with c.parte('fluxo intermediário'):
                    feitos, base = self._propagar(i, passos, base)
        self.tracker.skip(max(0, passos - 1 - feitos))
        self.passo_ant = self.passo_ant + passos if self.anterior is not None else self._passo(i)

        # Termo de fluxo do rastreador: a caixa de cada atleta vista no frame anterior (analisado
        # ou propagado), levada até este. Só vale de um frame para o seguinte.
        fluxo = []
        if (base is not None and valido and valido_ant and self.params.get('flow_weight')
                and passos - feitos == 1):
            with c.parte('fluxo óptico'):
                vistos = [s for s in self.tracker.states if s.missed == 0]
                fluxo = self.optical_boxes(base, atual, [s.bbox for s in vistos])
                for s in self.tracker.states:
                    s.detection_index = -1
                for k, s in enumerate(vistos):
                    s.detection_index = k
            self.n_fluxo += 1
        self.anterior = (i, atual, valido)

        jogadores, h, detectadas = [], None, []
        if valido:
            h = self.G @ np.asarray(h_reg)
            with c.parte('projetar e filtrar'):
                itens = []
                for j, d in enumerate(ds):
                    if d[4] < .25:
                        continue
                    p = self.item(im, d, ps[j], h, j, 'pose')
                    if p['team'] == 'official' or not self.gc.in_court(p['association_world']):
                        continue
                    itens.append(p)
            with c.parte('times'):
                self._times(i, im, ds, ps, itens, h)
            with c.parte('projetar e filtrar'):
                itens = self.deduplicate(itens, .6)
                for p in itens:
                    p['overlap'] = any(q is not p and self.box_iou(p['bbox'], q['bbox']) > .12 for q in itens)
                # As detecções do frame no formato do features.jsonl, para a segunda passada: o mesmo
                # conjunto que a receita grava (confiança >= 0,25, antes do corte de 0,3 do rastreador).
                if getattr(self.args, 'preencher', 0) > 0:
                    detectadas = [{'index': int(p['index']), 'bbox': np.asarray(p['bbox'], float).tolist(),
                                   'foot': np.asarray(p['foot'], float).tolist(),
                                   'world': np.asarray(p['world'], float).tolist(), 'team': p['team'],
                                   'source': p['source'], 'projectable': bool(p['projectable']),
                                   'confidence': float(p['confidence'])} for p in itens]
                itens = [p for p in itens if p['confidence'] >= .3]
            if itens:
                if reid_adiantado is not None:
                    with c.parte('esperar reid'):
                        vetores = dict(zip(reid_indices, reid_adiantado.result()))
                    for p in itens:
                        p['descriptor'] = vetores[p['index']]
                elif self.neural:
                    with c.parte('reid'):
                        self._reid(im, itens)
                else:
                    for p in itens:
                        p['descriptor'] = self.descriptor(im, ds[p['index']])
            with c.parte('rastrear'):
                for p in itens:
                    for chave in ['bbox', 'association_world', 'world', 'descriptor', 'foot', 'appearance']:
                        p[chave] = np.array(p[chave], np.float32)
                    p['previous_flow'] = fluxo
                for s, p in self.tracker.update(itens):
                    j = self.serial(s.tid, p, s.display)
                    j['team'] = s.team  # a cor na tela é a do ID, não a de cada detecção
                    jogadores.append(j)
                com_id = {p['detection_index'] for p in jogadores}
                for p in itens:
                    if p['index'] not in com_id and p['confidence'] >= .65 and p['team'] in self.gc.team_names():
                        jogadores.append(self.serial(None, p, p['world']))
        else:
            self.tracker.pause()
        self.h_ant = h
        linha = {'frame': i, 'valid': valido, 'reason': info['reason'],
                 'camera_to_world': None if h is None else h.tolist(), 'players': jogadores}
        if getattr(self.args, 'preencher', 0) > 0:  # sem a segunda passada a linha sai como antes dela existir
            linha['items'] = detectadas
        if getattr(self.args, 'identidade', 0) > 0 and valido:
            # para o método de identidade por janelas: confiança/sobreposição e o Re-ID de cada detecção
            linha['ident'] = {'items': [{'index': int(p['index']), 'confidence': float(p['confidence']),
                                         'overlap': bool(p.get('overlap'))} for p in itens],
                              'vetores': {int(p['index']): np.asarray(p['descriptor'], np.float32)
                                          for p in itens if p.get('descriptor') is not None}}
        self.linhas.append(linha)
        m = self.medidor
        m['n'] += 1
        agora = time.perf_counter()
        if agora - m['t'] >= 1:
            m['fps'], m['n'], m['t'] = m['n'] / (agora - m['t']), 0, agora
        return linha

    def desenhar(self, im, linha, fps_tela):
        with self.cron.parte('desenhar'):
            tela = self.rb.draw_frame(im, sem_duplicata_na_tela(linha), {}, self.minimapa, self.curvas, self.titulo,
                                      self.fontes, self.rotulos)
            texto = f"tela {fps_tela:.0f} fps   analise {self.medidor['fps']:.1f} fps" + ('' if self.clf else '   (ajustando times)')
            cv2.putText(tela, texto, (12, 28), 0, .7, (0, 0, 0), 4)
            cv2.putText(tela, texto, (12, 28), 0, .7, (255, 255, 255), 2)
        return tela


def _iou(a, b):
    ix = min(a[2], b[2]) - max(a[0], b[0])
    iy = min(a[3], b[3]) - max(a[1], b[1])
    if ix <= 0 or iy <= 0:
        return 0.
    return ix * iy / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy)


def sem_duplicata_na_tela(linha, iou_minimo=.3):
    """Só para o desenho: a segunda passada põe a posição estimada de uma atleta ao lado da
    detecção sem ID dela mesma (não religa detecção lida com o outro time). Na tela isso vira a
    mesma pessoa duas vezes; aqui a detecção sem ID que cobre uma posição estimada não é
    desenhada. O rastreamento gravado não muda."""
    estimadas = [p['bbox'] for p in linha['players'] if p.get('interpolated')]
    if not estimadas:
        return linha
    ficam = [p for p in linha['players']
             if p['id'] is not None or not any(_iou(p['bbox'], e) >= iou_minimo for e in estimadas)]
    return linha if len(ficam) == len(linha['players']) else {**linha, 'players': ficam}


def _encostam(a, b):
    return min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])


def interpolar(a, b, f):
    """Linha do frame f, entre duas linhas analisadas a (antes) e b (depois): quem tem o mesmo ID
    nas duas fica no meio do caminho; quem só aparece numa entra na metade mais próxima dela.
    Se a caixa do mesmo ID não encosta na anterior, o ID pulou de pessoa: em vez de deslizar o
    rótulo por cima das outras, ele fica na posição mais próxima no tempo."""
    if a is None or f >= b['frame']:
        return b
    t = (f - a['frame']) / (b['frame'] - a['frame'])
    perto = b if t >= .5 else a
    if not (a['valid'] and b['valid']):
        return {**perto, 'frame': f}
    antes = {p['id']: p for p in a['players'] if p['id'] is not None}
    jogadores = []
    for p in b['players']:
        q = antes.pop(p['id'], None) if p['id'] is not None else None
        if q is None:
            if t >= .5:
                jogadores.append(p)
            continue
        if not _encostam(q['bbox'], p['bbox']):
            jogadores.append(p if t >= .5 else q)
            continue
        misto = dict(p)
        for chave in ('bbox', 'foot_px', 'world'):
            misto[chave] = [(1 - t) * x + t * y for x, y in zip(q[chave], p[chave])]
        jogadores.append(misto)
    if t < .5:
        jogadores += list(antes.values()) + [p for p in a['players'] if p['id'] is None]
    return {'frame': f, 'valid': True, 'reason': perto['reason'], 'camera_to_world': perto['camera_to_world'],
            'players': jogadores}


class Preenchedor:
    """Segunda passada da Task 4 (offline_refine.fill, rodada 4 congelada) numa janela deslizante.

    O rastreador perde a associação por alguns frames e retoma com o mesmo ID: nas rodadas do PC
    são ~170 lacunas por minuto, mediana de 2 frames analisados, e só 41% (E2) e 27% (Final) dos
    frames ficam com as 6 atletas identificadas. Em arquivo isso é resolvido depois, olhando o
    trecho inteiro. Ao vivo, cada linha analisada espera `espera` frames da fonte antes de ir
    para a tela; quando o ID reaparece dentro dessa janela, os frames do meio recebem a detecção
    que estava lá (`filled`, ou o `?` ganha o ID) ou a posição interpolada (`interpolated`, que o
    render_broadcast desenha tracejada), com as mesmas regras e portões do fill.

    Com `espera` menor que o detect_gap da receita (3 s) o resultado não é o do arquivo: a
    lacuna que só fecha depois de a linha sair da janela fica aberta e, pior, a atleta com a
    lacuna ainda aberta não disputa a detecção, que pode ir para outro ID. Contra o fill no
    trecho inteiro, a janela pôs um par (ID, detecção) errado em 900 frames na Final_115s com
    0,5 e 1 s de espera, e nenhum com 2 e 3 s; no E2_130s, nenhum em qualquer espera.
    Não cria identidade nova nem mexe no rastreador; custa `espera` de atraso na tela.
    Se o fill falhar, as linhas saem como o rastreador entregou e o motivo fica em `falha`."""

    def __init__(self, espera_frames, fps, parametros):
        import offline_refine
        escala = fps / FPS_RASTREADOR  # a receita conta em frames de 15 fps; a janela, em frames da fonte
        self.fill, self.espera = offline_refine.fill, espera_frames
        self.opcoes = {**parametros, 'fps': fps}
        for chave in ('max_gap', 'detect_gap'):
            if self.opcoes.get(chave):
                self.opcoes[chave] = round(self.opcoes[chave] * escala)
        self.contexto = max(self.opcoes.get('detect_gap') or 0, self.opcoes.get('max_gap', 15))
        self.linhas, self.soltas = [], 0  # janela (contexto já solto + pendentes) e quantas já saíram
        # jogadoras como o rastreador entregou, por linha: o fill sempre parte delas, como em arquivo.
        # Partir das já preenchidas (as linhas de contexto) preenchia por cima do próprio preenchimento.
        self.crus = {}
        self.religadas = self.estimadas = self.cheias_antes = self.cheias_depois = self.validas = 0
        self.vistas = 0  # atletas com ID que são detecção (as estimadas ficam à parte)
        self.falha = None

    def entrar(self, linha):
        """Guarda a linha e devolve as que já esperaram o bastante, em ordem, preenchidas."""
        self.linhas.append(linha)
        self.crus[id(linha)] = list(linha['players'])
        return self._soltar(linha['frame'] - self.espera)

    def terminar(self):
        return self._soltar(float('inf'))

    def _soltar(self, limite):
        prontas = [l for l in self.linhas[self.soltas:] if l['frame'] <= limite]
        if not prontas:
            return []
        if self.espera > 0 and self.falha is None:
            base = self.linhas[0]['frame']
            n = self.linhas[-1]['frame'] - base + 1
            # o fill indexa por frame: frames não analisados entram vazios (e válidos, para não
            # cortar a lacuna); o que ele puser neles é descartado
            densas = [{'frame': k, 'valid': True, 'players': []} for k in range(n)]
            itens = [{'items': []} for _ in range(n)]
            for l in self.linhas:
                k = l['frame'] - base
                densas[k] = {'frame': k, 'valid': l['valid'], 'players': self.crus[id(l)]}
                itens[k] = {'items': l.get('items', [])}
            try:
                cheias = self.fill(densas, itens, **self.opcoes)
            except Exception as e:  # a tela não pode cair por causa da segunda passada
                self.falha, cheias = f'{type(e).__name__}: {e}', None
                print(f'AVISO: a segunda passada falhou ({self.falha}); sigo sem fechar as lacunas de ID',
                      file=sys.stderr, flush=True)
            for l in prontas if cheias is not None else []:
                antes = self.crus[id(l)]
                l['players'] = cheias[l['frame'] - base]['players']
                if l['valid']:
                    self.validas += 1
                    self.cheias_antes += len({p['id'] for p in antes if p['id'] is not None}) >= 6
                    self.cheias_depois += len({p['id'] for p in l['players'] if p['id'] is not None}) >= 6
                    self.estimadas += sum(bool(p.get('interpolated')) for p in l['players'])
                    vistas = sum(p['id'] is not None and not p.get('interpolated') for p in l['players'])
                    self.vistas += vistas
                    self.religadas += vistas - sum(p['id'] is not None for p in antes)
        self.soltas += len(prontas)
        # fica na janela só o contexto que uma lacuna ainda aberta pode precisar
        pendente = self.linhas[self.soltas]['frame'] if self.soltas < len(self.linhas) else self.linhas[-1]['frame']
        fora = sum(l['frame'] < pendente - self.contexto for l in self.linhas[:self.soltas])
        for l in self.linhas[:fora]:
            del self.crus[id(l)]
        self.linhas, self.soltas = self.linhas[fora:], self.soltas - fora
        return prontas


class Identificador:
    """Identidade por janelas (reid_auto/identidade, AoVivo) em cima do rastreador.

    O rastreador entrega trechos com IDs que trocam em cruzamentos e cortes. A cada `passo_s`
    segundos, numa thread, o método reagrupa os trechos dos últimos `janela_s` segundos pela
    aparência (OSNet com métrica aprendida no próprio jogo) e pela regra de que duas atletas não
    estão no mesmo lugar ao mesmo tempo, e liga os grupos aos IDs globais já dados.
    A tela não espera: cada ID do rastreador é trocado pelo ID global que o último reagrupamento
    deu a ele (vale até o próximo). A versão exata, com `passo_s` de atraso, vai para `saida`.
    Os parâmetros do método foram ajustados a 30 frames/s; aqui as janelas são convertidas em
    linhas analisadas pela taxa medida de análise."""
    def __init__(self, fps, passo_s=30., janela_s=240., saida=None):
        from concurrent.futures import ThreadPoolExecutor
        from identidade.janelas import AoVivo
        self.av, self.fps, self.passo_s, self.janela_s = AoVivo(), fps, passo_s, janela_s
        self.pool, self.futuro, self.mapa, self.valido_ant = ThreadPoolExecutor(1), None, {}, True
        self.primeiro_frame, self.proximo, self.rodadas, self.falha = None, None, 0, None
        self.saida = open(saida, 'w', encoding='utf-8') if saida else None
        self.tempos = []

    def entrar(self, linha):
        av, f = self.av, linha['frame']
        if self.primeiro_frame is None:
            self.primeiro_frame, self.proximo = f, f + round(60 * self.fps)  # 1º reagrupamento com 1 min
        if not linha['valid']:
            self.valido_ant = False
            return
        if not self.valido_ant:
            av.cut()  # câmera voltou depois de corte/transição: os trechos não atravessam
        self.valido_ant = True
        extra = linha.get('ident') or {'items': [], 'vetores': {}}
        jog = [{'id': p.get('id'), 'team': p.get('team'), 'bbox': p.get('bbox'),
                'detection_index': p.get('detection_index'), 'interpolated': p.get('interpolated', False),
                'fonte': f} for p in linha['players']]
        av.rows.append({'frame': len(av.rows), 'players': jog})
        av.features.append({'items': extra['items']})
        av.vectors.append(extra['vetores'])
        if self.futuro is not None and self.futuro.done():
            self._recolher()
        if self.futuro is None and f >= self.proximo and self.falha is None:
            self.proximo = f + round(self.passo_s * self.fps)
            self.futuro = self.pool.submit(self._rodar, len(av.rows), f)

    def _rodar(self, t, f):
        av, ini = self.av, time.perf_counter()
        taxa = t / max(1e-6, (f - self.primeiro_frame + 1) / self.fps)  # linhas analisadas por segundo
        av.win, av.warm, av.refit_max = round(self.janela_s * taxa), round(120 * taxa), round(600 * taxa)
        prontas = av._passo(t)  # só as linhas que já existiam; a tela continua acrescentando
        return prontas, time.perf_counter() - ini

    def _recolher(self):
        try:
            prontas, dt = self.futuro.result()
        except Exception as e:  # a tela não pode cair por causa da identidade
            self.falha = f'{type(e).__name__}: {e}'
            print(f'AVISO: a identidade por janelas falhou ({self.falha}); sigo com os IDs do rastreador',
                  file=sys.stderr, flush=True)
            prontas, dt = [], 0
        self.futuro, self.rodadas = None, self.rodadas + 1
        self.tempos.append(dt)
        crus = {r['frame']: r for r in self.av.rows}
        for r in prontas:
            cru = crus.get(r['frame'])
            for p, q in zip(cru['players'] if cru else [], r['players']):
                if p['id'] is not None and q['id'] is not None:
                    self.mapa[p['id']] = q['id']  # o mais recente vence
            if self.saida:
                fonte = r['players'][0]['fonte'] if r['players'] else None
                self.saida.write(json.dumps({'frame': fonte, 'players': [
                    {k: (np.asarray(v).tolist() if k == 'bbox' else v) for k, v in p.items() if k != 'fonte'}
                    for p in r['players']]}) + '\n')

    def rotular(self, linha):
        """IDs da tela: o do rastreador trocado pelo global do último reagrupamento (sem atraso)."""
        if not self.mapa:
            return linha
        vistos = set()
        for p in linha['players']:
            g = self.mapa.get(p.get('id'))
            if p.get('id') is not None:
                p['id_rastreador'], p['id'] = p['id'], (g if g not in vistos else None)
                vistos.add(p['id'])
        return linha

    def terminar(self):
        if self.futuro is not None:
            self.futuro.result(); self._recolher()
        if self.saida:
            self.saida.close()


class Entrada:
    """O que o leitor alimenta: o frame mais recente para a análise (UltimoQuadro) e todos os
    frames, por um tempo, para a tela. Passou do limite, o mais antigo sai sem ser exibido."""

    def __init__(self, limite):
        self.ultimo, self.limite = UltimoQuadro(), limite
        self.trava, self.frames, self.perdidos = threading.Lock(), {}, 0

    def por(self, i, im, chegada):
        with self.trava:
            self.frames[i] = (im, chegada)
            while len(self.frames) > self.limite:
                del self.frames[min(self.frames)]
                self.perdidos += 1
        self.ultimo.por(i, im, chegada)

    def encerrar(self, motivo=None):
        self.ultimo.encerrar(motivo)

    def entre(self, a, i):
        """{índice: imagem} dos frames guardados depois de a e antes de i, sem tirá-los daqui."""
        with self.trava:
            return {k: v[0] for k, v in self.frames.items() if a < k < i}

    def ate(self, i):
        """Tira e devolve, em ordem, os frames guardados até o índice i."""
        with self.trava:
            chaves = sorted(k for k in self.frames if k <= i)
            return [(k, *self.frames.pop(k)) for k in chaves]


def analisar_em_segundo_plano(entrada, analisador, saida, parar, timeout, pronto, fonte_aberta=None):
    """Thread da análise: aquece os modelos, avisa em `pronto`, espera a fonte abrir e passa a
    analisar sempre o frame mais recente. Avisa o fim pondo o motivo (um texto) na saída.
    O timeout de 'fonte parada' só conta depois que a fonte abriu: o yt-dlp e a abertura do
    stream podem levar mais que ele, e isso não é a transmissão travada."""
    motivo = 'parada pedida'
    try:
        try:
            analisador.aquecer()
        finally:
            pronto.set()
        while fonte_aberta is not None and not fonte_aberta.wait(.1):
            if parar.is_set():
                return
        while not parar.is_set():
            try:
                item = entrada.ultimo.pegar(timeout)
            except TimeoutError as e:
                motivo = str(e)
                break
            if item is None:
                motivo = entrada.ultimo.motivo or 'a fonte terminou'
                break
            i, im, _ = item
            saida.put(analisador.analisar(i, im))
    except Exception as e:
        import traceback
        traceback.print_exc()
        motivo = f'erro na análise: {type(e).__name__}: {e}'
    finally:
        saida.put(motivo)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('fonte', help='URL da transmissão ou arquivo de vídeo (tocado em tempo real)')
    p.add_argument('--config', required=True, help='JSON do jogo (experiments/homography_improvement/configs/*.json)')
    p.add_argument('--calibracao', help='calibração da câmera (sobrepõe a da config)')
    p.add_argument('--params', default=str(EXP / 'task4/r2_params/frozen.json'),
                   help='JSON com "parameters" do rastreamento (padrão: receita congelada da Task 4)')
    p.add_argument('--confianca-time', type=float, default=.05, help='abaixo disto o time vira unknown')
    p.add_argument('--quota-janela-s', type=float, default=20, metavar='S',
                   help='a quota por time conta só os atletas vistos nos últimos S segundos, para o '
                        'substituto ganhar ID; 0 volta à quota do trecho inteiro, como em arquivo')
    # 0,3 m e não os 0,6 m da config: quem fica em pé junto à linha (árbitro, reserva, público)
    # cabe na margem de 0,6 m e às vezes herda o ID de uma atleta. Transmissão do E2 (120 s): trechos
    # com ID fora das linhas 6 -> 3, detecções sem ID fora das linhas 217 -> 107. Identidade igual nas
    # séries (E2_130s: 12-16 certas e 5-6 trocas, contra 12-14 e 6-10; Final_115s: 11 certas e 2 trocas
    # nas 3 rodadas, contra 10-13 e 0-2).
    p.add_argument('--margem-quadra', type=float, default=.3, metavar='M',
                   help='quem está a mais de M metros para fora das linhas não recebe ID; '
                        '0.6 repete a margem das configs, usada em arquivo')
    p.add_argument('--referencia', help='imagem de referência da câmera; sem isso, mediana dos primeiros ~10 s')
    p.add_argument('--segundos', type=float, default=None, help='para depois de N s; sem isso, até acabar ou q')
    p.add_argument('--sem-janela', action='store_true', help='não abre janela (só mede e grava)')
    p.add_argument('--gravar', default=None, metavar='MP4', help='grava o vídeo anotado neste arquivo')
    p.add_argument('--saida', default='outputs/aovivo/ao_vivo_completo', help='pasta do tempos.json e do rastreamento')
    p.add_argument('--resolucao', type=int, default=576, metavar='PX', help='lado do detector, múltiplo de 32')
    p.add_argument('--threads', type=int, default=2)
    p.add_argument('--threads-cv', type=int, default=8, help='threads do OpenCV (registro da câmera)')
    p.add_argument('--otimizar', action='store_true', help='compila o detector em precisão cheia (sem meia precisão)')
    p.add_argument('--meia-precisao', choices=['auto', 'sim', 'nao'], default='auto',
                   help='detector em float16: ~3x mais rápido na GPU, mesmas caixas. auto: liga se houver GPU')
    p.add_argument('--atraso', type=float, default=.35, metavar='S',
                   help='a tela mostra cada frame S segundos depois de chegar, para dar tempo de a análise '
                        'do frame seguinte ficar pronta e as marcações serem interpoladas')
    # 1 s por padrão. Em 30 rodadas alternadas no PC (0, 1 e 2 s; E2_130s e Final_115s) a identidade
    # não saiu da faixa da base em nenhum braço (E2: 12-16 certas e 4-8 trocas sem a passada, 12-14 e
    # 6-10 com 1 s, 13-16 e 5-7 com 2 s; Final: 10-12 e 0-3, 10-13 e 0-2, 9-13 e 0-3). O que muda é a
    # tela: frames com as 6 atletas identificadas ~35% -> ~80% com 1 s; 2 s não acrescenta e custa
    # mais 1 s de atraso.
    p.add_argument('--preencher', type=float, default=1., metavar='S',
                   help='segura cada análise mais S segundos para fechar as lacunas de ID: a atleta que '
                        'some e volta com o mesmo ID em até S segundos aparece também nos frames do meio. '
                        'Soma S ao atraso da tela; 0 desliga')
    p.add_argument('--params-preencher', default=str(EXP / 'task4/r4_frozen.json'),
                   help='JSON com "parameters.fill" da segunda passada (padrão: rodada 4 congelada da Task 4)')
    p.add_argument('--identidade', type=float, default=30., metavar='S',
                   help='identidade por janelas (reid_auto): reagrupa os trechos a cada S segundos olhando '
                        'os últimos 4 min; a tela usa o último resultado sem esperar. 0 desliga')
    p.add_argument('--flow-weight', type=float, default=.5,
                   help='peso do fluxo óptico no rastreador (receita congelada: 0,2; reid_auto: 0,5)')
    p.add_argument('--identidade-saida', default=None,
                   help='grava em JSONL os IDs exatos da identidade por janelas (com S segundos de atraso)')
    p.add_argument('--registro-a-cada', type=int, default=1, metavar='N',
                   help='registra a câmera em 1 de cada N frames analisados (máquina fraca, câmera fixa)')
    # Desligado por padrão: em 20 rodadas alternadas no PC (E2_130s e Final_115s, com e sem) a
    # identidade empatou no E2 (14 certas, 5 trocas) e piorou de leve na Final (2 trocas contra 0),
    # custando ~0,5 fps de análise. A tela já interpola as marcações entre duas análises.
    p.add_argument('--fluxo-intermediario', action=argparse.BooleanOptionalAction, default=False,
                   help='leva as atletas pelo fluxo óptico nos frames que a análise não alcança '
                        '(experimental: sem ganho de identidade medido; desligado por padrão)')
    p.add_argument('--registro-paralelo', action=argparse.BooleanOptionalAction, default=True,
                   help='registra a câmera numa thread, junto com a pose')
    p.add_argument('--gate-reencontro', type=float, default=.40, metavar='D',
                   help='limite de distância de aparência para religar uma atleta perdida (0 desliga)')
    p.add_argument('--pose-a-cada', type=int, default=1, metavar='N',
                   help='roda a pose em 1 de cada N frames analisados (a pose é a etapa mais cara)')
    p.add_argument('--pose-meia', action=argparse.BooleanOptionalAction, default=False,
                   help='pose em meia precisão quando o detector também estiver')
    p.add_argument('--reid-paralelo', action=argparse.BooleanOptionalAction, default=True,
                   help='calcula o Re-ID numa thread, junto com a pose e o registro da câmera')
    p.add_argument('--reid', choices=['receita', 'x1_0', 'x0_25', 'nenhum'], default='receita',
                   help='modelo de Re-ID: o da receita, um menor (x0_25) ou nenhum (máquina fraca)')
    p.add_argument('--formato', default='bestvideo[height<=720]')
    p.add_argument('--timeout', type=float, default=15, help='encerra se a fonte ficar N s sem frame')
    a = p.parse_args()
    if a.resolucao % 32:
        p.error(f'--resolucao {a.resolucao} não é múltiplo de 32 (o RF-DETR Medium recusa)')
    if a.margem_quadra < 0:
        p.error(f'--margem-quadra {a.margem_quadra:g} não pode ser negativa')
    if a.preencher < 0:
        p.error(f'--preencher {a.preencher:g} não pode ser negativo (0 desliga)')
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(errors='replace')

    cron = Cronometro()
    analisar = Completo(a, cron)
    # A análise roda numa thread própria e é ela que aquece os modelos; a fonte só abre depois.
    entrada, parar, resultados, pronto = Entrada(1), threading.Event(), queue.Queue(), threading.Event()
    fonte_aberta = threading.Event()
    analise = threading.Thread(target=analisar_em_segundo_plano,
                               args=(entrada, analisar, resultados, parar, a.timeout, pronto, fonte_aberta), daemon=True)
    analisar.entrada = entrada
    analise.start()
    pronto.wait()
    if not analise.is_alive():
        erro(f'a análise não começou: {resultados.get()}')
    cap, fps, relogio = abrir(a.fonte, a.formato)
    analisar.fps_fonte = fps
    # os frames esperam na memória o atraso da tela (análise + fechamento de lacunas), com folga
    atraso_tela = a.atraso + a.preencher
    entrada.limite = round(fps * (4 + a.preencher))
    preenchedor = None  # --preencher 0: nada da segunda passada é lido, importado nem guardado
    if a.preencher > 0:
        receita_r4 = json.loads(Path(a.params_preencher).read_text(encoding='utf-8'))['parameters']['fill']
        preenchedor = Preenchedor(round(a.preencher * fps), fps, receita_r4)
    identificador = Identificador(fps, a.identidade, saida=a.identidade_saida) if a.identidade > 0 else None
    print(f'fonte: {"tocada no relógio" if relogio else "transmissão ao vivo"}, {fps:.0f} fps, '
          f'{int(cap.get(3))}x{int(cap.get(4))} (informado)', flush=True)

    gravador = None
    if a.gravar:
        Path(a.gravar).parent.mkdir(parents=True, exist_ok=True)
        gravador = Gravador(lambda tamanho: cv2.VideoWriter(a.gravar, cv2.VideoWriter_fourcc(*'mp4v'), fps, tamanho))

    def mostrar(im):
        if a.sem_janela:
            return True
        cv2.imshow(JANELA, im)
        tecla = cv2.waitKey(1) & 0xFF
        return tecla not in (ord('q'), 27) and cv2.getWindowProperty(JANELA, cv2.WND_PROP_VISIBLE) >= 1

    # Três frentes: o leitor guarda todos os frames; a análise roda em segundo plano, sempre no
    # mais recente; aqui, a tela mostra cada frame da fonte com as marcações interpoladas entre a
    # análise anterior e a seguinte, --atraso segundos depois de ele chegar.
    leitor = threading.Thread(target=ler, args=(cap, fps, relogio, entrada, parar), daemon=True)
    leitor.start()
    fonte_aberta.set()
    inicio = time.perf_counter()
    fila, anterior, parada, fim_analise, t_fim_analise = deque(), None, None, None, None
    exibidos = pulados = exibidos_analisados = 0
    atrasos, fps_tela, marca = [], 0., [inicio, 0]
    try:
        while parada is None:
            agora = time.perf_counter()
            if a.segundos is not None and agora - inicio >= a.segundos:
                parada = f'--segundos {a.segundos:g}'
                break
            # Esvazia todas as análises prontas, não só uma: com a tela mais lenta que a análise,
            # pegar uma por volta deixava a fila de resultados crescer e o atraso subir sem fim.
            novos = []
            if fim_analise is None:
                espera = min(.02, max(.001, fila[0][2] + atraso_tela - agora)) if fila else .005
                try:
                    novos.append(resultados.get(timeout=espera))
                    while True:
                        novos.append(resultados.get_nowait())
                except queue.Empty:
                    pass
            for r in novos:
                if isinstance(r, str):
                    fim_analise, t_fim_analise = r, time.perf_counter()
                with cron.parte('fechar lacunas'):
                    if preenchedor is None:
                        prontas = [] if isinstance(r, str) else [r]
                    elif isinstance(r, str):
                        prontas = preenchedor.terminar()
                    else:
                        prontas = preenchedor.entrar(r)  # as linhas saem daqui com as lacunas de ID fechadas
                for linha in prontas:
                    if identificador is not None:
                        with cron.parte('identidade'):
                            identificador.entrar(linha)
                            identificador.rotular(linha)
                    for f, im, chegada in entrada.ate(linha['frame']):
                        fila.append((f, im, chegada, interpolar(anterior, linha, f), f == linha['frame']))
                    anterior = linha
            if fim_analise is not None and not fila:
                parada = fim_analise
                break
            mostrou = False
            agora = time.perf_counter()
            while fila and (agora >= fila[0][2] + atraso_tela or fim_analise is not None):
                f, im, chegada, linha, analisada = fila.popleft()
                if fila and agora - (chegada + atraso_tela) > .25:  # ficou para trás: pula para o mais novo
                    pulados += 1
                    continue
                # sem janela e sem gravação não há para quem desenhar
                tela = analisar.desenhar(im, linha, fps_tela) if gravador or not a.sem_janela else im
                with cron.parte('mostrar'):
                    seguir = mostrar(tela)
                atrasos.append(time.perf_counter() - chegada)
                exibidos += 1
                exibidos_analisados += analisada
                mostrou = True
                marca[1] += 1
                if time.perf_counter() - marca[0] >= 1:
                    fps_tela, marca = marca[1] / (time.perf_counter() - marca[0]), [time.perf_counter(), 0]
                if gravador:
                    with cron.parte('gravar vídeo'):
                        gravador.escrever(f, tela)
                if not seguir:
                    parada = 'pedido na janela'
                    break
                agora = time.perf_counter()
            if not mostrou and not a.sem_janela and exibidos:
                cv2.waitKey(1)  # mantém a janela respondendo enquanto espera
    except KeyboardInterrupt:
        parada = 'Ctrl+C'
    except Exception as e:  # erro no desenho, na janela ou na gravação: o que foi medido não se perde
        import traceback
        traceback.print_exc()
        parada = f'erro na tela: {type(e).__name__}: {e}'
    finally:
        fim = time.perf_counter()
        duracao = fim - inicio
        parar.set()
        entrada.encerrar()
        leitor.join(timeout=2)
        analise.join(timeout=5)
        analisar.pool.shutdown(wait=False)
        if gravador:
            gravador.fechar()
        if not a.sem_janela:
            cv2.destroyAllWindows()

    # A análise pode seguir viva se o join esgotou (frame lento): cópias, para ninguém mudar
    # o que está sendo contado e gravado.
    analise_viva = analise.is_alive()
    # Parada por --segundos, Ctrl+C, janela ou erro na tela: as linhas que ainda esperavam na
    # janela são fechadas aqui, só para o rastreamento gravado e o relatório (não vão à tela).
    if preenchedor is not None and not analise_viva:
        while True:
            try:
                r = resultados.get_nowait()
            except queue.Empty:
                break
            if not isinstance(r, str):
                preenchedor.entrar(r)
        preenchedor.terminar()
    linhas, fases = list(analisar.linhas), dict(cron.t)
    # fps da fonte e da análise contados até a análise acabar, sem o tempo de escoar a tela depois
    ativa = (t_fim_analise or fim) - inicio
    lidos = entrada.ultimo.fotografia()[0]
    validas = [l for l in linhas if l['valid']]
    ids = sorted({j['id'] for l in linhas for j in l['players'] if j['id'] is not None})
    estimadas = sum(bool(j.get('interpolated')) for l in validas for j in l['players'])
    com_id = sum(j['id'] is not None for l in validas for j in l['players']) - estimadas  # só as vistas
    sem_id = sum(j['id'] is None for l in validas for j in l['players'])
    passada = preenchedor or Preenchedor.__new__(Preenchedor)  # sem a segunda passada, contadores zerados
    if preenchedor is None:
        passada.religadas = passada.estimadas = passada.cheias_antes = passada.cheias_depois = passada.validas = 0
        passada.falha = None
    s = {'parada': parada, 'duracao_s': duracao, 'duracao_analise_s': ativa, 'fps_fonte': fps, 'lidos': lidos,
         'analisados': len(linhas), 'exibidos': exibidos, 'exibidos_analisados': exibidos_analisados,
         'exibidos_interpolados': exibidos - exibidos_analisados, 'pulados_na_tela': pulados,
         'sem_exibir_buffer_cheio': entrada.perdidos,
         'fps_analise': len(linhas) / ativa if ativa else 0., 'fps_na_tela': exibidos / duracao if duracao else 0.,
         'atraso_mediana_s': float(np.median(atrasos)) if atrasos else None,
         'atraso_p90_s': float(np.percentile(atrasos, 90)) if atrasos else None,
         'atraso_pedido_s': a.atraso, 'preencher_s': a.preencher, 'deteccoes_religadas': passada.religadas,
         'posicoes_estimadas': passada.estimadas, 'frames_passada': passada.validas,
         'frames_6_ids_antes': passada.cheias_antes, 'frames_6_ids_depois': passada.cheias_depois,
         'falha_segunda_passada': passada.falha, 'meia_precisao': analisar.meia_precisao}
    print(f'\nAO VIVO COMPLETO: parou por: {parada}')
    print(f'  fonte: {lidos} frames lidos em {ativa:.1f} s ({lidos / ativa if ativa else 0:.1f} fps; a fonte informa {fps:.0f})'
          + (f'; a tela levou mais {duracao - ativa:.1f} s para escoar' if duracao - ativa > .5 else ''))
    print(f'  análise: {len(linhas)} frames = {s["fps_analise"]:.1f} fps (1 de cada {lidos / max(len(linhas), 1):.1f})'
          + ('  [detector em meia precisão]' if analisar.meia_precisao else ''))
    print(f'  tela: {exibidos} frames = {s["fps_na_tela"]:.1f} fps: {exibidos_analisados} analisados e '
          f'{s["exibidos_interpolados"]} com marcação interpolada; pulados por atraso {pulados}, '
          f'perdidos por fila cheia {entrada.perdidos}')
    if analise_viva:
        print('  AVISO: a análise não terminou a tempo; os números param no último frame que ela entregou')
    if atrasos:
        print(f'  atraso da chegada à tela: mediana {s["atraso_mediana_s"]:.3f} s, p90 {s["atraso_p90_s"]:.3f} s '
              f'(--atraso {a.atraso:g} + --preencher {a.preencher:g}; sem o atraso da própria transmissão)')
    if a.preencher > 0:
        nv = max(passada.validas, 1)
        print(f'  segunda passada da Task 4 (janela de {a.preencher:g} s): {passada.religadas} detecções religadas ao '
              f'seu ID e {passada.estimadas} posições estimadas, somando os frames; frames com as 6 atletas '
              f'identificadas: {100 * passada.cheias_antes / nv:.0f}% -> {100 * passada.cheias_depois / nv:.0f}%')
        if passada.falha:
            print(f'  AVISO: a segunda passada falhou e foi desligada no meio: {passada.falha}')
    if identificador is not None:
        identificador.terminar()
        tm = identificador.tempos
        print(f'  identidade por janelas (a cada {a.identidade:g} s): {identificador.rodadas} reagrupamentos, '
              f'{len(set(identificador.mapa.values()))} IDs globais'
              + (f', {np.median(tm):.1f} s por reagrupamento (máx {max(tm):.1f} s, numa thread)' if tm else ''))
        if identificador.falha:
            print(f'  AVISO: a identidade por janelas falhou e foi desligada: {identificador.falha}')
    print(f'  rastreamento: {len(linhas)} frames analisados, {len(validas)} com a câmera registrada; '
          f'IDs criados: {len(ids)} {ids}; fluxo óptico em {analisar.n_fluxo} frames')
    if a.fluxo_intermediario:
        print(f'  frames intermediários cobertos pelo fluxo: {analisar.n_intermediarios} '
              f'({analisar.n_propagadas} posições de atleta propagadas)')
    if validas:
        print(f'  por frame registrado: {com_id / len(validas):.1f} atletas vistas com ID, '
              f'{estimadas / len(validas):.1f} em posição estimada, {sem_id / len(validas):.1f} sem ID')
    if analisar.clf is None:
        print('  AVISO: as cores dos times não chegaram a ser ajustadas; nenhum ID foi criado')
    if leitor.is_alive():
        print('  AVISO: a leitura ficou presa e a captura não foi liberada (comum com transmissão travada)')
    if gravador and gravador.falha:
        print(f'  AVISO: vídeo não gravado: {gravador.falha}')
    n = max(len(linhas), 1)
    print('\nPREPARO (uma vez, antes de abrir a fonte)')
    for nome in PREPARO:
        if nome in fases:
            print(f'  {nome:<22} {fases[nome]:8.2f} s')
    print(f'ANÁLISE  ({s["duracao_s"]:.1f} s)  segundos no total, por frame analisado')
    for nome, v in fases.items():
        if nome not in PREPARO and nome not in TELA:
            print(f'  {nome:<22} {v:8.2f} s  {v / n:.4f}')
    print('TELA  segundos no total, por frame exibido')
    for nome in TELA:
        if nome in fases:
            print(f'  {nome:<22} {fases[nome]:8.2f} s  {fases[nome] / max(exibidos, 1):.4f}')
    saida = Path(a.saida)
    saida.mkdir(parents=True, exist_ok=True)
    (saida / 'ao_vivo.jsonl').write_text(''.join(json.dumps({k: v for k, v in l.items() if k != 'ident'}) + '\n' for l in linhas), encoding='utf-8')
    (saida / 'tempos.json').write_text(json.dumps(
        {'resumo': s, 'fases_s': fases, 'resolucao': a.resolucao, 'janela': not a.sem_janela,
         'params': analisar.params, 'ids': ids, 'frames_analisados': len(linhas), 'frames_registrados': len(validas),
         'fonte': a.fonte if not a.fonte.startswith('http') else 'url'}, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'rastreamento: {saida / "ao_vivo.jsonl"}\ntempos: {saida / "tempos.json"}'
          + (f'\nvídeo: {a.gravar}' if a.gravar and not gravador.falha else ''))


if __name__ == '__main__':
    main()
