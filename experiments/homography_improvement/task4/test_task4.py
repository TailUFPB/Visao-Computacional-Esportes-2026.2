import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import game_config  # noqa: E402
import weights  # noqa: E402
from calibration_compare import carlos_camera_to_world, court_model, holdout_errors  # noqa: E402
from recovery_tracking import RecoveryTracker, team  # noqa: E402

sys.path.insert(0, str(HERE.parents[2]))
from paulista_pipeline import resume_point  # noqa: E402
from devices import torch_device  # noqa: E402
import render_broadcast  # noqa: E402
sys.path.insert(0, str(HERE.parents[2] / 'scripts'))
import preparar_pc  # noqa: E402
import diagnostico_pc  # noqa: E402
import demo_ao_vivo  # noqa: E402
import medir_gpu  # noqa: E402
import medir_resolucao  # noqa: E402
import ao_vivo  # noqa: E402
import ao_vivo_completo  # noqa: E402
import cache_reid  # noqa: E402

ROOT = HERE.parents[2]


def solid(bgr):
    """Imagem 100x60 da cor dada; a caixa inteira cobre o tronco."""
    return np.full((100, 60, 3), bgr, np.uint8), [0, 0, 60, 100]


class WeightsTests(unittest.TestCase):
    def test_weights_env_override(self):
        with tempfile.NamedTemporaryFile(suffix='.pth') as f:
            os.environ['CV_DETECTOR_WEIGHTS'] = f.name
            try:
                self.assertEqual(weights.detector_path(), Path(f.name))
            finally:
                del os.environ['CV_DETECTOR_WEIGHTS']

    def test_weights_fallback_order(self):
        path = weights.detector_path()
        self.assertTrue(path.name == 'rfdetr-m-basketball.pth')
        self.assertEqual(weights.reid_path('x1_0').name, 'osnet_x1_0_msmt17.pth')


class GameConfigTests(unittest.TestCase):
    def tearDown(self):
        game_config.activate(game_config.DEFAULT)

    def test_default_config_matches_original_rules(self):
        pink = cv2.cvtColor(np.uint8([[[160, 200, 200]]]), cv2.COLOR_HSV2BGR)[0, 0].tolist()
        green = cv2.cvtColor(np.uint8([[[60, 200, 200]]]), cv2.COLOR_HSV2BGR)[0, 0].tolist()
        self.assertEqual(team(*solid(pink)), 'pink')
        self.assertEqual(team(*solid(green)), 'official')
        self.assertEqual(team(*solid([20, 20, 20])), 'black')
        self.assertEqual(team(*solid([200, 200, 200])), 'unknown')

    def test_custom_team_names_are_tracked(self):
        game_config.activate(game_config.load(ROOT / 'experiments/homography_improvement/configs/paulista_final.json'))
        names = game_config.team_names()
        tracker = RecoveryTracker(max_per_team=None)
        people = [{'bbox': np.array([x * 30., 20, x * 30 + 20, 100]), 'confidence': .95, 'team': names[x % 2],
                   'world': np.array([x, 5.]), 'association_world': np.array([x, 5.]),
                   'appearance': np.ones((16, 4), np.float32) / 64, 'index': x} for x in [2, 4, 6, 8]]
        self.assertEqual(len(tracker.update(people)), 4)

    def test_best_selection_keeps_black_jersey_with_white_number(self):
        cfg = game_config.load(ROOT / 'experiments/homography_improvement/configs/paulista_e2.json')
        image = np.full((100, 60, 3), 20, np.uint8)
        image[30:45, 15:45] = 230  # número branco: ~40% do recorte do tronco
        box = [0, 0, 60, 100]
        cfg['team_selection'] = 'first'
        game_config.activate(cfg)
        self.assertEqual(team(image, box), 'white')
        cfg['team_selection'] = 'best'
        self.assertEqual(team(image, box), 'black')

    def test_in_court_margin(self):
        self.assertTrue(game_config.in_court([15.5, 11.5]))
        self.assertFalse(game_config.in_court([15.7, 5]))
        self.assertFalse(game_config.in_court([15.5, 5], margin=0))

    def test_run_game_missing_video_fails_fast(self):
        # o filho escreve em UTF-8 e o pai lê em UTF-8, com ou sem PYTHONIOENCODING no ambiente (Windows: cp1252)
        result = subprocess.run([sys.executable, str(HERE.parent / 'run_game.py'), '--video', 'nao/existe.mp4', 'detect'],
                                capture_output=True, text=True, encoding='utf-8', errors='replace', cwd=ROOT,
                                env={**os.environ, 'PYTHONIOENCODING': 'utf-8'})
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('vídeo não encontrado', result.stderr)


class Round2Tests(unittest.TestCase):
    def tearDown(self):
        game_config.activate(game_config.DEFAULT)

    def person(self, x, team='white', index=0):
        return {'bbox': np.array([x * 30., 20, x * 30 + 20, 100]), 'confidence': .95, 'team': team,
                'world': np.array([x, 5.]), 'association_world': np.array([x, 5.]),
                'appearance': np.ones((16, 4), np.float32) / 64, 'index': index}

    def test_splice_frames_map_clean_video_to_segment(self):
        import run_game
        video = Path('videos/paulista/trechos/Paulista_E2_DRIBLE_CERTO_IFC_vs_UNIMED_COHAB_238s.mp4')
        self.assertEqual(run_game.splice_frames(video), [267, 372, 702])
        self.assertEqual(run_game.splice_frames(Path('videos/outro.mp4')), [])

    def test_cut_opens_position_gate(self):
        game_config.activate(game_config.load(ROOT / 'experiments/homography_improvement/configs/paulista_final.json'))
        tracker = RecoveryTracker(max_per_team=None)
        tracker.update([self.person(2)])
        tracker.cut()
        moved = self.person(9)  # 7 m adiante, como depois de uma emenda
        (state, _), = tracker.update([moved])
        self.assertEqual(state.tid, 1)

    def test_active_quota_accepts_substitution(self):
        game_config.activate(game_config.load(ROOT / 'experiments/homography_improvement/configs/paulista_final.json'))
        for window, expected in [(None, 1), (30, 2)]:
            tracker = RecoveryTracker(max_per_team={'white': 1, 'blue': 1}, active_quota_frames=window)
            tracker.update([self.person(2)])
            for _ in range(40):
                tracker.update([])
            tracker.update([self.person(12)])
            self.assertEqual(len(tracker.states), expected)

    def test_soft_team_gate_relabels_track_by_votes(self):
        game_config.activate(game_config.load(ROOT / 'experiments/homography_improvement/configs/paulista_final.json'))
        strict = RecoveryTracker(max_per_team=None)
        soft = RecoveryTracker(max_per_team=None, team_mismatch_cost=.5, team_vote_decay=.9)
        for tracker in (strict, soft):
            tracker.update([self.person(2, 'white')])
            for _ in range(5):
                tracker.update([self.person(2, 'blue')])
        self.assertEqual(len(strict.states), 2)  # trava dura: a mesma pessoa vira dois IDs
        self.assertEqual(len(soft.states), 1)
        self.assertEqual(soft.states[0].team, 'blue')

    def test_swap_check_restores_identities_after_overlap(self):
        game_config.activate(game_config.load(ROOT / 'experiments/homography_improvement/configs/paulista_final.json'))
        a, b = np.r_[1., 0, 0], np.r_[0., 1, 0]  # aparências distintas (descritor neural)
        tracker = RecoveryTracker(max_per_team=None, swap_check={'overlap_iou': .1, 'window': 30, 'margin': .05})
        tracker.update([self.person(2, 'white', 0), self.person(6, 'white', 1)])
        first, second = sorted(tracker.states, key=lambda s: s.tid)
        first.descriptor_gallery, second.descriptor_gallery = [a], [b]

        def det(x, desc):
            return {'bbox': np.array([x, 0., x + 40, 100]), 'descriptor': desc, 'overlap': False}

        tracker.check_swaps([(first, det(100, b)), (second, det(110, a))])  # sobrepostos
        tracker.check_swaps([(first, det(300, b)), (second, det(100, a))])  # separados, aparência trocada
        self.assertEqual((first.tid, second.tid), (2, 1))
        self.assertEqual(tracker.swaps, 1)
        tracker.check_swaps([(first, det(300, b)), (second, det(100, a))])  # sem nova sobreposição: nada
        self.assertEqual(tracker.swaps, 1)

    def test_low_confidence_team_becomes_unknown(self):
        import team_model
        cfg = game_config.load(ROOT / 'experiments/homography_improvement/configs/paulista_final.json')
        cfg['team_model'] = {'light': 'white', 'dark': 'blue', 'mask': 'pose', 'min_confidence': .2}
        game_config.activate(cfg)
        teams = [[['white', .5], ['blue', .1], ['official', 1.]]]
        self.assertEqual([team_model.label(teams, 0, j) for j in range(3)], ['white', 'unknown', 'official'])


class AnnotatorAgreementTests(unittest.TestCase):
    def test_agreement_ignores_names(self):
        from compare_annotators import agreement
        a = {(1, 0): 'X', (2, 0): 'X', (2, 1): 'Y'}
        b = {(1, 0): 'joana', (2, 0): 'joana', (2, 1): 'maria', (3, 0): 'maria'}
        self.assertEqual(agreement(a, b)['concordancia_pares'], 1.)
        c = {(1, 0): 'p', (2, 0): 'q', (2, 1): 'q'}
        m = agreement(a, c)
        self.assertAlmostEqual(m['concordancia_pares'], 1 / 3)
        self.assertEqual(m['jaccard_mesma_pessoa'], 0.)


class CalibrationTests(unittest.TestCase):
    calib = json.loads((ROOT / 'assets/calibration/Paulista_E2_DRIBLE_CERTO_IFC_vs_UNIMED_COHAB.json').read_text())

    def test_carlos_conversion_keeps_court_frame(self):
        G = carlos_camera_to_world(self.calib)
        errors = holdout_errors(G, self.calib, court_model(self.calib))
        self.assertLess(errors['m']['mediana'], .3)
        # A linha de fundo (y = 0) fica mais longe da câmera, então mais acima na imagem.
        inv = np.linalg.inv(G)
        top = inv @ [7.5, 0, 1]
        bottom = inv @ [7.5, 11, 1]
        self.assertLess(top[1] / top[2], bottom[1] / bottom[2])

    def test_holdout_errors_zero_for_exact_homography(self):
        court = court_model(self.calib)
        G = carlos_camera_to_world(self.calib)
        inv = np.linalg.inv(G)

        def pixel(xy):
            p = inv @ [xy[0], xy[1], 1]
            return [float(p[0] / p[2]), float(p[1] / p[2])]

        (cx, cy), r, _, _ = court.arcs_m['arco de 2 pontos']
        synthetic = {'points': [{'id': 6, **dict(zip('uv', pixel(court.keypoints_m[6])))}],
                     'lines': [{'name': 'linha de fundo', 'pixels': [pixel([3, 0]), pixel([12, 0])]}],
                     'arcs': [{'name': 'arco de 2 pontos', 'pixels': [pixel([cx, cy + r])]}]}
        errors = holdout_errors(G, synthetic, court)
        self.assertLess(errors['m']['max'], 1e-3)
        self.assertLess(errors['px']['max'], .05)


class DetectionCacheResumeTests(unittest.TestCase):
    """O cache de detecções é escrito em append e lido por índice de linha.

    Dois processos no mesmo arquivo duplicavam frames sem aviso, desalinhando pose, times,
    features e as referências de identidade. Agora isso falha alto.
    """

    def test_resumes_after_the_last_frame(self):
        self.assertEqual(resume_point([{'frame': i} for i in range(5)]), 5)

    def test_empty_cache_starts_from_zero(self):
        self.assertEqual(resume_point([]), 0)

    def test_refuses_repeated_frames(self):
        with self.assertRaises(SystemExit):
            resume_point([{'frame': 0}, {'frame': 1}, {'frame': 1}, {'frame': 2}])

    def test_refuses_frames_out_of_order(self):
        with self.assertRaises(SystemExit):
            resume_point([{'frame': 0}, {'frame': 2}, {'frame': 1}])


class DeviceTests(unittest.TestCase):
    """Em que dispositivo a pose e o Re-ID rodam: variável de ambiente, depois GPU, depois CPU."""

    NOMES = ('CV_DEVICE', 'CV_POSE_DEVICE', 'CV_REID_DEVICE')

    def setUp(self):
        self.antes = {k: os.environ.pop(k, None) for k in self.NOMES}

    def tearDown(self):
        for k, v in self.antes.items():
            os.environ.pop(k, None)
            if v is not None:
                os.environ[k] = v

    def test_sem_variavel_usa_a_gpu_quando_ha(self):
        # sob ROCm a placa AMD também aparece como 'cuda'
        self.assertEqual(torch_device('pose', cuda_available=True), 'cuda')

    def test_sem_variavel_e_sem_gpu_fica_em_cpu(self):
        self.assertEqual(torch_device('reid', cuda_available=False), 'cpu')

    def test_nunca_escolhe_mps_sozinho(self):
        # no M4 a pose em MPS mediu 1,64 s/frame contra 0,13 em CPU
        import torch
        from unittest import mock
        with mock.patch.object(torch.cuda, 'is_available', return_value=False), \
                mock.patch.object(torch.backends.mps, 'is_available', return_value=True):
            self.assertEqual(torch_device('pose'), 'cpu')

    def test_variavel_da_etapa_vence_a_global(self):
        os.environ['CV_DEVICE'] = 'cpu'
        os.environ['CV_POSE_DEVICE'] = 'mps'
        self.assertEqual(torch_device('pose', cuda_available=True), 'mps')
        self.assertEqual(torch_device('reid', cuda_available=True), 'cpu')

    def test_variavel_global_vale_para_todas_as_etapas(self):
        os.environ['CV_DEVICE'] = 'CUDA:1'
        self.assertEqual(torch_device('pose', cuda_available=False), 'cuda:1')
        self.assertEqual(torch_device('reid', cuda_available=False), 'cuda:1')

    def test_nome_invalido_falha_alto(self):
        os.environ['CV_DEVICE'] = 'gpu'
        with self.assertRaises(SystemExit):
            torch_device('pose', cuda_available=True)


class RenderFontTests(unittest.TestCase):
    """A fonte do vídeo final não pode depender de existir a do macOS."""

    def setUp(self):
        self.antes = os.environ.pop('CV_FONT', None)

    def tearDown(self):
        os.environ.pop('CV_FONT', None)
        if self.antes is not None:
            os.environ['CV_FONT'] = self.antes

    def test_escolhe_o_primeiro_candidato_que_existe(self):
        with tempfile.TemporaryDirectory() as d:
            regular, negrito = Path(d) / 'r.ttf', Path(d) / 'b.ttf'
            regular.touch(); negrito.touch()
            candidatos = [(str(Path(d) / 'falta.ttf'), None), (str(regular), str(negrito))]
            self.assertEqual(render_broadcast.font_file(False, candidatos), str(regular))
            self.assertEqual(render_broadcast.font_file(True, candidatos), str(negrito))

    def test_fonte_variavel_usa_o_mesmo_arquivo_no_negrito(self):
        with tempfile.TemporaryDirectory() as d:
            unica = Path(d) / 'sf.ttf'
            unica.touch()
            self.assertEqual(render_broadcast.font_file(True, [(str(unica), None)]), str(unica))

    def test_sem_arquivo_de_negrito_usa_o_regular(self):
        with tempfile.TemporaryDirectory() as d:
            regular = Path(d) / 'segoeui.ttf'
            regular.touch()
            self.assertEqual(render_broadcast.font_file(True, [(str(regular), str(Path(d) / 'segoeuib.ttf'))]),
                             str(regular))

    def test_cv_font_inexistente_falha_com_mensagem(self):
        os.environ['CV_FONT'] = '/nao/existe/fonte.ttf'
        with self.assertRaises(SystemExit):
            render_broadcast.font_file(False)

    def test_cv_font_vence_os_candidatos(self):
        with tempfile.NamedTemporaryFile(suffix='.ttf') as f:
            os.environ['CV_FONT'] = f.name
            self.assertEqual(render_broadcast.font_file(True, [('/outra.ttf', None)]), f.name)

    def test_sem_nenhuma_fonte_nao_quebra(self):
        from PIL import Image, ImageDraw
        f = render_broadcast.font(14, True, candidates=[('/nao/existe.ttf', '/nao/existe-b.ttf')])
        im = Image.new('RGB', (200, 30))
        ImageDraw.Draw(im).text((2, 2), 'PAULISTA 3x3 · FINAL', font=f, fill=(255, 255, 255))
        self.assertGreater(np.asarray(im).max(), 0)

    @unittest.skipUnless(sys.platform == 'darwin', 'fonte do macOS')
    def test_no_mac_continua_na_fonte_do_sistema(self):
        self.assertEqual(render_broadcast.font_file(False), '/System/Library/Fonts/SFNS.ttf')


class ReidManifestTests(unittest.TestCase):
    """O manifesto diz em que dispositivo as linhas do cache foram calculadas."""

    def test_primeira_rodada_grava_o_dispositivo(self):
        self.assertEqual(cache_reid.manifest_devices(None, 'cuda', processed=900), ['cuda'])

    def test_rodada_que_nao_calcula_nada_mantem_o_anterior(self):
        self.assertEqual(cache_reid.manifest_devices({'devices': ['mps']}, 'cpu', processed=0), ['mps'])

    def test_retomada_em_outro_dispositivo_vira_mistura(self):
        anterior = {'device': 'cpu'}  # manifesto antigo, sem a lista
        self.assertEqual(cache_reid.manifest_devices(anterior, 'cuda', processed=10), ['cpu', 'cuda'])
        self.assertEqual(cache_reid.device_label(['cpu', 'cuda']), 'misto: cpu+cuda')
        self.assertEqual(cache_reid.device_label(['cpu']), 'cpu')


class DiagnosticoFonteTests(unittest.TestCase):
    """O diagnóstico confere a fonte do render pelo FONTS de verdade, não por uma constante velha."""

    RENDER = (HERE / 'render_broadcast.py').read_text(encoding='utf-8')

    def test_le_as_fontes_do_render(self):
        fontes = diagnostico_pc.fontes_do_render(self.RENDER)
        self.assertIn('win32', fontes)
        self.assertIn('darwin', fontes)

    def test_acusa_quando_nenhuma_fonte_do_sistema_existe(self):
        self.assertFalse(diagnostico_pc.alguma_fonte(self.RENDER, 'win32', existe=lambda p: False))
        self.assertTrue(diagnostico_pc.alguma_fonte(self.RENDER, 'win32',
                                                    existe=lambda p: p.endswith('arial.ttf')))


class PrepararPcTests(unittest.TestCase):
    """O script do PC não pode trocar o PyTorch da placa pelo da NVIDIA ou pelo de CPU."""

    PYPROJECT = (HERE.parents[2] / 'pyproject.toml').read_text(encoding='utf-8')

    def test_tira_o_pytorch_das_dependencias(self):
        deps = preparar_pc.dependencias_sem_torch(self.PYPROJECT)
        nomes = {preparar_pc.nome(d) for d in deps}
        self.assertFalse(nomes & {'torch', 'torchvision', 'torchaudio'})
        self.assertIn('rfdetr', nomes)
        self.assertIn('ultralytics', nomes)

    def test_nome_ignora_versao_e_maiusculas(self):
        self.assertEqual(preparar_pc.nome('Pillow==11.3.0'), 'pillow')
        self.assertEqual(preparar_pc.nome('open_clip_torch==3.3.0'), 'open-clip-torch')
        self.assertEqual(preparar_pc.nome('torch>=2'), 'torch')

    def test_prende_a_versao_do_torch_instalado(self):
        self.assertEqual(preparar_pc.restricoes({'torch': '2.9.1+rocm7.2.1', 'torchvision': None}),
                         'torch==2.9.1+rocm7.2.1\n')

    def test_decide_o_que_fazer_com_o_torch(self):
        d = preparar_pc.decidir_torch
        self.assertEqual(d('2.9.1+rocm7.2.1', True, False), 'manter')
        self.assertEqual(d(None, False, True), 'instalar')
        # torch de CPU ou da NVIDIA num PC com AMD: não pode ser mantido em silêncio
        self.assertEqual(d('2.8.0+cu128', False, True), 'reinstalar')
        self.assertEqual(d('2.8.0', False, False), 'parar')
        self.assertEqual(d(None, False, False), 'parar')

    def test_detecta_venv_sem_pip(self):
        # venv criado pelo uv não traz pip
        with tempfile.TemporaryDirectory() as d:
            subprocess.run([sys.executable, '-m', 'venv', '--without-pip', d], check=True)
            self.assertFalse(preparar_pc.tem_pip(preparar_pc.python_do_venv(Path(d))))

    def test_plano_mostra_comando_que_da_para_colar(self):
        # sem aspas o >= vira redirecionamento, no zsh e também no PowerShell e no cmd
        for plataforma, esperado in (('darwin', "pip install 'numpy>=2.0.0'"), ('linux', "pip install 'numpy>=2.0.0'"),
                                     ('win32', 'pip install "numpy>=2.0.0"')):
            self.assertEqual(preparar_pc.mostrar(['pip', 'install', 'numpy>=2.0.0'], plataforma), esperado)
        self.assertEqual(preparar_pc.mostrar([r'C:\a b\python.exe', '-m', 'pip'], 'win32'), r'"C:\a b\python.exe" -m pip')
        self.assertEqual(preparar_pc.mostrar(['pip', 'install', 'rfdetr'], 'win32'), 'pip install rfdetr')

    def test_simular_nao_instala_e_recusa_torch_sem_indice(self):
        with tempfile.TemporaryDirectory() as d:
            r = subprocess.run([sys.executable, str(HERE.parents[2] / 'scripts/preparar_pc.py'),
                                '--simular', '--repo', d, '--venv', str(Path(d) / 'venv')],
                               capture_output=True, text=True, timeout=60)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn('--torch-index', r.stdout)
            self.assertFalse((Path(d) / 'venv').exists(), 'simular não pode criar nada')


class DiagnosticoVideoTests(unittest.TestCase):
    """O diagnóstico mede num vídeo de verdade, nunca no '._' que o macOS cria ao copiar, e não inventa tempo zero."""

    def _video(self, caminho, frames):
        w = cv2.VideoWriter(str(caminho), cv2.VideoWriter_fourcc(*'mp4v'), 30, (64, 48))
        for i in range(frames):
            w.write(np.full((48, 64, 3), i % 255, np.uint8))
        w.release()

    def test_ignora_arquivo_oculto_do_macos(self):
        self.assertFalse(diagnostico_pc.video_real(Path('._Paulista_E2_130s.mp4')))
        self.assertTrue(diagnostico_pc.video_real(Path('Paulista_E2_130s.mp4')))

    def test_escolhe_o_primeiro_video_legivel(self):
        with tempfile.TemporaryDirectory() as d:
            oculto, real = Path(d) / '._a.mp4', Path(d) / 'a.mp4'
            oculto.write_bytes(b'\x00\x05\x16\x07' + b'\x00' * 4000)  # cabeçalho AppleDouble
            self._video(real, 60)
            escolhido, imagens = diagnostico_pc.escolher_video([oculto, real], 5, passo=10)
            self.assertEqual(escolhido, real)
            self.assertEqual(len(imagens), 5)

    def test_video_curto_demais_nao_serve(self):
        with tempfile.TemporaryDirectory() as d:
            curto = Path(d) / 'curto.mp4'
            self._video(curto, 20)
            self.assertEqual(diagnostico_pc.escolher_video([curto], 5, passo=10), (None, []))

    def test_sem_video_legivel_a_medicao_falha_em_vez_de_dar_zero(self):
        with tempfile.TemporaryDirectory() as d:
            oculto = Path(d) / 'videos/paulista/trechos/._a.mp4'
            oculto.parent.mkdir(parents=True)
            oculto.write_bytes(b'\x00' * 100)
            with self.assertRaisesRegex(RuntimeError, 'nenhum vídeo legível'):
                diagnostico_pc.medir(Path(d), ['cpu'], [2])

    def test_saida_do_git_em_utf8(self):
        import inspect
        self.assertIn("encoding='utf-8'", inspect.getsource(diagnostico_pc.sh))


class ProgramaNoVenvTests(unittest.TestCase):
    """yt-dlp instalado com o pip do venv fica em .venv\\Scripts, fora do PATH: o diagnóstico e a captura acham assim mesmo."""

    def _confere(self, modulo):
        with tempfile.TemporaryDirectory() as d:
            exe = Path(d) / ('yt-dlp.exe' if os.name == 'nt' else 'yt-dlp')
            exe.write_text('')
            self.assertEqual(modulo.programa('yt-dlp', pasta=Path(d), procurar=lambda n: None), str(exe))
            self.assertEqual(modulo.programa('yt-dlp', pasta=Path(d) / 'nada', procurar=lambda n: '/usr/bin/yt-dlp'),
                             '/usr/bin/yt-dlp')
            self.assertIsNone(modulo.programa('yt-dlp', pasta=Path(d) / 'nada', procurar=lambda n: None))

    def test_diagnostico(self):
        self._confere(diagnostico_pc)

    def test_captura(self):
        self._confere(demo_ao_vivo)

    def test_exe_do_windows(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / 'yt-dlp.exe').write_text('')
            for modulo in (diagnostico_pc, demo_ao_vivo):
                self.assertEqual(modulo.programa('yt-dlp', pasta=Path(d), procurar=lambda n: None),
                                 str(Path(d) / 'yt-dlp.exe'))


class MedirGpuTests(unittest.TestCase):
    """O teste de velocidade da GPU separa o custo da primeira vez de cada tamanho de lote e só confirma a hipótese com os dois sinais."""

    def test_lote_fixo(self):
        self.assertEqual(medir_gpu.lote_fixo(0), [])
        self.assertEqual(medir_gpu.lote_fixo(7), [16])
        self.assertEqual(medir_gpu.lote_fixo(16), [16])
        self.assertEqual(medir_gpu.lote_fixo(17), [16, 16])

    def test_resumo_separa_primeira_vez(self):
        r = medir_gpu.resumo([1.0, 1.0, .1, .1, .1], [5, 7, 5, 7, 5])
        self.assertEqual(r['tamanhos'], 2)
        self.assertAlmostEqual(r['primeira_vez'], 1.0)
        self.assertAlmostEqual(r['repetida'], .1)
        self.assertAlmostEqual(r['mediana'], .1)

    def _r(self, var_med, prim, rep, fixo_med):
        base = {'mediana': var_med, 'primeira_vez': prim, 'repetida': rep}
        return {'reid variável': base, 'reid lote fixo': {'mediana': fixo_med}, 'reid pré-aquecido': {'mediana': fixo_med}}

    def test_veredito_separa_custo_de_primeira_vez_e_ganho_de_regime(self):
        # o caso real da RX 9070 XT: 1ª vez 22× mais lenta, mas lote fixo não muda a mediana
        linhas = medir_gpu.veredito(self._r(.021, .463, .021, .021))
        self.assertIn('custo de 1ª vez CONFIRMADO', linhas[0])
        self.assertIn('não mudam', linhas[0])
        linhas = medir_gpu.veredito(self._r(.16, 1.0, .02, .03))
        self.assertIn('CONFIRMADO', linhas[0])
        self.assertIn('caem de 0.160 para 0.030', linhas[0])
        self.assertIn('sem custo de 1ª vez', medir_gpu.veredito(self._r(.16, .17, .16, .15))[0])

    def test_regime_escolhe_a_melhor_variante_da_gpu_contra_a_cpu(self):
        gpu = {'pose variável': {'mediana': .29}, 'pose lote fixo': {'mediana': .02}, 'reid variável': {'mediana': .16}}
        cpu = {'pose variável': {'mediana': .05}, 'reid variável': {'mediana': .07}}
        linhas = medir_gpu.regime(gpu, cpu)
        self.assertTrue(linhas[0].startswith('reid') and linhas[0].endswith('CPU'))
        self.assertIn('lote fixo', linhas[1])
        self.assertTrue(linhas[1].endswith('GPU'))

    def test_diferenca_entre_variantes(self):
        self.assertEqual(medir_gpu.diferenca([[[1.0, 2.0]], None], [[[1.0, 2.5]], [[9.0]]], 'reid'), .5)
        # frame com 3 recortes: o 1º sem pessoa, o 2º igual a menos de 3 px, o 3º com outra contagem de pessoas
        a = [[None, [[[10.0, 10.0]] * 17], [[[0.0, 0.0]] * 17]]]
        b = [[[[[5.0, 5.0]] * 17], [[[10.0, 13.0]] * 17], [[[0.0, 0.0]] * 17, [[1.0, 1.0]] * 17]]]
        self.assertEqual(medir_gpu.diferenca(a, b, 'pose'), 3.0)


class AquecimentoTests(unittest.TestCase):
    """Na GPU AMD cada tamanho novo de lote custa ~1 s na pose: a demo passa por todos antes do jogo,
    e o diagnóstico mede depois de uma passada inteira, senão mede só esse custo."""

    def test_demo_aquece_todos_os_tamanhos_com_recortes_de_formas_diferentes(self):
        chamadas = []

        class Falso:
            def estimate_on_crops(self, crops, origens, caixas=None):
                chamadas.append([c.shape for c in crops])
                return [None] * len(crops)
        demo_ao_vivo.aquecer_pose(Falso(), ate=6)
        self.assertEqual([len(c) for c in chamadas], [1, 2, 3, 4, 5, 6])
        for formas in chamadas[1:]:  # formas diferentes: o ultralytics leva todas a 256x256, como num frame real
            self.assertEqual(len(set(formas)), len(formas))

    def test_diagnostico_mede_em_regime(self):
        vistos = set()

        def fn(n):
            if n not in vistos:
                vistos.add(n)
                time.sleep(.05)  # custo de 1ª vez de um tamanho
        imagens = [1, 2, 3, 1, 2, 3, 1, 2]
        self.assertLess(diagnostico_pc.cronometrar(fn, imagens, 3), .01)


class TemposDemoTests(unittest.TestCase):
    """O demo separa o tempo de cada fase e estima o custo frame a frame de um ao vivo de verdade,
    sem a carga inicial nem a segunda leitura do vídeo que só existe no modo gravado."""

    def _relogio(self, passos):
        it = iter(passos)
        return lambda: next(it)

    def test_cronometro_soma_por_fase(self):
        c = demo_ao_vivo.Cronometro(self._relogio([0, 1, 10, 13, 20, 22]))
        with c.parte('detector'):
            pass
        with c.parte('pose'):
            pass
        with c.parte('detector'):
            pass
        self.assertEqual(c.t, {'detector': 3, 'pose': 3})

    def test_cronometro_registra_mesmo_com_erro(self):
        c = demo_ao_vivo.Cronometro(self._relogio([0, 5]))
        with self.assertRaises(ValueError):
            with c.parte('ajuste'):
                raise ValueError
        self.assertEqual(c.t['ajuste'], 5)

    def test_leitura_cronometrada_conta_cada_frame(self):
        c = demo_ao_vivo.Cronometro()
        self.assertEqual(list(demo_ao_vivo.cronometrado(iter([1, 2, 3]), c, 'ler')), [1, 2, 3])
        self.assertIn('ler', c.t)

    def test_ao_vivo_soma_so_o_custo_por_frame(self):
        t = {'carregar detector': 30.0, 'aquecer pose': 16.0, 'ajustar times': 4.0, 'ler (desenho)': 9.0,
             'ler': 9.0, 'detector': 36.0, 'pose': 9.0, 'tronco': 1.0, 'classificar times': 4.5,
             'desenhar': 4.5, 'gravar vídeo': 9.0}
        por_frame, fps, pular = demo_ao_vivo.ao_vivo(t, 450, 15)
        self.assertAlmostEqual(por_frame, 73.0 / 450)
        self.assertAlmostEqual(fps, 450 / 73.0)
        self.assertEqual(pular, 3)  # 15 fps * 0,162 s = 2,4 -> 1 de cada 3

    def test_ao_vivo_ignora_o_primeiro_frame_que_compila_o_detector(self):
        # rodada B do PC: com --otimizar, o 1º frame leva ~12,8 s compilando; em regime são 0,1 s
        t = {'primeiro frame': 12.9, 'ler': .3, 'detector': 299 * .077, 'pose': 299 * .021, 'tronco': 299 * .001}
        por_frame, _, pular = demo_ao_vivo.ao_vivo(t, 300, 15, quadros={'detector': 299, 'pose': 299, 'tronco': 299})
        self.assertAlmostEqual(por_frame, .3 / 300 + .077 + .021 + .001)
        self.assertEqual(pular, 2)

    def test_ao_vivo_sem_frames(self):
        self.assertEqual(demo_ao_vivo.ao_vivo({}, 0, 15), (0.0, 0.0, 1))


class ResolucaoTests(unittest.TestCase):
    """Resolução menor no detector: mede quantos jogadores da resolução de referência (576) ainda
    são achados, separando os pequenos (os de longe, que somem primeiro)."""

    def test_iou(self):
        self.assertAlmostEqual(medir_resolucao.iou([0, 0, 10, 10], [0, 0, 10, 10]), 1.0)
        self.assertAlmostEqual(medir_resolucao.iou([0, 0, 10, 10], [5, 0, 15, 10]), 50 / 150)
        self.assertEqual(medir_resolucao.iou([0, 0, 10, 10], [20, 20, 30, 30]), 0.0)

    def test_casar_um_a_um_pelo_maior_iou(self):
        ref = [[0, 0, 10, 10], [100, 0, 110, 10]]
        cand = [[1, 0, 11, 10], [0, 0, 10, 10], [300, 0, 310, 10]]
        pares = medir_resolucao.casar(ref, cand, .5)
        self.assertEqual(sorted(pares), [(0, 1, 1.0)])  # a ref 0 fica com o melhor; a 1 não tem par

    def test_comparar_conta_achados_pequenos_e_sobras(self):
        ref = [[[0, 0, 10, 100], [50, 0, 60, 20]], [[0, 0, 10, 100]]]   # pequenos: altura no terço menor
        cand = [[[0, 0, 10, 100]], [[0, 0, 10, 100], [500, 500, 510, 600]]]
        r = medir_resolucao.comparar(ref, cand)
        self.assertEqual(r['ref'], 3)
        self.assertAlmostEqual(r['achados'], 2 / 3)
        self.assertAlmostEqual(r['achados_pequenos'], 0.0)
        self.assertEqual(r['sobras'], 1)

    def test_comparar_consigo_mesmo(self):
        ref = [[[0, 0, 10, 100], [50, 0, 60, 20]]]
        r = medir_resolucao.comparar(ref, ref)
        self.assertEqual((r['achados'], r['achados_pequenos'], r['sobras']), (1.0, 1.0, 0))

    def test_resolucoes_validas(self):
        self.assertEqual(medir_resolucao.resolucoes('448,576,384'), [576, 448, 384])  # 576 primeiro: é a referência
        self.assertEqual(medir_resolucao.resolucoes('448'), [576, 448])
        with self.assertRaises(SystemExit):
            medir_resolucao.resolucoes('500')

    def test_demo_aceita_resolucao(self):
        import inspect
        self.assertIn("'--resolucao'", inspect.getsource(demo_ao_vivo.main))
        self.assertIn('resolution=args.resolucao', inspect.getsource(demo_ao_vivo.rodar))


class AoVivoTests(unittest.TestCase):
    """Ao vivo de verdade: processa sempre o frame mais recente, descarta os que chegaram enquanto
    isso, grava o vídeo com a duração da transmissão e mede fps na tela e atraso."""

    def _leitor(self, u, n=None, intervalo=.002):
        import threading
        parar = threading.Event()

        def rodar():
            i = 0
            while not parar.is_set() and (n is None or i < n):
                u.por(i, np.zeros((4, 4, 3), np.uint8), time.perf_counter())
                i += 1
                time.sleep(intervalo)
            u.encerrar('a fonte terminou')
        th = threading.Thread(target=rodar, daemon=True)
        th.start()
        return parar, th

    def _processar(self, u, analisar=None, mostrar=None, limite_s=None, timeout=2, gravar=None):
        def lento(i, im):
            time.sleep(.01)
            return im
        return ao_vivo.processar(u, analisar or lento, mostrar or (lambda im: True), gravar or (lambda i, im: None),
                                 demo_ao_vivo.Cronometro(), limite_s, timeout)

    def _fecha(self, r):
        self.assertEqual(r['lidos'], r['pegos'] + r['descartados'] + r['sobrou'])
        self.assertLessEqual(r['pegos'] - r['processados'], 1)

    def test_ultimo_quadro_entrega_o_mais_novo_e_conta_descartes(self):
        u = ao_vivo.UltimoQuadro()
        for i in range(3):
            u.por(i, f'im{i}', float(i))
        self.assertEqual(u.pegar(timeout=.1)[0], 2)
        self.assertEqual((u.lidos, u.descartados), (3, 2))
        u.por(3, 'im3', 3.0)
        u.encerrar('fim')
        self.assertEqual(u.pegar(timeout=.1)[0], 3)  # o último frame ainda sai depois do fim
        self.assertIsNone(u.pegar(timeout=.1))
        self.assertEqual(u.motivo, 'fim')

    def test_processamento_lento_descarta_e_segue_em_ordem(self):
        u = ao_vivo.UltimoQuadro()
        self._leitor(u, n=40)
        vistos = []
        r = self._processar(u, gravar=lambda i, im: vistos.append(i))
        self.assertEqual(vistos, sorted(set(vistos)))
        self.assertEqual(vistos[-1], 39)
        self.assertGreater(r['descartados'], 0)
        self.assertEqual(r['parada'], 'a fonte terminou')
        self._fecha(r)
        self.assertEqual(len(r['atrasos']), r['processados'])

    def test_conta_fecha_quando_para_por_tempo(self):
        u = ao_vivo.UltimoQuadro()
        parar, th = self._leitor(u)
        r = self._processar(u, limite_s=.2)
        parar.set(); th.join(1)
        self.assertIn('--segundos', r['parada'])
        self._fecha(r)
        self.assertEqual(r['lidos'], r['processados'] + r['descartados'] + r['sobrou'])

    def test_tecla_q_encerra_no_meio(self):
        u = ao_vivo.UltimoQuadro()
        parar, th = self._leitor(u)
        chamadas = []

        def mostrar(im):
            chamadas.append(1)
            return len(chamadas) < 3
        r = self._processar(u, mostrar=mostrar)
        parar.set(); th.join(1)
        self.assertEqual(r['processados'], 3)
        self.assertEqual(r['parada'], 'pedido na janela')
        self._fecha(r)

    def test_ctrl_c_devolve_o_parcial(self):
        u = ao_vivo.UltimoQuadro()
        parar, th = self._leitor(u)
        n = []

        def analisar(i, im):
            n.append(i)
            if len(n) == 4:
                raise KeyboardInterrupt
            return im
        r = self._processar(u, analisar=analisar)
        parar.set(); th.join(1)
        self.assertEqual(r['parada'], 'Ctrl+C')
        self.assertEqual(r['processados'], 3)
        self._fecha(r)

    def test_fonte_travada_devolve_o_parcial(self):
        r = self._processar(ao_vivo.UltimoQuadro(), timeout=.05)
        self.assertIn('sem mandar frame', r['parada'])
        self.assertEqual(r['processados'], 0)

    def test_leitor_diz_por_que_parou(self):
        class Cap:
            def __init__(self, falha=None):
                self.n, self.falha, self.solto = 0, falha, False

            def read(self):
                self.n += 1
                if self.falha and self.n == 3:
                    raise self.falha
                return (self.n <= 5), np.zeros((4, 4, 3), np.uint8)

            def release(self):
                self.solto = True
        import threading
        for falha, esperado in ((None, 'terminou'), (RuntimeError('rede'), 'rede')):
            u, cap = ao_vivo.UltimoQuadro(), Cap(falha)
            ao_vivo.ler(cap, 30, False, u, threading.Event())
            self.assertIn(esperado, u.motivo)
            self.assertTrue(cap.solto)

    def test_gravador_repete_o_ultimo_quadro_nos_buracos(self):
        escritos, tamanhos = [], []

        class Escritor:
            def isOpened(self):
                return True

            def write(self, im):
                escritos.append(int(im[0, 0, 0]))

            def release(self):
                pass

        def abrir(tamanho):
            tamanhos.append(tamanho)
            return Escritor()
        g = ao_vivo.Gravador(abrir)
        q = lambda v, h=4, w=6: np.full((h, w, 3), v, np.uint8)  # noqa: E731
        g.escrever(0, q(1))
        g.escrever(3, q(2))
        g.escrever(4, q(3, h=8, w=12))  # a transmissão mudou de tamanho: redimensiona, não estraga o vídeo
        self.assertEqual(escritos, [1, 1, 1, 2, 3])
        self.assertEqual(tamanhos, [(6, 4)])  # aberto com o tamanho do primeiro frame

    def test_gravador_que_nao_abre_desliga_sem_derrubar(self):
        class Fechado:
            def isOpened(self):
                return False
        g = ao_vivo.Gravador(lambda tamanho: Fechado())
        g.escrever(0, np.zeros((4, 6, 3), np.uint8))
        g.escrever(1, np.zeros((4, 6, 3), np.uint8))
        self.assertIsNotNone(g.falha)

    def test_sem_duplicadas_mantem_o_formato_do_demo(self):
        ds = [[0, 0, 10, 10, .9, 3], [0, 0, 10, 10.5, .8, 3], [50, 0, 60, 10, .7, 3]]
        self.assertEqual(ao_vivo.sem_duplicadas(ds, .6), [ds[0], ds[2]])
        self.assertEqual(ao_vivo.sem_duplicadas(ds, 0), ds)  # 0 desliga

    def test_espera_para_tocar_o_arquivo_em_tempo_real(self):
        self.assertAlmostEqual(ao_vivo.espera(30, 15, inicio=100.0, agora=101.0), 1.0)
        self.assertEqual(ao_vivo.espera(10, 15, inicio=100.0, agora=101.0), 0.0)  # atrasado: não espera

    def test_saida_do_ytdlp(self):
        self.assertEqual(ao_vivo.interpretar_ytdlp('True\nhttps://x/v.m3u8\n'), (True, 'https://x/v.m3u8'))
        self.assertEqual(ao_vivo.interpretar_ytdlp('False\nhttps://x/v.mp4\nhttps://x/a.m4a\n'),
                         (False, 'https://x/v.mp4'))
        self.assertEqual(ao_vivo.interpretar_ytdlp('NA\nhttps://x/v\n'), (None, 'https://x/v'))
        self.assertEqual(ao_vivo.interpretar_ytdlp('ERROR: nada'), (None, None))

    def test_resumo(self):
        r = {'processados': 80, 'pegos': 80, 'lidos': 151, 'descartados': 70, 'sobrou': 1, 'duracao_s': 10.0,
             'atrasos': [.1] * 70 + [.5] * 10, 'parada': 'x'}
        s = ao_vivo.resumo(r, fps_fonte=15, esperando=2.0)
        self.assertAlmostEqual(s['fps_na_tela'], 8.0)
        self.assertAlmostEqual(s['capacidade_fps'], 10.0)  # 80 frames em 8 s de trabalho
        self.assertAlmostEqual(s['atraso_mediana_s'], .1)
        self.assertAlmostEqual(s['fps_lidos'], 15.1)

    def test_resumo_p90_com_poucos_frames_e_sem_frames(self):
        r = {'processados': 3, 'pegos': 3, 'lidos': 3, 'descartados': 0, 'sobrou': 0, 'duracao_s': 1.0,
             'atrasos': [.1, .2, 5.0], 'parada': 'x'}
        self.assertLess(ao_vivo.resumo(r, 15, 0.0)['atraso_p90_s'], 5.0)  # p90 interpolado, não o máximo
        vazio = dict(r, processados=0, pegos=0, atrasos=[])
        self.assertIsNone(ao_vivo.resumo(vazio, 15, 0.0)['atraso_mediana_s'])

    def test_nada_pesado_importado_dentro_do_laco(self):
        # importar o classificador de times compila numba (~9,5 s no Mac): no meio da transmissão
        # isso congelava a tela; tem que acontecer antes de abrir a fonte
        import ast
        import inspect
        import textwrap
        for fn in (ao_vivo.Analisador.__call__, ao_vivo.Analisador._ajustar, ao_vivo.processar,
                   ao_vivo.sem_duplicadas):
            arvore = ast.parse(textwrap.dedent(inspect.getsource(fn)))
            imports = [n for n in ast.walk(arvore) if isinstance(n, (ast.Import, ast.ImportFrom))]
            self.assertEqual(imports, [], fn.__qualname__)
        self.assertIn('TeamClassifierColor', inspect.getsource(ao_vivo.Analisador.__init__))


def _optical_boxes_antigo(previous, current, boxes):
    """Cópia da versão original de tracking_v2.optical_boxes (até o b4251de), a referência da equivalência."""
    result = []
    for box in boxes:
        x1, y1, x2, y2 = np.asarray(box[:4], int); w = x2 - x1; h = y2 - y1
        mask = np.zeros(previous.shape, np.uint8)
        a, b = max(0, int(x1 + .15 * w)), min(previous.shape[1], int(x2 - .15 * w))
        c, d = max(0, int(y1 + .08 * h)), min(previous.shape[0], int(y1 + .70 * h))
        mask[c:d, a:b] = 255
        points = cv2.goodFeaturesToTrack(previous, 40, .015, 4, mask=mask)
        output = None
        if points is not None and len(points) >= 5:
            moved, status, _ = cv2.calcOpticalFlowPyrLK(previous, current, points, None, winSize=(21, 21), maxLevel=3)
            back, back_status, _ = cv2.calcOpticalFlowPyrLK(current, previous, moved, None, winSize=(21, 21), maxLevel=3)
            good = (status.ravel() == 1) & (back_status.ravel() == 1) & (np.linalg.norm(back - points, axis=2).ravel() < 1.5)
            if good.sum() >= 5:
                delta = (moved - points)[good, 0]; shift = np.median(delta, axis=0)
                residual = np.linalg.norm(delta - shift, axis=1)
                if np.median(residual) < max(7, .08 * h) and np.linalg.norm(shift) < max(80, .7 * h):
                    output = {'bbox': (np.asarray(box[:4]) + np.tile(shift, 2)).tolist(), 'points': int(good.sum()),
                              'spread_px': float(np.median(residual))}
        result.append(output)
    return result


class FluxoOpticoTests(unittest.TestCase):
    """optical_boxes rápido (cantos só no recorte da caixa, um Lucas-Kanade para todas as caixas)
    tem de dar exatamente o mesmo resultado da versão original."""

    TRECHOS = ['Paulista_E2_DRIBLE_CERTO_IFC_vs_UNIMED_COHAB_130s', 'Paulista_Final_Jogo_00h25_BRANCO_vs_AZUL_115s']

    def _pares(self, trecho, n=12, passo=7):
        video = ROOT / 'videos/paulista/trechos' / f'{trecho}.mp4'
        cache = ROOT / 'outputs/task4' / trecho / 'cache/detections.jsonl'
        if not video.is_file() or not cache.is_file():
            self.skipTest(f'sem {trecho} nesta máquina')
        dets = [json.loads(l)['detections'] for l in cache.read_text().splitlines()]
        cap = cv2.VideoCapture(str(video))
        cinzas = [cv2.cvtColor(cap.read()[1], cv2.COLOR_BGR2GRAY) for _ in range(n * passo + 1)]
        return [(cinzas[k - 1], cinzas[k], dets[k - 1]) for k in range(1, n * passo + 1, passo)]

    def test_igual_a_versao_original_em_frames_reais(self):
        from tracking_v2 import optical_boxes
        caixas = 0
        for trecho in self.TRECHOS:
            for anterior, atual, ds in self._pares(trecho):
                self.assertEqual(optical_boxes(anterior, atual, ds), _optical_boxes_antigo(anterior, atual, ds))
                caixas += len(ds)
        self.assertGreater(caixas, 100)

    def test_caixas_na_borda_e_degeneradas(self):
        from tracking_v2 import optical_boxes
        anterior, atual, _ = self._pares(self.TRECHOS[0], n=1)[0]
        h, w = anterior.shape
        ds = [[-20, -10, 40, 90, .9, 3], [w - 30, h - 50, w + 20, h + 10, .9, 3], [10, 10, 10, 10, .9, 3],
              [100, 100, 101, 400, .9, 3], [300, 200, 380, 420, .9, 3]]
        self.assertEqual(optical_boxes(anterior, atual, ds), _optical_boxes_antigo(anterior, atual, ds))
        self.assertEqual(optical_boxes(anterior, atual, []), [])

    def test_um_lucas_kanade_de_ida_e_um_de_volta_por_par_de_frames(self):
        import tracking_v2
        anterior, atual, ds = self._pares(self.TRECHOS[0], n=1)[0]
        chamadas = []
        original = cv2.calcOpticalFlowPyrLK

        def contar(*a, **k):
            chamadas.append(1)
            return original(*a, **k)
        cv2.calcOpticalFlowPyrLK = contar
        try:
            tracking_v2.optical_boxes(anterior, atual, ds)
        finally:
            cv2.calcOpticalFlowPyrLK = original
        self.assertGreater(len(ds), 3)
        self.assertEqual(len(chamadas), 2)


class DiagnosticoOpenCVTests(unittest.TestCase):
    """Com mais de um pacote do OpenCV, o diagnóstico mostra o cv2 que o Python carrega e avisa."""

    def test_um_pacote(self):
        estado, texto = diagnostico_pc.opencv_resumo([('opencv-python', '4.10.0.84')], '4.10.0')
        self.assertEqual(estado, 'ok')
        self.assertIn('4.10.0', texto)

    def test_varios_pacotes_avisa_e_mostra_o_carregado(self):
        estado, texto = diagnostico_pc.opencv_resumo(
            [('opencv-python', '4.10.0.84'), ('opencv-contrib-python', '5.0.0.93')], '5.0.0')
        self.assertEqual(estado, 'aviso')
        self.assertIn('carrega o cv2 5.0.0', texto)
        self.assertIn('opencv-python 4.10.0.84', texto)
        self.assertIn('opencv-contrib-python 5.0.0.93', texto)

    def test_nenhum(self):
        self.assertEqual(diagnostico_pc.opencv_resumo([], None)[0], 'falha')


class RastreadorAoVivoTests(unittest.TestCase):
    """O ao vivo avança o tempo do RecoveryTracker pelos frames que não analisou (skip) e leva as
    atletas pelo fluxo óptico (observe_flow) usando a mesma conta do update, sem mexer no estado
    por fora. O rastreamento em arquivo tem de continuar idêntico ao congelado."""

    def _tracker(self):
        import game_config
        game_config.activate(game_config.load(str(HERE.parent / 'configs/paulista_e2.json')))
        from recovery_tracking import RecoveryTracker
        tr = RecoveryTracker(smooth=True, max_per_team={'white': 3, 'black': 3})

        def item(x, y, k=0):
            return {'bbox': np.array([100. + k, 200., 160. + k, 400.], np.float32), 'confidence': .95, 'index': k,
                    'foot': np.array([130. + k, 400.], np.float32), 'world': np.array([x + .05, y + .02], np.float32),
                    'association_world': np.array([x, y], np.float32), 'appearance': np.ones(48, np.float32) / 48,
                    'team': 'white', 'overlap': False}
        tr.update([item(5., 5.)])
        tr.update([item(5.2, 5.1)])
        return tr, item

    def test_skip_avanca_o_tempo_sem_zerar_velocidade(self):
        tr, _ = self._tracker()
        s = tr.states[0]
        v, quadro = s.velocity.copy(), tr.frame
        tr.skip(3)
        self.assertEqual(s.missed, 3)
        self.assertEqual(tr.frame, quadro + 3)
        np.testing.assert_array_equal(s.velocity, v)
        tr.skip(0)
        self.assertEqual(s.missed, 3)

    def test_update_guarda_o_mundo_bruto(self):
        tr, _ = self._tracker()
        np.testing.assert_allclose(tr.states[0].raw_world, [5.25, 5.12], atol=1e-6)

    def test_observe_flow_usa_a_conta_do_update_e_nao_toca_na_aparencia(self):
        import copy
        tr, item = self._tracker()
        s = tr.states[0]
        tr.skip(1)
        gemeo = copy.deepcopy(tr)
        hist, galeria, observado, time_ = s.histogram.copy(), list(s.descriptor_gallery), s.observed, s.team
        ponto, mundo = np.array([5.4, 5.2], np.float32), np.array([5.45, 5.22], np.float32)
        caixa = np.array([110, 200, 170, 400], np.float32)
        tr.observe_flow(s, ponto, mundo, caixa)
        # o mesmo estado, atualizado pelo update com uma detecção no mesmo lugar
        d = item(5.4, 5.2)
        d['world'], d['bbox'] = mundo, caixa
        gemeo.states[0].missed -= 1  # o update soma 1 ao missed antes de casar
        gemeo.update([d])
        g = gemeo.states[0]
        for campo in ('position', 'velocity', 'display', 'filter_mean', 'filter_covariance', 'bbox', 'raw_world'):
            np.testing.assert_allclose(getattr(s, campo), getattr(g, campo), rtol=1e-6, err_msg=campo)
        self.assertEqual(s.missed, 0)
        np.testing.assert_array_equal(s.histogram, hist)
        self.assertEqual((s.descriptor_gallery, s.observed, s.team), (galeria, observado, time_))

    def test_observe_flow_limita_a_velocidade(self):
        tr, _ = self._tracker()
        s = tr.states[0]
        tr.skip(1)
        tr.observe_flow(s, s.position + np.array([5., 0], np.float32), s.raw_world + np.array([5., 0], np.float32), s.bbox)
        self.assertLessEqual(np.linalg.norm(s.velocity), 9 + 1e-6)

    def test_ao_vivo_completo_nao_mexe_no_estado_por_fora(self):
        texto = (ROOT / 'scripts/ao_vivo_completo.py').read_text(encoding='utf-8')
        for proibido in ('.missed +=', '.missed=', 's.velocity =', 's.filter_mean', 's.display =', 'mundo_bruto'):
            self.assertNotIn(proibido, texto)
        self.assertIn('tracker.skip(', texto)
        self.assertIn('tracker.observe_flow(', texto)

    def test_rastreamento_em_arquivo_continua_identico_ao_congelado(self):
        trecho = 'Paulista_E2_DRIBLE_CERTO_IFC_vs_UNIMED_COHAB_130s'
        pasta = ROOT / 'outputs/task4' / trecho / 'tracking_v2_r2pose'
        if not (pasta / 'features.jsonl').exists() or not (pasta / 'frozen.jsonl').exists():
            self.skipTest('sem as features do trecho nesta máquina')
        nome = 'regressao_teste'
        try:
            r = subprocess.run([sys.executable, str(HERE.parent / 'run_game.py'), '--config', str(HERE.parent / 'configs/paulista_e2.json'),
                                '--video', str(ROOT / 'videos/paulista/trechos' / f'{trecho}.mp4'), '--team-model', 'pose',
                                '--team-min-confidence', '0.05', '--variant', 'r2pose',
                                '--params', str(HERE / 'r2_params/frozen.json'), 'track', '--name', nome],
                               capture_output=True, text=True, cwd=ROOT)
            self.assertEqual(r.returncode, 0, r.stderr[-1500:])
            self.assertEqual((pasta / f'{nome}.jsonl').read_bytes(), (pasta / 'frozen.jsonl').read_bytes())
        finally:
            (pasta / f'{nome}.jsonl').unlink(missing_ok=True)


class AoVivoCompletoTests(unittest.TestCase):
    """Tela do ao vivo completo: marcações interpoladas entre duas análises e a fila dos frames."""

    def _linha(self, f, jogadores, valido=True):
        return {'frame': f, 'valid': valido, 'reason': 'registered', 'camera_to_world': [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
                'players': jogadores}

    def _j(self, tid, x):  # caixa de 60 px, como uma atleta; anda menos que a largura entre duas análises
        return {'id': tid, 'bbox': [x, 0, x + 60, 120], 'foot_px': [x + 30, 120], 'world': [x / 10, 1.], 'team': 'white'}

    def test_interpolar_leva_o_mesmo_id_pelo_meio_do_caminho(self):
        a = self._linha(10, [self._j(1, 0)])
        b = self._linha(14, [self._j(1, 40)])
        m = ao_vivo_completo.interpolar(a, b, 11)
        self.assertEqual(m['frame'], 11)
        self.assertEqual(m['players'][0]['bbox'], [10., 0., 70., 120.])
        self.assertEqual(m['players'][0]['world'], [1., 1.])
        self.assertIs(ao_vivo_completo.interpolar(None, b, 11), b)
        self.assertIs(ao_vivo_completo.interpolar(a, b, 14), b)

    def test_interpolar_quem_so_aparece_numa_entra_na_metade_mais_proxima(self):
        a = self._linha(10, [self._j(1, 0), self._j(2, 100)])
        b = self._linha(14, [self._j(1, 40), self._j(3, 200), self._j(None, 300)])
        cedo = {p['id'] for p in ao_vivo_completo.interpolar(a, b, 11)['players']}
        tarde = {p['id'] for p in ao_vivo_completo.interpolar(a, b, 13)['players']}
        self.assertEqual(cedo, {1, 2})
        self.assertEqual(tarde, {1, 3, None})

    def test_interpolar_com_camera_sem_registro_usa_a_linha_mais_proxima(self):
        a = self._linha(10, [self._j(1, 0)], valido=False)
        b = self._linha(14, [self._j(1, 40)])
        self.assertFalse(ao_vivo_completo.interpolar(a, b, 11)['valid'])
        self.assertTrue(ao_vivo_completo.interpolar(a, b, 13)['valid'])

    def test_entrada_guarda_por_um_tempo_e_entrega_em_ordem(self):
        e = ao_vivo_completo.Entrada(limite=3)
        for i in range(5):
            e.por(i, f'im{i}', float(i))
        self.assertEqual(e.perdidos, 2)                      # 0 e 1 saíram sem ser exibidos
        self.assertEqual(e.entre(1, 4), {2: 'im2', 3: 'im3'})  # sem tirar
        self.assertEqual([k for k, *_ in e.ate(3)], [2, 3])
        self.assertEqual([k for k, *_ in e.ate(10)], [4])
        self.assertEqual(e.ultimo.pegar(.1)[0], 4)


def _completo_sem_modelos(fps, fluxo=True, flow_weight=.5):
    """Completo com detector, pose, times e registro falsos; rastreador, _propagar e optical_boxes reais."""
    import types
    import game_config
    game_config.activate(game_config.load(str(HERE.parent / 'configs/paulista_e2.json')))
    from recovery_tracking import RecoveryTracker
    from tracking import deduplicate
    from tracking_v2 import box_iou, optical_boxes
    from geometry import project
    from broadcast_replay import serial
    c = ao_vivo_completo.Completo.__new__(ao_vivo_completo.Completo)
    caixas = {}
    c.cron, c.ids, c.gc, c.G = demo_ao_vivo.Cronometro(), {0}, game_config, np.diag([.01, .01, 1.])
    c.detector = types.SimpleNamespace(detect=lambda im: caixas[id(im)])
    c.args = types.SimpleNamespace(registro_a_cada=1, registro_paralelo=False, fluxo_intermediario=fluxo)
    c.registro, c.n_analise, c.n_fluxo, c.params = None, 0, 0, {'flow_weight': flow_weight}
    c.tracker = RecoveryTracker(smooth=True, max_per_team=3, flow_weight=flow_weight)
    c.anterior = c.h_ant = c.entrada = None
    c.n_intermediarios = c.n_propagadas = 0
    c.project, c.linhas, c.medidor, c.fps_fonte = project, [], {'t': 0., 'n': 0, 'fps': 0.}, fps
    c.box_iou, c.optical_boxes, c.deduplicate, c.serial = box_iou, optical_boxes, deduplicate, serial
    c.descriptor, c.neural = (lambda im, d: np.ones(4, np.float32)), False
    c._referencia = lambda i, im, ds: None
    c._registrar = lambda im, ds: (np.eye(3), {'valid': True, 'reason': 'ok'})
    c._poses = lambda im, ds: [None] * len(ds)
    c._times = lambda i, im, ds, ps, itens, h: None

    def item(im, d, p, h, j, m):
        x1, y1, x2, y2 = d[:4]
        w = project([[(x1 + x2) / 2, y2]], h)[0].astype(float)
        return {'bbox': np.array(d[:4], float), 'confidence': d[4], 'index': j, 'foot': np.array([(x1 + x2) / 2, y2], float),
                'world': w, 'source': 'pose', 'association_world': w.copy(), 'appearance': np.ones(48, np.float32) / 48,
                'team': 'white', 'projectable': True}
    c.item = item
    return c, caixas


class PropagacaoTests(unittest.TestCase):
    """A propagação por fluxo nunca põe o número de uma atleta em outra, e o relógio do rastreador
    anda 15 passos por segundo qualquer que seja o fps da fonte."""

    def _cruzar(self, vel, dy, fluxo, d=5, n=120):
        rng = np.random.default_rng(0)
        fundo = rng.integers(60, 120, (720, 1280), dtype=np.uint8)
        textura = [rng.integers(0, 255, (200, 60), dtype=np.uint8) for _ in range(2)]
        c, caixas = _completo_sem_modelos(30, fluxo=fluxo)

        class Guardados:
            frames = {}

            def entre(self, a, i):
                return {k: v for k, v in self.frames.items() if a < k < i}
        c.entrada = Guardados()
        x0, ys = [300, 700], [450, 450 + dy]
        for k in range(n):
            im = fundo.copy()
            cx = []
            for p in range(2):
                x = int(x0[p] + vel[p] * k)
                im[ys[p] - 200:ys[p], x - 30:x + 30] = textura[p]
                cx.append([float(x - 30), float(ys[p] - 200), float(x + 30), float(ys[p]), .9, 0])
            im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
            c.entrada.frames[k] = im
            caixas[id(im)] = cx
        erradas = 0
        for k in range(0, n, d):
            for j in c.analisar(k, c.entrada.frames[k])['players']:
                if j['id'] is None:
                    continue
                esperado = x0[0] + vel[0] * k if j['id'] == 1 else x0[1] + vel[1] * k
                erradas += abs(j['bbox'][0] + 30 - esperado) > 25
        return erradas, c

    def test_cruzamento_nao_troca_ids_com_propagacao(self):
        for vel, dy in (([4, -4], 10), ([3, -5], 0), ([5, -3], 40), ([4, -4], 20)):
            sem, _ = self._cruzar(vel, dy, fluxo=False)
            com, c = self._cruzar(vel, dy, fluxo=True)
            self.assertEqual(sem, 0, (vel, dy))
            self.assertEqual(com, 0, (vel, dy))

    def test_propagacao_continua_agindo_longe_de_cruzamento(self):
        _, c = self._cruzar([4, -4], 120, fluxo=True)
        self.assertGreater(c.n_propagadas, 20)

    def test_relogio_do_rastreador_em_varios_fps(self):
        for fps in (20, 25, 30, 60):
            for d in (1, 3, 5, 9, 13):
                if d * 15 / fps < 1:  # análise acima de 15 fps: o update sempre anda 1 passo (limite conhecido)
                    continue
                c, caixas = _completo_sem_modelos(fps, fluxo=False)
                im = np.zeros((720, 1280, 3), np.uint8)
                caixas[id(im)] = [[100., 100., 160., 300., .9, 0]]
                for i in range(0, 300 + 1, d):
                    c.analisar(i, im)
                esperado = 300 // d * d * 15 / fps + 1  # passos desde o 1º frame, mais o update do 1º
                self.assertLessEqual(abs(c.tracker.frame - esperado), 1, (fps, d, c.tracker.frame, esperado))


class TelaAoVivoCompletoTests(unittest.TestCase):
    """Laço da tela do ao vivo completo com um analisador falso: qualquer parada entrega relatório,
    a abertura lenta da fonte não vira 'fonte parada', a tela não acumula atraso e as contagens batem."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.tmp.name)
        cls.video = cls.dir / 'fonte.mp4'
        w = cv2.VideoWriter(str(cls.video), cv2.VideoWriter_fourcc(*'mp4v'), 30, (320, 240))
        for k in range(150):
            w.write(np.full((240, 320, 3), k % 255, np.uint8))
        w.release()

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def _rodar(self, modo, extra=(), abrir_lento=0.):
        import contextlib
        import io
        from concurrent.futures import ThreadPoolExecutor

        class Falso:
            def __init__(self, args, cron, fps_fonte=None):
                modo['args'] = args
                self.linhas, self.entrada, self.fps_fonte, self.exibidos = [], None, 30, []
                self.pool, self.clf, self.medidor = ThreadPoolExecutor(1), True, {'fps': 0.}
                self.n_fluxo = self.n_intermediarios = self.n_propagadas = 0
                self.meia_precisao, self.params = False, {}

            def aquecer(self):
                pass

            def analisar(self, i, im):
                time.sleep(modo.get('analise', .1))
                linha = {'frame': i, 'valid': True, 'reason': 'ok', 'camera_to_world': np.eye(3).tolist(), 'items': [],
                         'players': [{'id': 1, 'detection_index': 0, 'bbox': [i, 0, i + 10, 20], 'foot_px': [i, 20],
                                      'world': [i / 10, 1.], 'team': 'white', 'projectable': True}]}
                self.linhas.append(linha)
                return linha

            def desenhar(self, im, linha, fps_tela):
                time.sleep(modo.get('desenho', 0))
                if modo.get('erro_desenho') and len(self.exibidos) >= modo['erro_desenho']:
                    raise KeyError('foot_px')
                self.exibidos.append(any(linha is l for l in self.linhas))
                return im
        original, abrir = ao_vivo_completo.Completo, ao_vivo_completo.abrir

        def abrir_devagar(fonte, formato):
            time.sleep(abrir_lento)
            return abrir(fonte, formato)
        ao_vivo_completo.Completo, ao_vivo_completo.abrir = Falso, abrir_devagar
        saida = self.dir / f'saida{time.perf_counter_ns()}'
        argv = sys.argv
        sys.argv = ['x', str(self.video), '--config', 'c.json', '--sem-janela', '--gravar', str(saida / 'v.mp4'),
                    '--saida', str(saida), *extra]
        buf, falso = io.StringIO(), {}
        try:
            with contextlib.redirect_stdout(buf):
                ao_vivo_completo.main()
        finally:
            sys.argv = argv
            ao_vivo_completo.Completo, ao_vivo_completo.abrir = original, abrir
        tempos = json.loads((saida / 'tempos.json').read_text(encoding='utf-8'))
        return buf.getvalue(), tempos, saida

    def test_erro_na_tela_entrega_relatorio_e_rastreamento(self):
        out, tempos, saida = self._rodar({'erro_desenho': 5})
        self.assertIn("erro na tela: KeyError: 'foot_px'", tempos['resumo']['parada'])  # o erro plantado, não outro
        self.assertTrue((saida / 'ao_vivo.jsonl').exists())

    def test_fonte_que_demora_a_abrir_nao_vira_fonte_parada(self):
        out, tempos, _ = self._rodar({}, ['--timeout', '1'], abrir_lento=2.)
        self.assertNotIn('sem mandar frame', tempos['resumo']['parada'])
        self.assertGreater(tempos['resumo']['analisados'], 5)

    def test_tela_lenta_nao_acumula_atraso(self):
        # sem a segunda passada, que acrescenta a própria espera ao atraso (--preencher)
        out, tempos, _ = self._rodar({'desenho': .15, 'analise': .12}, ['--preencher', '0'])
        self.assertLess(tempos['resumo']['atraso_p90_s'], 1.)
        _, tempos, _ = self._rodar({'desenho': .15, 'analise': .12}, ['--preencher', '1'])
        self.assertLess(tempos['resumo']['atraso_p90_s'], 1. + 1.)

    def test_conta_interpoladas_pelo_que_foi_exibido(self):
        out, tempos, _ = self._rodar({}, ['--segundos', '3'])
        r = tempos['resumo']
        self.assertEqual(r['exibidos'], r['exibidos_analisados'] + r['exibidos_interpolados'])
        self.assertLessEqual(r['exibidos_analisados'], r['analisados'])

    def test_propagacao_por_fluxo_desligada_por_padrao(self):
        # 20 rodadas alternadas no PC (E2 e Final): sem ganho de identidade e ~0,5 fps mais lento
        padrao, ligado = {'analise': .02}, {'analise': .02}
        self._rodar(padrao, ['--segundos', '1'])
        self._rodar(ligado, ['--segundos', '1', '--fluxo-intermediario'])
        self.assertFalse(padrao['args'].fluxo_intermediario)
        self.assertTrue(ligado['args'].fluxo_intermediario)

    def test_interpolar_nao_desliza_entre_caixas_distantes(self):
        j = lambda tid, x: {'id': tid, 'bbox': [x, 0, x + 10, 20], 'foot_px': [x + 5, 20], 'world': [x / 10, 1.], 'team': 'white'}  # noqa: E731
        a = {'frame': 10, 'valid': True, 'reason': 'ok', 'camera_to_world': None, 'players': [j(1, 0)]}
        b = {'frame': 14, 'valid': True, 'reason': 'ok', 'camera_to_world': None, 'players': [j(1, 300)]}
        self.assertEqual(ao_vivo_completo.interpolar(a, b, 11)['players'][0]['bbox'], [0, 0, 10, 20])
        self.assertEqual(ao_vivo_completo.interpolar(a, b, 13)['players'][0]['bbox'], [300, 0, 310, 20])


class RunGameWindowsTests(unittest.TestCase):
    """No Windows, criar link simbólico exige privilégio (WinError 1314): a pasta da variante
    reaproveita os embeddings por link físico, ou por cópia se nem isso der."""

    def _dest(self, falha_symlink, falha_link=False):
        import types
        import run_game
        from unittest import mock
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            (out / 'tracking_v2').mkdir()
            (out / 'tracking_v2/reid_embeddings_x1.jsonl').write_text('{"frame": 0}\n')
            pipeline = types.SimpleNamespace(OUT=out)
            args = types.SimpleNamespace(variant='r2pose')
            erro = OSError(1314, 'O cliente não tem o privilégio necessário')
            with mock.patch.object(Path, 'symlink_to', side_effect=erro if falha_symlink else None, autospec=True) as sl, \
                    mock.patch('os.link', side_effect=OSError('sem link físico') if falha_link else os.link):
                if not falha_symlink:
                    sl.side_effect = lambda self, alvo: os.symlink(alvo, self)
                pasta = run_game.dest(pipeline, args)
            alvo = pasta / 'reid_embeddings_x1.jsonl'
            return alvo.read_text(), alvo.is_symlink()

    def test_sem_privilegio_de_symlink_usa_link_fisico(self):
        self.assertEqual(self._dest(falha_symlink=True), ('{"frame": 0}\n', False))

    def test_sem_link_fisico_copia(self):
        self.assertEqual(self._dest(falha_symlink=True, falha_link=True), ('{"frame": 0}\n', False))

    def test_com_privilegio_continua_symlink(self):
        with tempfile.TemporaryDirectory() as d:  # usuário do Windows sem o privilégio: não dá para exercitar aqui
            try:
                os.symlink(Path(d) / 'a', Path(d) / 'b')
            except OSError as e:
                self.skipTest(f'o sistema não deixa criar link simbólico: {e}')
        self.assertEqual(self._dest(falha_symlink=False), ('{"frame": 0}\n', True))

    def test_rastreamento_grava_fim_de_linha_igual_em_toda_maquina(self):
        # no Windows o write_text sem newline grava \r\n: o arquivo saía diferente do Mac (e do congelado)
        import ast
        arvore = ast.parse((HERE.parent / 'tracking_v2.py').read_text(encoding='utf-8'))
        chamadas = [n for n in ast.walk(arvore) if isinstance(n, ast.Call) and getattr(n.func, 'attr', '') == 'write_text']
        self.assertGreaterEqual(len(chamadas), 3)
        for c in chamadas:
            self.assertIn('newline', {k.arg for k in c.keywords}, ast.unparse(c)[:80])


class PreenchedorTests(unittest.TestCase):
    """A segunda passada em janela (Preenchedor) é a rodada 4 congelada (offline_refine.fill):
    com a janela cobrindo as lacunas, dá o mesmo resultado do trecho inteiro, frame a frame."""

    def _rodar(self, trecho, espera):
        import copy
        import r4_eval
        import offline_refine
        if not (ROOT / 'outputs/task4' / trecho / 'tracking_v2_r2pose/features.jsonl').exists():
            self.skipTest(f'sem as features de {trecho} nesta máquina')
        clip = r4_eval.load(trecho)
        params = json.loads((HERE / 'r4_frozen.json').read_text())['parameters']['fill']
        offline = offline_refine.fill(clip['rows'], clip['features'], **params)
        pre = ao_vivo_completo.Preenchedor(espera, 15, params)
        saida = []
        for r, f in zip(clip['rows'], clip['features']):
            linha = copy.deepcopy(r)
            linha['items'] = f['items']
            saida += pre.entrar(linha)
        saida += pre.terminar()

        def chave(p):
            return (-1 if p['id'] is None else p['id'], p['detection_index'], bool(p.get('interpolated')), round(p['bbox'][0], 3))
        self.assertEqual([l['frame'] for l in saida], [r['frame'] for r in offline])
        return sum(sorted(map(chave, a['players'])) == sorted(map(chave, b['players'])) for a, b in zip(saida, offline)), len(offline)

    def _pares_errados(self, trecho, espera):
        import copy
        import r4_eval
        import offline_refine
        if not (ROOT / 'outputs/task4' / trecho / 'tracking_v2_r2pose/features.jsonl').exists():
            self.skipTest(f'sem as features de {trecho} nesta máquina')
        clip = r4_eval.load(trecho)
        params = json.loads((HERE / 'r4_frozen.json').read_text())['parameters']['fill']
        offline = offline_refine.fill(clip['rows'], clip['features'], **params)
        pre, saida = ao_vivo_completo.Preenchedor(espera, 15, params), []
        for r, f in zip(clip['rows'], clip['features']):
            linha = copy.deepcopy(r)
            linha['items'] = f['items']
            saida += pre.entrar(linha)
        saida += pre.terminar()

        def pares(linha):
            return {(p['id'], p['detection_index']) for p in linha['players']
                    if p['id'] is not None and p['detection_index'] >= 0}
        return sum(len(pares(a) - pares(b)) for a, b in zip(saida, offline))

    def test_pares_id_deteccao_errados_pela_espera(self):
        # docstring do Preenchedor: 1 par errado na Final com 0,5 e 1 s; nenhum com 2 e 3 s; nenhum no E2
        final, e2 = 'Paulista_Final_Jogo_00h25_BRANCO_vs_AZUL_115s', 'Paulista_E2_DRIBLE_CERTO_IFC_vs_UNIMED_COHAB_130s'
        self.assertLessEqual(self._pares_errados(final, 15), 1)
        self.assertEqual(self._pares_errados(final, 30), 0)
        self.assertEqual(self._pares_errados(final, 45), 0)
        self.assertEqual(self._pares_errados(e2, 15), 0)

    def test_rodada_4_nao_repete_id_na_mesma_linha(self):
        import r4_eval
        import offline_refine
        from collections import Counter
        trecho = 'Paulista_E2_DRIBLE_CERTO_IFC_vs_UNIMED_COHAB_130s'
        if not (ROOT / 'outputs/task4' / trecho / 'tracking_v2_r2pose/features.jsonl').exists():
            self.skipTest(f'sem as features de {trecho} nesta máquina')
        clip = r4_eval.load(trecho)
        params = json.loads((HERE / 'r4_frozen.json').read_text())['parameters']['fill']
        repetidas = [r['frame'] for r in offline_refine.fill(clip['rows'], clip['features'], **params)
                     if any(n > 1 for n in Counter(p['id'] for p in r['players'] if p['id'] is not None).values())]
        self.assertEqual(repetidas, [])  # antes da correção: 356 linhas

    def test_janela_de_3s_igual_a_rodada_4_em_arquivo(self):
        # partindo das jogadoras já preenchidas, a janela preenchia por cima de si mesma: 854/900
        iguais, total = self._rodar('Paulista_E2_DRIBLE_CERTO_IFC_vs_UNIMED_COHAB_130s', 45)
        self.assertEqual(iguais, total)

    def test_janela_de_1s_so_perde_lacuna_que_fecha_depois(self):
        iguais, total = self._rodar('Paulista_E2_DRIBLE_CERTO_IFC_vs_UNIMED_COHAB_130s', 15)
        self.assertGreaterEqual(iguais, total - 3)

    def test_sem_espera_nao_mexe(self):
        pre = ao_vivo_completo.Preenchedor(0, 15, {'max_gap': 15})
        linhas = [{'frame': k, 'valid': True, 'items': [], 'players': [{'id': 1, 'detection_index': 0, 'bbox': [0, 0, 1, 1]}]}
                  for k in (0, 5)]
        antes = [list(l['players']) for l in linhas]
        saida = pre.entrar(linhas[0]) + pre.entrar(linhas[1]) + pre.terminar()
        self.assertEqual([l['players'] for l in saida], antes)

    def test_tela_nao_desenha_duas_vezes_a_mesma_atleta(self):
        estimada = {'id': 4, 'bbox': [100, 100, 160, 300], 'interpolated': True}
        cobre = {'id': None, 'bbox': [105, 102, 165, 302]}
        longe = {'id': None, 'bbox': [500, 100, 560, 300]}
        vista = {'id': 2, 'bbox': [102, 101, 162, 301]}
        linha = {'frame': 7, 'players': [estimada, cobre, longe, vista]}
        tela = ao_vivo_completo.sem_duplicata_na_tela(linha)
        self.assertEqual(tela['players'], [estimada, longe, vista])
        self.assertEqual(linha['players'], [estimada, cobre, longe, vista])  # o rastreamento gravado não muda
        sem_estimada = {'frame': 8, 'players': [cobre, longe]}
        self.assertIs(ao_vivo_completo.sem_duplicata_na_tela(sem_estimada), sem_estimada)


class SegundaPassadaRevisaoTests(unittest.TestCase):
    """Ajustes da revisão da segunda passada (4d464f9): conjunto de detecções igual ao da receita,
    --preencher 0 sem nada da passada, falha do fill sem derrubar a tela, fechamento em toda parada,
    campos do relatório, margem de quadra só no ao vivo."""

    def _espiar(self):
        original, registro = ao_vivo_completo.Preenchedor, {'criados': [], 'terminar': 0, 'entraram': 0}

        class Espia(original):
            def __init__(self, *a, **k):
                super().__init__(*a, **k)
                registro['criados'].append(self)

            def entrar(self, linha):
                registro['entraram'] += 1
                return super().entrar(linha)

            def terminar(self):
                registro['terminar'] += 1
                return super().terminar()
        ao_vivo_completo.Preenchedor = Espia
        self.addCleanup(setattr, ao_vivo_completo, 'Preenchedor', original)
        return registro

    def _tela(self):
        tela = TelaAoVivoCompletoTests()
        TelaAoVivoCompletoTests.setUpClass()
        self.addCleanup(TelaAoVivoCompletoTests.tearDownClass)
        return tela

    def test_itens_da_passada_sao_os_da_receita_antes_do_corte_do_rastreador(self):
        c, caixas = _completo_sem_modelos(30, fluxo=False)
        im = np.zeros((720, 1280, 3), np.uint8)
        caixas[id(im)] = [[270., 250., 330., 450., .9, 0], [670., 250., 730., 450., .27, 0], [470., 250., 530., 450., .2, 0]]
        c.args.preencher = 1.
        linha = c.analisar(0, im)
        self.assertEqual(sorted(p['index'] for p in linha['items']), [0, 1])  # >= 0,25 entra; 0,2 não
        self.assertEqual(len(linha['players']), 1)  # o rastreador continua cortando em 0,3
        self.assertEqual(json.loads(json.dumps(linha['items'])), linha['items'])  # serializável como o features.jsonl
        c.args.preencher = 0.
        self.assertNotIn('items', c.analisar(2, im))  # sem a passada a linha sai como antes dela existir

    def test_sem_passada_nao_le_receita_nem_cria_preenchedor(self):
        registro = self._espiar()
        _, tempos, _ = self._tela()._rodar({'analise': .02}, ['--segundos', '1', '--preencher', '0',
                                                              '--params-preencher', 'nao/existe.json'])
        r = tempos['resumo']
        self.assertEqual(registro['criados'], [])
        self.assertEqual((r['deteccoes_religadas'], r['posicoes_estimadas'], r['frames_passada']), (0, 0, 0))
        self.assertIsNone(r['falha_segunda_passada'])

    def test_relatorio_com_nomes_novos(self):
        _, tempos, _ = self._tela()._rodar({'analise': .02}, ['--segundos', '1'])
        r = tempos['resumo']
        for chave in ('deteccoes_religadas', 'posicoes_estimadas', 'frames_passada', 'frames_6_ids_antes',
                      'frames_6_ids_depois', 'falha_segunda_passada'):
            self.assertIn(chave, r)
        for velha in ('lacunas_religadas', 'lacunas_estimadas'):
            self.assertNotIn(velha, r)
        self.assertIn('fechar lacunas', ao_vivo_completo.TELA)
        self.assertIn('fechar lacunas', tempos['fases_s'])

    def test_toda_parada_fecha_a_janela(self):
        tela = self._tela()
        for modo, extra in (({'analise': .02}, ['--segundos', '1.5']), ({'analise': .02, 'erro_desenho': 8}, [])):
            registro = self._espiar()
            _, tempos, _ = tela._rodar(modo, extra)
            pre, = registro['criados']
            self.assertGreaterEqual(registro['terminar'], 1, tempos['resumo']['parada'])
            self.assertEqual(registro['entraram'], tempos['resumo']['analisados'], tempos['resumo']['parada'])
            self.assertEqual(pre.soltas, len(pre.linhas), 'sobrou linha esperando na janela')

    def test_falha_do_fill_nao_derruba_e_linhas_saem_cruas(self):
        import contextlib
        import io
        pre = ao_vivo_completo.Preenchedor(2, 15, {'max_gap': 15})

        def quebra(*a, **k):
            raise ValueError('plantada')
        pre.fill = quebra
        linhas = [{'frame': k, 'valid': True, 'items': [], 'players': [{'id': 1, 'detection_index': 0, 'bbox': [k, 0, 1, 1]}]}
                  for k in range(6)]
        antes = [list(l['players']) for l in linhas]
        saida = []
        with contextlib.redirect_stderr(io.StringIO()) as err:
            for l in linhas:
                saida += pre.entrar(l)
            saida += pre.terminar()
        self.assertEqual([l['frame'] for l in saida], list(range(6)))
        self.assertEqual([l['players'] for l in saida], antes)
        self.assertEqual(pre.falha, 'ValueError: plantada')
        self.assertEqual(err.getvalue().count('AVISO'), 1)  # avisa uma vez e desliga

    def test_argumentos_negativos_sao_recusados(self):
        import contextlib
        import io
        for extra in (['--margem-quadra', '-0.1'], ['--preencher', '-1']):
            argv, sys.argv = sys.argv, ['x', 'v.mp4', '--config', 'c.json', *extra]
            try:
                with contextlib.redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit):
                    ao_vivo_completo.main()
            finally:
                sys.argv = argv
            self.assertIn('negativ', err.getvalue())

    def test_margem_de_quadra_so_no_ao_vivo(self):
        import types
        caminho = HERE.parent / 'configs/paulista_e2.json'
        antes = caminho.read_bytes()
        args = types.SimpleNamespace(threads=1, config=str(caminho), confianca_time=.05, margem_quadra=.3,
                                     calibracao='nao/existe.json')
        self.addCleanup(game_config.activate, game_config.DEFAULT)
        import contextlib
        import io
        with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()), \
                self.assertRaises(SystemExit):
            ao_vivo_completo.Completo(args, demo_ao_vivo.Cronometro())  # para na calibração, depois de ativar a config
        self.assertEqual(game_config.active()['court']['margin'], .3)
        self.assertFalse(game_config.in_court([-.45, 5.]))
        self.assertTrue(game_config.in_court([-.25, 5.]))
        self.assertEqual(game_config.load(str(caminho))['court']['margin'], .6)  # a config do jogo não muda
        self.assertEqual(caminho.read_bytes(), antes)


class ReidParaleloTests(unittest.TestCase):
    """Re-ID numa thread junto com a pose e o registro (f74da96): mesmos vetores, nas mesmas
    detecções, e o mesmo rastreamento que o Re-ID depois do filtro, frame a frame."""

    def _cena(self, n=40):
        rng = np.random.default_rng(1)
        fundo = rng.integers(40, 200, (720, 1280, 3), dtype=np.uint8)
        frames, caixas = [], []
        for k in range(n):
            im = fundo.copy()
            cx = []
            for p in range(15):  # mais de 12: dois lotes
                x, y = 60 + 80 * p + 2 * k, 250 + 20 * (p % 3)
                im[y:y + 200, x:x + 60] = rng.integers(0, 255, (200, 60, 3), dtype=np.uint8) if k == 0 else im[y:y + 200, x:x + 60]
                conf = .27 if p == 4 else .9 - .03 * p  # 0,27: fica fora do Re-ID e do rastreador
                cx.append([float(x), float(y), float(x + 60), float(y + 200), conf, 0])
            cx.append([cx[7][0] + 1, cx[7][1] + 1, cx[7][2] + 1, cx[7][3] + 1, .95, 0])  # duplicata mais confiante
            cx.append([3000., 250., 3060., 450., .9, 0])  # fora da quadra: o filtro tira depois do Re-ID
            frames.append(im)
            caixas.append(cx)
        return frames, caixas

    def _rodar(self, paralelo, reid=None):
        import torch
        import cache_reid
        from concurrent.futures import ThreadPoolExecutor
        frames, lista = self._cena()
        c, caixas = _completo_sem_modelos(30, fluxo=False)
        lotes, vistos = [], []

        def rede(lote):  # depende só de cada recorte: média por canal em 4 faixas
            lotes.append(lote.shape[0])
            return torch.cat([lote[:, :, 64 * k:64 * (k + 1)].mean(dim=(2, 3)) for k in range(4)], 1) + .01
        c.torch, c.crop_tensor, c.reid, c.reid_device, c.neural = torch, cache_reid.crop_tensor, reid or rede, 'cpu', True
        c.guard = object()
        c.pool_reid = ThreadPoolExecutor(1) if paralelo else None
        if paralelo:
            self.addCleanup(c.pool_reid.shutdown)
        original = c.tracker.update

        def update(itens):
            vistos.append(sorted((int(p['index']), p['descriptor'].tobytes()) for p in itens))
            return original(itens)
        c.tracker.update = update
        linhas = []
        for k, (im, cx) in enumerate(zip(frames, lista)):
            caixas[id(im)] = cx
            linhas.append(c.analisar(k * 2, im))
        return linhas, vistos, lotes, c

    def test_mesmos_vetores_e_mesmo_rastreamento(self):
        antes, vetores_antes, _, _ = self._rodar(False)
        depois, vetores_depois, lotes, c = self._rodar(True)
        self.assertEqual(vetores_depois, vetores_antes)  # mesmo vetor em cada detecção que chega ao rastreador
        self.assertEqual([l['players'] for l in depois], [l['players'] for l in antes])
        self.assertTrue(any(len(v) >= 12 for v in vetores_antes))  # a cena chega a encher um lote
        self.assertIn('esperar reid', c.cron.t)

    def test_lote_sempre_de_12_tambem_acima_de_12_caixas(self):
        _, _, lotes, _ = self._rodar(True)
        self.assertEqual(set(lotes), {12})
        self.assertEqual(len(lotes), 2 * 40)  # 16 caixas com confiança >= 0,3 por frame: dois lotes
        _, _, lotes, _ = self._rodar(False)
        self.assertEqual(set(lotes), {12})

    def test_falha_do_reid_chega_a_analise(self):
        def quebra(lote):
            raise RuntimeError('reid plantado')
        with self.assertRaisesRegex(RuntimeError, 'reid plantado'):
            self._rodar(True, reid=quebra)


if __name__ == '__main__':
    unittest.main()
