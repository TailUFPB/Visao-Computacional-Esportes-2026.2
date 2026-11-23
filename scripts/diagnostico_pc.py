"""Diagnóstico da máquina para rodar o pipeline: ambiente, bloqueios e velocidade real.

Só usa a biblioteca padrão para a primeira parte, então roda antes de instalar qualquer coisa.
Se torch e os pesos existirem, mede detector, pose e Re-ID em cada dispositivo disponível, com
o dispositivo forçado: o rfdetr escolhe sozinho (cuda > mps > cpu), e sem forçar a medida de
"CPU" sai na GPU sem ninguém perceber.

Uso, na raiz do repositório:
    python scripts/diagnostico_pc.py            # verifica e mede
    python scripts/diagnostico_pc.py --sem-medir
Grava o relatório em diagnostico_pc.txt.
"""
import argparse
import ast
import importlib.metadata as md
import importlib.util
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

# Custo por frame das etapas sem modelo, medido no M4 (features, times, track). É só referência.
RESTO_S_FRAME = 0.152
FRAMES_MEDIDOS = 15
AQUECIMENTO = 3
linhas, bloqueios, avisos = [], [], []


def fontes_do_render(texto):
    """O dicionário FONTS de render_broadcast.py, lido sem importar o módulo (só biblioteca padrão)."""
    for no in ast.parse(texto).body:
        if isinstance(no, ast.Assign) and any(getattr(t, 'id', None) == 'FONTS' for t in no.targets):
            return ast.literal_eval(no.value)
    return {}


def alguma_fonte(texto, plataforma, existe=lambda p: Path(p).exists()):
    """Se ao menos uma fonte do render existe nesta plataforma (sem ela o vídeo sai com a padrão)."""
    return any(existe(regular) for regular, _ in fontes_do_render(texto).get(plataforma, []))


def programa(nome, pasta=None, procurar=shutil.which):
    """Caminho do executável: primeiro ao lado do Python em uso (o venv, onde o pip do projeto põe o
    yt-dlp, e que fica fora do PATH se o venv não estiver ativado), depois o PATH."""
    pasta = Path(sys.executable).parent if pasta is None else pasta
    for candidato in (pasta / f'{nome}.exe', pasta / nome):
        if candidato.is_file():
            return str(candidato)
    return procurar(nome)


def cronometrar(fn, imagens, descartar):
    """Segundos por imagem em regime: uma passada inteira antes de medir. Na GPU AMD, cada número
    novo de jogadores no frame custa até 1 s na primeira vez (o MIOpen monta os kernels daquele
    tamanho); medir só os primeiros frames mede esse custo, não a velocidade num jogo. Com 15 frames
    espaçados, quase todos tinham tamanho novo: deu pose 0,291 s na GPU, que em regime faz 0,022."""
    for im in imagens:
        fn(im)
    t0 = time.perf_counter()
    for im in imagens[descartar:]:
        fn(im)
    return (time.perf_counter() - t0) / len(imagens[descartar:])


def video_real(caminho):
    """Descarta o '._nome.mp4' que o macOS grava ao copiar para zip, pendrive ou Drive: não é vídeo."""
    return not caminho.name.startswith('._')


def ler_frames(caminho, quantos, passo=10):
    """Lê `quantos` frames espaçados de `passo` em `passo` (dez seguidos são quase a mesma imagem)."""
    import cv2
    cap = cv2.VideoCapture(str(caminho))
    imagens = []
    while len(imagens) < quantos:
        ok_ = False
        for _ in range(passo):
            ok_, im = cap.read()
            if not ok_:
                break
        if not ok_:
            break
        imagens.append(im)
    cap.release()
    return imagens


def escolher_video(candidatos, quantos, passo=10):
    """O primeiro vídeo que rende `quantos` frames; (None, []) se nenhum render."""
    for caminho in candidatos:
        if video_real(caminho):
            imagens = ler_frames(caminho, quantos, passo)
            if len(imagens) == quantos:
                return caminho, imagens
    return None, []


def say(texto=''):
    linhas.append(texto)
    print(texto, flush=True)


def ok(nome, valor=''):
    say(f'  OK      {nome}  {valor}'.rstrip())


def aviso(nome, valor=''):
    avisos.append(f'{nome}: {valor}')
    say(f'  AVISO   {nome}  {valor}'.rstrip())


def falha(nome, valor=''):
    bloqueios.append(f'{nome}: {valor}')
    say(f'  FALHA   {nome}  {valor}'.rstrip())


def sh(*cmd):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=30, encoding='utf-8', errors='replace')
        return r.stdout.strip() or r.stderr.strip()
    except (OSError, subprocess.SubprocessError):
        return ''


def versao(pacote):
    try:
        return md.version(pacote)
    except md.PackageNotFoundError:
        return None


def hardware():
    say('MAQUINA')
    say(f'  sistema  {platform.platform()}')
    say(f'  python   {sys.version.split()[0]}  ({sys.executable})')
    if sys.platform == 'win32':
        ps = ('Get-CimInstance Win32_Processor | % Name; '
              '[math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory/1GB); '
              'Get-CimInstance Win32_VideoController | % { $_.Name + " | driver " + $_.DriverVersion }')
        for l in sh('powershell', '-NoProfile', '-Command', ps).splitlines():
            say(f'  hw       {l}')
    elif sys.platform == 'darwin':
        say(f'  hw       {sh("sysctl", "-n", "machdep.cpu.brand_string")}, '
            f'{int(sh("sysctl", "-n", "hw.memsize") or 0) // 2**30} GB')
    else:
        say(f'  hw       {sh("sh", "-c", "lspci | grep -iE vga")}')
    if sys.version_info < (3, 12):
        falha('python', 'o projeto pede 3.12 ou mais novo')


def ferramentas():
    say('\nFERRAMENTAS')
    for nome, papel in [('git', 'atualizar o código'), ('ffmpeg', 'captura e render'),
                        ('yt-dlp', 'captura da transmissão'), ('uv', 'instalar dependências')]:
        caminho = programa(nome)
        if caminho:
            ok(nome, caminho)
        elif nome == 'uv':
            aviso(nome, f'ausente ({papel})')
        else:
            falha(nome, f'ausente ({papel})')


def repositorio(root):
    say(f'\nREPOSITORIO  {root}')
    if not (root / 'experiments/homography_improvement/run_game.py').exists():
        falha('repositório', 'rode na raiz do checkout, no branch feature/integracao-paulista/chaves')
        return
    ok('branch', sh('git', '-C', str(root), 'rev-parse', '--abbrev-ref', 'HEAD'))
    ok('commit', sh('git', '-C', str(root), 'log', '--oneline', '-1'))
    pesos = {'detector': ['models/pesos-modelos/rotacao-passada/players-detection/rfdetr-m-basketball.pth',
                          'models/detector/rfdetr-m-basketball.pth'],
             'pose': ['models/pose/yolo11n-pose.pt'],
             're-id x1_0': ['models/reid/osnet_x1_0_msmt17.pth'],
             're-id x0_25': ['models/reid/osnet_x0_25_msmt17.pth']}
    for nome, candidatos in pesos.items():
        achado = next((c for c in candidatos if (root / c).exists()), None)
        ok(f'peso {nome}', achado) if achado else falha(f'peso {nome}', f'falta {candidatos[-1]}')
    videos = [v for pasta in ('videos/paulista/trechos', 'videos/aovivo') for v in (root / pasta).glob('*.mp4')
              if video_real(v)]
    ok('vídeos', str(len(videos))) if videos else falha('vídeos', 'nenhum em videos/paulista/trechos nem videos/aovivo')
    n = len([p for p in (root / 'outputs/task4').glob('*') if p.is_dir()])
    ok('caches da Task 4', f'{n} trechos') if n else aviso('caches da Task 4', 'ausentes; baixe o pacote do Drive')
    calibrada = [p.name for p in (root / 'assets/calibration').glob('*.json') if 'bskt' in p.name.lower()]
    ok('calibração BSKT', calibrada[0]) if calibrada else aviso('calibração BSKT', 'ainda não feita')

    say('\nCODIGO QUE ATRAPALHA NESTA MAQUINA')
    render = root / 'experiments/homography_improvement/task4/render_broadcast.py'
    if os.environ.get('CV_FONT'):
        ok('fonte do render', f'CV_FONT={os.environ["CV_FONT"]}') if Path(os.environ['CV_FONT']).exists() \
            else falha('fonte do render', f'CV_FONT={os.environ["CV_FONT"]} não existe')
    elif alguma_fonte(render.read_text(encoding='utf-8'), sys.platform):
        ok('fonte do render')
    else:
        aviso('fonte do render', 'nenhuma fonte do sistema para este Windows/Linux; o vídeo sai com a padrão. '
                                  'Defina CV_FONT com um .ttf')
    for rel in ['experiments/homography_improvement/paulista_pipeline.py', 'scripts/demo_ao_vivo.py',
                'experiments/homography_improvement/cache_inference.py']:
        codigo = (root / rel).read_text(encoding='utf-8')
        if "device='cpu'" in codigo or 'device="cpu"' in codigo:
            aviso(rel, 'pose fixa em CPU; não usa a GPU')
    reid = (root / 'experiments/homography_improvement/cache_reid.py').read_text(encoding='utf-8')
    if 'torch_device' not in reid:
        aviso('cache_reid.py', 'Re-ID só roda em CPU; não usa a GPU')


def opencv_resumo(distribuicoes, versao_cv2):
    """(ok|aviso|falha, texto) dos pacotes do OpenCV. Vários deles (opencv-python, -contrib, -headless)
    instalam o mesmo módulo cv2 e um sobrescreve o outro: vale o que o Python carrega, não o nome."""
    if not distribuicoes or versao_cv2 is None:
        return 'falha', 'não instalado' if not distribuicoes else 'instalado, mas o cv2 não importa'
    if len(distribuicoes) == 1:
        return 'ok', f'{distribuicoes[0][0]} {distribuicoes[0][1]} (cv2 {versao_cv2})'
    lista = ', '.join(f'{n} {v}' for n, v in distribuicoes)
    return 'aviso', (f'o Python carrega o cv2 {versao_cv2}; há {len(distribuicoes)} pacotes do OpenCV ({lista}) '
                     'e um sobrescreve o outro')


def pacotes():
    say('\nPACOTES')
    faltando = []
    for p in ['torch', 'torchvision', 'rfdetr', 'ultralytics', 'supervision', 'trackers']:
        v = versao(p)
        if v:
            ok(p, v)
        else:
            faltando.append(p)
            falha(p, 'não instalado')
    distribuicoes = sorted({(d.metadata['Name'], d.version) for d in md.distributions()
                            if (d.metadata['Name'] or '').lower().startswith('opencv')})
    try:
        import cv2
        versao_cv2 = cv2.__version__
    except ImportError:
        versao_cv2 = None
    estado, texto = opencv_resumo(distribuicoes, versao_cv2)
    {'ok': ok, 'aviso': aviso, 'falha': falha}[estado]('opencv', texto)
    if estado == 'falha':
        faltando.append('opencv')
    return not faltando or 'torch' not in faltando


def gpu_torch():
    """Dispositivos em que o torch consegue de fato executar uma conta."""
    import torch
    say('\nPYTORCH')
    say(f'  versão   {torch.__version__}   cuda build: {torch.version.cuda}   '
        f'hip build: {getattr(torch.version, "hip", None)}')
    dispositivos = ['cpu']
    if torch.cuda.is_available():
        ok('GPU', torch.cuda.get_device_name(0))
        dispositivos.insert(0, 'cuda')
    elif torch.backends.mps.is_available():
        ok('GPU', 'Apple MPS')
        dispositivos.insert(0, 'mps')
    else:
        falha('GPU', 'o PyTorch instalado não enxerga GPU nenhuma; tudo rodaria em CPU')
    for d in list(dispositivos):
        try:
            x = torch.ones(64, 64, device=d)
            float((x @ x).sum().item())
            ok(f'conta em {d}')
        except Exception as e:  # o objetivo é relatar a falha do driver, seja qual for
            falha(f'conta em {d}', str(e)[:200])
            dispositivos.remove(d)
    return dispositivos


def medir(root, dispositivos, cpu_threads):
    candidatos = sorted((root / 'videos/aovivo').glob('bsktcup*.mp4')) + \
        sorted((root / 'videos/paulista/trechos').glob('*.mp4')) + sorted((root / 'videos/aovivo').glob('*.mp4'))
    video, imagens = escolher_video(candidatos, AQUECIMENTO + FRAMES_MEDIDOS)
    if video is None:
        raise RuntimeError(f'nenhum vídeo legível com {AQUECIMENTO + FRAMES_MEDIDOS} frames entre '
                           f'{len(candidatos)} candidatos em videos/aovivo e videos/paulista/trechos')
    say(f'\nVELOCIDADE  {video.name}, {FRAMES_MEDIDOS} frames, medidos depois de uma passada de aquecimento por todos')

    import cv2
    import numpy as np
    import torch
    from PIL import Image
    from rfdetr import RFDETRMedium
    sys.path[:0] = [str(root), str(root / 'experiments/homography_improvement')]
    from src.pose.pose_estimator import PoseEstimator
    from vendor.osnet import osnet_x1_0

    detector_peso = next(p for p in [root / 'models/pesos-modelos/rotacao-passada/players-detection/rfdetr-m-basketball.pth',
                                     root / 'models/detector/rfdetr-m-basketball.pth'] if p.exists())

    def detector(dev):
        modelo = RFDETRMedium(pretrain_weights=str(detector_peso), resolution=576, device=dev)
        real = next(modelo.model.model.parameters()).device.type
        if real != dev:
            raise RuntimeError(f'pedi {dev} e o modelo ficou em {real}')
        nomes = modelo.class_names
        ids = {int(k) for k, v in nomes.items() if str(v).lower() == 'player'}
        return modelo, ids

    def tempo(fn):
        return cronometrar(fn, imagens, AQUECIMENTO)

    def rodar_detector(modelo, im, ids):
        d = modelo.predict(Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)), threshold=.2)
        return d.xyxy[np.isin(d.class_id, list(ids))]

    torch.set_num_threads(2)
    base, ids = detector(dispositivos[0])
    caixas = {id(im): rodar_detector(base, im, ids) for im in imagens}
    del base
    media = np.mean([len(v) for v in caixas.values()])
    say(f'  {media:.1f} jogadores/árbitros por frame')
    if media == 0:  # sem caixa, pose e Re-ID não rodam e o tempo deles sai zero: número falso
        raise RuntimeError(f'o detector não achou jogador em {video.name}; pose e Re-ID não seriam medidos')

    pesos_reid = torch.load(root / 'models/reid/osnet_x1_0_msmt17.pth', map_location='cpu', weights_only=True)
    pesos_reid = pesos_reid.get('state_dict', pesos_reid)
    pesos_reid = {k.removeprefix('module.'): v for k, v in pesos_reid.items()}
    media_n = np.array([.485, .456, .406], np.float32)
    desvio_n = np.array([.229, .224, .225], np.float32)

    def recortes(im, margem):
        saida = []
        for x1, y1, x2, y2 in caixas[id(im)]:
            w, h = x2 - x1, y2 - y1
            a, b = max(0, int(x1 - w * margem)), max(0, int(y1 - h * margem))
            c, e = min(im.shape[1], int(x2 + w * margem)), min(im.shape[0], int(y2 + h * margem))
            if c > a and e > b:
                saida.append(((a, b), im[b:e, a:c]))
        return saida

    resultados = {}
    for dev in dispositivos:
        torch.set_num_threads(cpu_threads[0] if dev == 'cpu' else 2)
        modelo, ids_d = detector(dev)
        det = tempo(lambda im: rodar_detector(modelo, im, ids_d))
        extra = {}
        if dev == 'cpu':
            for t in cpu_threads[1:]:
                torch.set_num_threads(t)
                extra[t] = tempo(lambda im: rodar_detector(modelo, im, ids_d))
            torch.set_num_threads(cpu_threads[0])
        del modelo

        estimador = PoseEstimator(weights_path=str(root / 'models/pose/yolo11n-pose.pt'), image_size=256,
                                  keypoint_conf_threshold=.4, device=dev)

        def rodar_pose(im):
            r = recortes(im, .1)
            if r:
                estimador.estimate_on_crops([c for _, c in r], [o for o, _ in r])
        pose = tempo(rodar_pose)

        reid = osnet_x1_0(num_classes=pesos_reid['classifier.weight'].shape[0], pretrained=False)
        reid.load_state_dict(pesos_reid, strict=True)
        reid.eval().to(dev)

        def rodar_reid(im):
            r = recortes(im, 0)
            if not r:
                return
            lote = [cv2.cvtColor(cv2.resize(c, (128, 256)), cv2.COLOR_BGR2RGB).astype(np.float32) / 255 for _, c in r]
            x = torch.from_numpy(((np.stack(lote) - media_n) / desvio_n).transpose(0, 3, 1, 2)).to(dev)
            with torch.inference_mode():
                reid(x).cpu().numpy()
        rei = tempo(rodar_reid)
        resultados[dev] = (det, pose, rei)
        say(f'  {dev:<5} detector {det:.3f}  pose {pose:.3f}  re-id {rei:.3f}  s/frame')
        for t, v in extra.items():
            say(f'  cpu   detector com {t} threads: {v:.3f}')

    melhor = {'detector': min(r[0] for r in resultados.values()), 'pose': min(r[1] for r in resultados.values()),
              're-id': min(r[2] for r in resultados.values())}
    total = sum(melhor.values()) + RESTO_S_FRAME
    say(f'\nMELHOR COMBINACAO  {melhor["detector"]:.3f} + {melhor["pose"]:.3f} + {melhor["re-id"]:.3f}'
        f' + {RESTO_S_FRAME} (resto, referência do M4) = {total:.3f} s/frame = {1 / total:.1f} fps')
    say(f'  para 15 fps faltam {total / (1 / 15):.1f}x; para 30 fps faltam {total / (1 / 30):.1f}x'
        if total > 1 / 15 else '  acompanha 15 fps')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--repo', default='.')
    p.add_argument('--sem-medir', action='store_true')
    p.add_argument('--threads', default=f'2,1,{max(2, (os.cpu_count() or 2) // 2)}',
                   help='threads da CPU no detector; a primeira também vale para pose e Re-ID')
    a = p.parse_args()
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(errors='replace')
    root = Path(a.repo).resolve()

    hardware()
    ferramentas()
    repositorio(root)
    if pacotes() and importlib.util.find_spec('torch'):
        dispositivos = gpu_torch()
        pronto = not any(b.startswith(('peso', 'vídeos', 'repositório', 'rfdetr', 'ultralytics', 'opencv')) for b in bloqueios)
        if a.sem_medir:
            say('\nMedição pulada por --sem-medir.')
        elif pronto:
            threads = list(dict.fromkeys(int(t) for t in a.threads.split(',')))
            try:
                medir(root, dispositivos, threads)
            except Exception as e:  # registra e segue: o relatório vale mais que o traceback
                falha('medição', f'{type(e).__name__}: {str(e)[:300]}')
        else:
            say('\nMedição pulada: falta peso, vídeo ou pacote.')

    say(f'\nRESUMO: {len(bloqueios)} bloqueio(s), {len(avisos)} aviso(s)')
    for b in bloqueios:
        say(f'  BLOQUEIO  {b}')
    for w in avisos:
        say(f'  AVISO     {w}')
    (root / 'diagnostico_pc.txt').write_text('\n'.join(linhas) + '\n', encoding='utf-8')
    print(f'\nRelatório: {root / "diagnostico_pc.txt"}')


if __name__ == '__main__':
    main()
