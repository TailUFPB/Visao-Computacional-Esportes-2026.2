"""Roda o pipeline do Paulista (issue #20/#23) em qualquer corte, por CLI.

Troca vídeo, saída e config do jogo em tempo de execução, como
``additional_tracking_clip.py`` faz para o trecho de 20 min, e chama as etapas
existentes. Cada etapa é um processo separado para liberar os modelos.

Exemplo (um trecho):
    PY=.venv/bin/python; R=experiments/homography_improvement/run_game.py
    CFG=experiments/homography_improvement/configs/paulista_e2.json
    V=videos/paulista/trechos/Paulista_E2_DRIBLE_CERTO_IFC_vs_UNIMED_COHAB_30s.mp4
    for s in prepare calibrate detect pose sheets features reid; do $PY $R --config $CFG --video $V $s; done
    $PY $R --config $CFG --video $V track --name before
    $PY $R --config $CFG --video $V evaluate --names before --references <refs.json>

Etapas: prepare, calibrate, detect, pose, sheets, teams, features, reid, track, render, evaluate.
Saída padrão: outputs/task4/<nome do vídeo>/.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import game_config  # noqa: E402

ROOT = HERE.parents[1]
STAGES = ['prepare', 'calibrate', 'detect', 'pose', 'sheets', 'teams', 'features', 'reid', 'track', 'render', 'evaluate']
# Instantes fixos das folhas de identidade: 5 frames numa janela de ~14 s (protocolo do Thiago: 15 s).
SHEET_FRAMES = [300, 352, 405, 457, 510]


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('stage', choices=STAGES)
    p.add_argument('--config', help='JSON do jogo (configs/*.json); sem ele vale o jogo original do Thiago')
    p.add_argument('--video', help='corte a processar (sobrepõe o da config)')
    p.add_argument('--calibration', help='calibração do solver do Carlos (sobrepõe a da config)')
    p.add_argument('--out', help='pasta de saída (padrão outputs/task4/<vídeo>)')
    p.add_argument('--name', default='selected', help='nome do resultado do tracking (track/render)')
    p.add_argument('--params', default=str(HERE / 'selected_tracking.json'),
                   help='JSON com "parameters" do tracking v2 (padrão: escolha do Thiago)')
    p.add_argument('--names', nargs='+', default=['selected'], help='resultados a avaliar (evaluate)')
    p.add_argument('--references', help='referências de identidade (evaluate)')
    p.add_argument('--team-selection', choices=['first', 'best'], help='sobrepõe team_selection da config')
    p.add_argument('--team-model', choices=['pose', 'seg'],
                   help='time por agrupamento de cor no próprio trecho (team_model.py) em vez das regras HSV')
    p.add_argument('--team-min-confidence', type=float, default=0.,
                   help='com --team-model: abaixo desta confiança o time vira unknown')
    p.add_argument('--variant', help='grava features/tracking em tracking_v2_<variant> (para antes/depois)')
    return p.parse_args(argv)


def resolve(path):
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def setup(args):
    """Ativa a config e aponta o pipeline para o vídeo e a saída; devolve (cfg, pipeline)."""
    cfg = game_config.load(args.config)
    video = args.video or cfg.get('video')
    if not video:
        raise SystemExit('informe --video ou "video" na config')
    video = resolve(video)
    if not video.exists():
        raise SystemExit(f'vídeo não encontrado: {video}')
    cfg['video'] = str(video)
    if args.calibration:
        cfg['calibration'] = args.calibration
    if args.team_selection:
        cfg['team_selection'] = args.team_selection
    if args.team_model:
        if 'team_light_dark' not in cfg:
            raise SystemExit('--team-model precisa de "team_light_dark" na config do jogo')
        cfg['team_model'] = {**cfg['team_light_dark'], 'mask': args.team_model, 'min_confidence': args.team_min_confidence}
    game_config.activate(cfg)

    import paulista_pipeline as pipeline
    pipeline.CLIP = video
    pipeline.OUT = resolve(args.out) if args.out else ROOT / 'outputs/task4' / video.stem
    for directory in ['images', 'cache', 'config', 'videos', 'metrics', 'tracking_v2']:
        (pipeline.OUT / directory).mkdir(parents=True, exist_ok=True)
    return cfg, pipeline


def dest(pipeline, args):
    """Pasta do tracking: tracking_v2 ou tracking_v2_<variant>, reaproveitando os embeddings."""
    folder = pipeline.OUT / ('tracking_v2' if not args.variant else f'tracking_v2_{args.variant}')
    folder.mkdir(exist_ok=True)
    for name in ['reid_embeddings.jsonl', 'reid_embeddings_x1.jsonl']:
        shared = pipeline.OUT / 'tracking_v2' / name
        if args.variant and shared.exists() and not (folder / name).exists():
            link(shared, folder / name)
    return folder


def link(alvo, caminho):
    """Link simbólico; no Windows sem privilégio (WinError 1314), link físico; sem nem isso
    (outro disco), cópia. Os embeddings só são lidos, então as três dão o mesmo resultado."""
    import os
    import shutil
    try:
        caminho.symlink_to(alvo)
    except OSError:
        try:
            os.link(alvo, caminho)
        except OSError:
            shutil.copy2(alvo, caminho)


def calibrate(cfg, out):
    if not cfg.get('calibration'):
        raise SystemExit('informe --calibration ou "calibration" na config')
    sys.path.insert(0, str(HERE / 'task4'))
    from calibration_compare import carlos_camera_to_world
    calib = json.loads(resolve(cfg['calibration']).read_text())
    G = carlos_camera_to_world(calib)
    payload = {'camera_to_world': G.tolist(), 'source_size_px': calib.get('image_size', [1280, 720]), 'depth_m': 11,
               'source': str(cfg['calibration']), 'method': 'solver do Carlos (pontos + linhas + arcos), imagem -> metros'}
    # O baseline do replay do Thiago lê automatic_median.json; aqui as duas são a mesma calibração.
    for name in ['refined', 'automatic_median']:
        (out / f'config/{name}.json').write_text(json.dumps(payload, indent=2))


def splice_frames(video, fps=15):
    """Frames do trecho em que começa um pedaço novo do vídeo limpo (emendas listadas pela Sarah).

    O trecho se chama ``<partida>_<início>s``; as emendas estão em ``task4/emendas/<partida>.json``
    (cópia de ``Corte_videos/emendas`` da branch ``feature/prep-video/joao-sarah``).
    """
    game, _, start = video.stem.rpartition('_')
    path = HERE / 'task4/emendas' / f'{game}.json'
    if not game or not start.endswith('s') or not path.exists():
        return []
    start = float(start[:-1])
    emendas = json.loads(path.read_text())
    frames = [round((f / emendas['fps'] - start) * fps) for f in emendas['segment_starts']]
    return [f for f in frames if 0 < f < 60 * fps]


def tracking_params(args, cfg):
    params = dict(json.loads(Path(args.params).read_text())['parameters'])
    params['quota'] = cfg['quota']
    if params.pop('splice_cut', False):
        params['cuts'] = splice_frames(Path(cfg['video']))
    return params


def render(pipeline, folder, name):
    import cv2
    from broadcast_replay import render_row
    rows = [json.loads(line) for line in (folder / f'{name}.jsonl').read_text().splitlines()]
    writer = cv2.VideoWriter(str(pipeline.OUT / f'videos/{folder.name}_{name}.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), 15, (1560, 540))
    trails = {}
    try:
        for i, im in pipeline.frames():
            if i >= len(rows):
                break
            writer.write(render_row(im, rows[i], f'{game_config.active()["name"]}: {name}', trails))
    finally:
        writer.release()


def evaluate(pipeline, folder, args):
    from assess_tracking_v2 import assess
    refs = json.loads(resolve(args.references).read_text())
    report = {}
    for name in args.names:
        rows = [json.loads(line) for line in (folder / f'{name}.jsonl').read_text().splitlines()]
        report[f'{folder.name}/{name}'] = assess(rows, refs)
    dest = pipeline.OUT / 'metrics/identity.json'
    previous = json.loads(dest.read_text()) if dest.exists() else {}
    dest.write_text(json.dumps(previous | report, indent=2, default=lambda v: v.tolist() if isinstance(v, np.ndarray) else str(v)))
    for name, metrics in report.items():
        print(name, {k: v for k, v in metrics.items() if k not in ('manual_ids', 'reference_note')})


def main(argv=None):
    args = parse(argv)
    cfg, pipeline = setup(args)
    stage = args.stage
    if stage in ('features', 'track', 'render', 'evaluate'):
        import tracking_v2
        tracking_v2.DEST = dest(pipeline, args)
    if stage in ('prepare', 'detect', 'pose'):
        getattr(pipeline, stage)()
    elif stage == 'calibrate':
        calibrate(cfg, pipeline.OUT)
    elif stage == 'sheets':
        import tracking_reference_sheets
        tracking_reference_sheets.main(SHEET_FRAMES)
    elif stage == 'teams':
        import team_model
        team_model.run(pipeline.OUT, pipeline.frames)
    elif stage == 'features':
        import broadcast_replay
        import tracking_v2
        broadcast_replay.registration()
        tracking_v2.prepare()
    elif stage == 'reid':
        import cache_reid
        cache_reid.main(json.loads(Path(args.params).read_text())['parameters'].get('reid_size', 'x0_25'))
    elif stage == 'track':
        import tracking_v2
        tracking_v2.incremental(args.name, **tracking_params(args, cfg))
    elif stage == 'render':
        render(pipeline, tracking_v2.DEST, args.name)
    else:
        evaluate(pipeline, tracking_v2.DEST, args)


if __name__ == '__main__':
    main()
