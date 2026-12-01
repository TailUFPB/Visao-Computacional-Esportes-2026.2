"""Pipeline para jogos 3x3 com câmera fixa.

Diferenças em relação ao pipeline 5x5:
- Sem detector de quadra: a homografia vem de uma calibração manual
  (scripts/calibrate_3x3_court.py) e vale para o vídeo inteiro.
- Modelo da quadra = meia quadra em metros (assets/court_3x3_half.json).
- CourtFilterStep descarta pessoas fora da área de jogo (aquecimento, banco, torcida).

Uso:
    python scripts/calibrate_3x3_court.py --video videos/jogo.mp4
    python main_3x3.py --video videos/jogo.mp4 --calibration assets/calibration/jogo.json

Homografia automática (opcional, sem cliques, só câmera parada; docs/modelos/homografia-automatica.md):
    python main_3x3.py --video videos/jogo.mp4 --auto-homography
    python main_3x3.py --video https://www.youtube.com/watch?v=ID --live --auto-homography
"""

import argparse
import json
import logging
import time
from pathlib import Path

from src.core.console import console, info, silence_library_noise, step

# Antes dos imports pesados: alguns avisos de bibliotecas saem já no import
silence_library_noise()

import cv2  # noqa: E402
from rich.panel import Panel  # noqa: E402
from rich.table import Table  # noqa: E402
from rich.tree import Tree  # noqa: E402

GOOD_CALIBRATION_M = 0.3
OK_CALIBRATION_M = 0.5


def parse_args():
    parser = argparse.ArgumentParser(description="Pipeline de visão computacional para basquete 3x3")
    parser.add_argument("--video", required=True, help="Vídeo de entrada")
    parser.add_argument("--calibration", default=None, help="JSON gerado por scripts/calibrate_3x3_court.py "
                        "(obrigatório sem --auto-homography; com ele, vira a câmera inicial)")
    parser.add_argument("--auto-homography", action="store_true",
                        help="Acha e reajusta a homografia pela imagem, sem cliques. SÓ câmera parada: se a câmera "
                             "se move, ou sem evidência, não emite metros")
    parser.add_argument("--auto-workers", type=int, default=4, help="Processos da busca automática")
    parser.add_argument("--no-panel", action="store_true", help="Não desenha o painel da homografia automática")
    parser.add_argument("--live", action="store_true",
                        help="Ritmo real: --video é câmera (0, 1...), URL ou arquivo. Descarta frames atrasados")
    parser.add_argument("--live-seconds", type=float, default=None, help="Para depois de N segundos")
    parser.add_argument("--live-warmup", type=float, default=8.0,
                        help="Segundos iniciais usados para separar os times pela cor no modo ao vivo")
    parser.add_argument("--output", default=None, help="Vídeo anotado (padrão: outputs/<video>/<video>_3x3.mp4)")
    parser.add_argument("--stats-dir", default=None, help="Pasta do CSV e dos heatmaps (padrão: outputs/<video>/stats)")
    parser.add_argument("--court", default=None,
                        help="Modelo da quadra (padrão: o mesmo usado na calibração)")
    parser.add_argument("--court-margin", type=float, default=0.5, help="Margem (m) em volta da quadra no filtro")
    parser.add_argument("--play-depth", type=float, default=11.0,
                        help="Profundidade (m) da área de jogo a partir da linha de fundo (quadra 3x3 oficial = 11)")
    parser.add_argument("--detector", default="models/detector/rfdetr-m-basketball.pth")
    parser.add_argument("--detector-resolution", type=int, default=576, help="Múltiplo de 32; teste 704/768 para jogadores pequenos")
    parser.add_argument("--confidence", type=float, default=0.5)
    parser.add_argument("--segmenter", default="models/seg/yolo26m-seg.pt")
    parser.add_argument("--shot-model", default="models/shooting/shot_gbm.joblib",
                        help="Modelo de arremesso (.joblib); 'none' ou arquivo ausente = regra de pose")
    parser.add_argument("--teams", choices=["color", "fashionclip"], default="color",
                        help="color: agrupa as cores do próprio jogo (sem treino); fashionclip: modelo treinado")
    parser.add_argument("--color-groups", type=int, default=2,
                        help="Grupos de cor em --teams color. Use 3 quando a arbitragem é detectada como "
                             "jogador: os 2 maiores grupos viram os times e o resto fica sem time")
    parser.add_argument("--referee-by-color", action="store_true",
                        help="Com --color-groups 3: jogador que fica sem time passa a contar como árbitro")
    parser.add_argument("--roster-limit", action="store_true",
                        help="Regra rígida do 3x3 por frame: no máximo 3 jogadores por time e 2 árbitros "
                             "(quem sobra é removido). Pessoas sem time contam como arbitragem")
    parser.add_argument("--vote-decay", type=float, default=0.95,
                        help="Peso dos votos de time antigos a cada voto novo (1.0 = voto acumulado, sem esquecer)")
    parser.add_argument("--vote-max-overlap", type=float, default=None,
                        help="Jogador com mais que esta fração da caixa coberta por outra pessoa não vota no time")
    parser.add_argument("--team-names", default="Time claro,Time escuro",
                        help="Nomes dos times, na ordem: uniforme mais claro, mais escuro")
    parser.add_argument("--fashionclip", default="fashionclip_trained/best_model")
    parser.add_argument("--start-frame", type=int, default=0, help="Frame inicial (para testar um trecho)")
    parser.add_argument("--max-frames", type=int, default=None, help="Processa no máximo N frames")
    parser.add_argument("--show", action="store_true", help="Mostra o vídeo enquanto processa")
    parser.add_argument("--segments", default=None,
                        help="JSON de Corte_videos/listar_emendas.py: reinicia o rastreamento em cada emenda do vídeo limpo")
    parser.add_argument("--filter-before-tracking", action="store_true",
                        help="Tira do rastreador quem está fora da área de jogo e as caixas duplicadas da mesma pessoa")
    parser.add_argument("--dump-every", type=int, default=None,
                        help="A cada N frames, salva a imagem e as previsões em outputs/<video>/eval (para avaliar contra anotação)")
    parser.add_argument("--dump-dir", default=None, help="Pasta do --dump-every (padrão: outputs/<video>/eval)")
    args = parser.parse_args()
    if not args.calibration and not args.auto_homography:
        parser.error("informe --calibration, ou use --auto-homography")
    if args.live and not args.auto_homography:
        parser.error("--live exige --auto-homography")
    return args


def _fmt_time(seconds: float) -> str:
    minutes, secs = divmod(int(round(seconds)), 60)
    return f"{minutes}min{secs:02d}s" if minutes else f"{secs}s"


def print_header(args, team_names):
    cap = cv2.VideoCapture(args.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    n_frames = min(args.max_frames or total, total - args.start_frame)
    start_s = args.start_frame / fps
    trecho = (f"{_fmt_time(start_s)} → {_fmt_time(start_s + n_frames / fps)}  [dim]({n_frames} frames)[/]"
              if args.start_frame or args.max_frames else f"jogo inteiro  [dim]({_fmt_time(total / fps)}, {total} frames)[/]")

    grid = Table.grid(padding=(0, 2))
    grid.add_column(style="dim", justify="right")
    grid.add_column()
    grid.add_row("Vídeo", f"[bold]{Path(args.video).name}[/]  [dim]{width}x{height} · {fps:.0f} fps[/]")
    grid.add_row("Trecho", trecho)
    grid.add_row("Partida", f"[bold green]{team_names[0]}[/]  ×  [bold dark_orange]{team_names[1]}[/]")
    grid.add_row("Quadra", f"{Path(args.court).stem} · área de jogo até {args.play_depth:g} m da linha de fundo")
    console.print()
    console.print(Panel(grid, title="[bold]LPB Vision 3x3[/] · análise de partida", title_align="left",
                        border_style="bright_blue", padding=(1, 2)))


def warn_if_calibration_mismatch(calibration_path: str, video_path: str) -> None:
    """Avisa se a calibração foi feita em outro vídeo ou outra resolução.

    Cada ângulo de câmera precisa da própria calibração; usar a de outro jogo
    gera posições e estatísticas erradas sem nenhum erro aparente.
    """
    with open(calibration_path, "r", encoding="utf-8") as f:
        calib = json.load(f)
    cap = cv2.VideoCapture(video_path)
    size = [int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))]
    cap.release()

    calib_video = Path(calib.get("video", "")).stem
    if calib_video and calib_video != Path(video_path).stem:
        console.print(f"   [bold yellow]! Atenção:[/] a calibração foi feita no vídeo [bold]{calib_video}[/]. "
                      "Se a câmera deste jogo estiver em outro lugar, calibre de novo com "
                      f"scripts/calibrate_3x3_court.py --video {video_path}")
    if calib.get("image_size") and calib["image_size"] != size:
        console.print(f"   [bold red]! Resolução diferente:[/] calibração em {calib['image_size'][0]}x{calib['image_size'][1]}, "
                      f"vídeo em {size[0]}x{size[1]}. As posições vão sair erradas; calibre este vídeo.")


def report_calibration(args, homography_step) -> None:
    rms = homography_step.rms_m
    if rms <= GOOD_CALIBRATION_M:
        quality = f"[green]{rms:.2f} m · boa[/]"
    elif rms <= OK_CALIBRATION_M:
        quality = f"[yellow]{rms:.2f} m · aceitável[/]"
    else:
        quality = f"[red]{rms:.2f} m · ruim, refaça a calibração[/]"
    info("Erro", f"{quality}  [dim]({homography_step.n_observations} marcações)[/]")
    if Path(args.video).is_file():
        warn_if_calibration_mismatch(args.calibration, args.video)


def start_auto_homography(args, court, detector, run_dir, homography_step, source):
    """Calibra pela imagem antes do jogo e monta o passo que mantém a homografia.

    Devolve (passo, função de homografia para separar os times, caminho do JSON com o aro ou None, frames iniciais).
    """
    import numpy as np
    from court_homography.auto.camera import WORK_WIDTH, camera_from_homography
    from src.homography.auto_homography_step import (
        AutoHomographyStep, ViewHomography, make_executor, probe_frames, sample_video, write_auto_calibration)

    detector.raw_rim_confidence = 0.3
    executor = make_executor(args.auto_workers)
    frames = []
    if source is not None:
        from src.homography.auto_homography_step import observations
        samples, last = [], -1.0
        while True:
            f = source.read()
            if f is None or f.timestamp > args.live_warmup:
                break
            if f.timestamp - last >= 0.5:
                last = f.timestamp
                detector.detect(f.image)
                samples.append((f.image, observations(detector.last_raw, (f.image.shape[1], f.image.shape[0]))))
        frames = [im for im, _ in samples]
    else:
        samples = sample_video(args.video, detector)
    probe = probe_frames(samples, executor)
    size = (samples[0][0].shape[1], samples[0][0].shape[0]) if samples else (WORK_WIDTH, 720)
    initial, rim_json = probe.camera, None
    if probe.camera is not None:
        info("Homografia", f"[green]achada sozinha[/] · nota {probe.quality.score:.2f} · {probe.quality.reason}")
        if probe.static:
            rim_json = str(run_dir / "auto_calibration.json")
            rims = np.vstack([o.rims for _, o in samples])
            write_auto_calibration(rim_json, probe.camera, size, str(args.court), probe.quality, rims)
    else:
        why = probe.quality.reason if probe.quality is not None else "nenhuma posição plausível"
        info("Homografia", f"ainda não: {why}. O jogo começa e a busca continua", "yellow")
    if initial is None and homography_step is not None:
        work = (WORK_WIDTH, int(round(size[1] * WORK_WIDTH / size[0])))
        to_m = np.diag([1 / court.px_per_m, 1 / court.px_per_m, 1.0]) @ homography_step.H @ np.diag(
            [size[0] / work[0], size[1] / work[1], 1.0])
        try:
            initial, _ = camera_from_homography(to_m, work)
        except ValueError:
            initial = None
    if probe.static:
        info("Câmera", "parada")
    else:
        info("Câmera", "com movimento ou cortes: o modo automático só vale nos trechos de câmera parada", "yellow")
    auto = AutoHomographyStep(court, executor, initial=initial, memory=probe.memory, on_cut=detector.start_new_segment,
                              log_path=str(run_dir / "homografia_automatica.json"))
    auto.own_executor = True
    return auto, ViewHomography(probe.memory, court), rim_json, frames


def make_status_fn(player_class_ids):
    """Texto ao lado da barra de progresso: jogadores em quadra e arremessos até agora."""
    def status(data):
        players = sum(1 for d in data.detections if len(d) > 5 and int(d[5]) in player_class_ids)
        shots = len(data.recorded_shots)
        return f"[green]{players}[/] em quadra · [yellow]{shots}[/] arremesso{'s' if shots != 1 else ''}"
    return status


def main():
    args = parse_args()
    started = time.perf_counter()
    team_names = [n.strip() for n in args.team_names.split(",")]
    # Cada vídeo tem a própria pasta de saída: rodar um jogo novo não apaga os resultados de outro
    is_file = Path(args.video).is_file()
    name = Path(args.video).stem if is_file else "aovivo_" + time.strftime("%Y%m%d_%H%M%S")
    run_dir = Path("outputs") / name
    output_video = args.output or str(run_dir / f"{name}_3x3.mp4")
    args.stats_dir = args.stats_dir or str(run_dir / "stats")
    # O modelo da quadra vem da calibração: quadra oficial 3x3 e meia quadra de 5x5 têm linhas diferentes
    if args.court is None and args.calibration is None:
        args.court = "fiba"
    if args.court is None:
        with open(args.calibration, "r", encoding="utf-8") as f:
            args.court = json.load(f).get("court_template", "assets/court_3x3_half.json")
    Path(output_video).parent.mkdir(parents=True, exist_ok=True)
    teams_check = Path(args.stats_dir) / "teams_check.png"

    if not args.live:
        print_header(args, team_names)

    with step("Carregando bibliotecas (PyTorch, RF-DETR, YOLO)"):
        import torch
        from src.actions import LearnedShootingClassifier, ShootingDetectionStep, create_shooting_state_manager
        from src.actions.shot_outcome import create_shot_outcome_predictor
        from src.core import CourtFilterStep, DrawStep, PredictionDumpStep, VideoProcessor
        from src.detectors.players.classes import PLAYER_CLASS_IDS, REFEREE, TEAM_PLAYER_CLASS_IDS
        from src.detectors.players.detection_step import DetectionStep
        from src.detectors.players.pre_track_filter import PreTrackFilter
        from src.detectors.players.segment_reset_step import SegmentResetStep
        from src.detectors.players.rfdetr_detector import RFDETRDetector
        from src.homography import HalfCourtModel, HomographyPanelStep, StaticHomographyStep
        from src.pose import PoseEstimator
        from src.segmentation.player_segmentation import PlayerSegmenter
        from src.stats.player_heatmap_stats import PlayerHeatmapTracker
        from src.stats.stats_step import StatsStep
        from src.teams import (
            CourtTeamCalibrator,
            RosterLimitStep,
            TeamAssignmentStep,
            TeamClassifierColor,
            TeamClassifierFashionCLIP,
            TeamVoteManager,
        )
        silence_library_noise()  # algumas bibliotecas reconfiguram os próprios logs no import
    device = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU (sem GPU: vai ser lento)"
    info("Processador", device, "bold" if torch.cuda.is_available() else "yellow")

    # ------------------------------------------------------------------ quadra
    with step("Aplicando a calibração da quadra"):
        court = HalfCourtModel(args.court)
        court_image = court.draw_minimap()
        homography_step = StaticHomographyStep(args.calibration, court) if args.calibration else None
    if homography_step is not None:
        report_calibration(args, homography_step)

    # ----------------------------------------------------------------- modelos
    with step("Carregando os modelos de detecção, segmentação e pose"):
        detector = RFDETRDetector(
            weights_path=args.detector,
            confidence=args.confidence,
            resolution=args.detector_resolution,
            lost_track_buffer=90,             # segura o ID por 3 s quando o jogador some atrás de outro
            minimum_consecutive_frames=3,     # evita IDs de detecções que piscam
        )
        segmenter = PlayerSegmenter(weights_path=args.segmenter, crop_scale=1.0)
        pose_estimator = PoseEstimator()
        # Janela, limiares e refratário vêm do bundle do modelo (docs/modelos/arremesso.md)
        shooting_state = create_shooting_state_manager(None if args.shot_model.lower() == "none" else args.shot_model)
    info("Detector", f"RF-DETR Medium [dim]({Path(args.detector).name})[/]")
    info("Segmentação", f"YOLO26m-seg [dim]({Path(args.segmenter).name})[/]")
    info("Pose", "YOLO11n-pose")
    if isinstance(shooting_state.classifier, LearnedShootingClassifier):
        info("Arremesso", f"modelo aprendido [dim]({Path(args.shot_model).name})[/]")
    else:
        info("Arremesso", "regra de pose [dim](sem modelo: precisão bem menor)[/]", "yellow")
    source, team_homography, rim_json, live_frames = None, None, args.calibration, []
    if args.auto_homography:
        if args.live:
            from src.core.live_source import LiveSource
            source = LiveSource(args.video).start()
        with step("Procurando a quadra na imagem", spinner=False):
            homography_step, team_homography, auto_rim, live_frames = start_auto_homography(
                args, court, detector, run_dir, homography_step, source)
        rim_json = args.calibration or auto_rim
    if args.live:
        shot_outcome, why = None, "ao vivo não dá para reler o vídeo"
    elif rim_json is None:
        shot_outcome, why = None, "sem aro fixo (homografia automática sem câmera parada)"
    else:
        shot_outcome, why = create_shot_outcome_predictor(rim_json, detector_weights=args.detector)
    if shot_outcome is not None:
        info("Acerto/erro", f"bola + rede [dim]({Path(why).name})[/]")
    else:
        info("Acerto/erro", f"desligado: {why}", "yellow")

    court_filter = CourtFilterStep(
        play_area_px=court.play_area_px(margin_m=args.court_margin, depth_m=args.play_depth),
        person_class_ids=TEAM_PLAYER_CLASS_IDS | {REFEREE},
    )

    # ------------------------------------------------------------------- times
    if args.teams == "color":
        classifier = TeamClassifierColor(n_groups=args.color_groups)
        with step("Separando os times pelas cores dos uniformes", spinner=False):
            team_calibrator = CourtTeamCalibrator(
                detector=detector,
                segmenter=segmenter,
                court_filter=court_filter,
                homography=team_homography or homography_step.H,
                player_class_ids=TEAM_PLAYER_CLASS_IDS,
            )
            if args.live:
                counts = team_calibrator.calibrate_frames(live_frames, classifier, preview_path=str(teams_check))
            else:
                counts = team_calibrator.calibrate(args.video, classifier, preview_path=str(teams_check))
        info(team_names[0], f"uniforme claro  [dim]({counts[0]} recortes)[/]", "bold green")
        info(team_names[1], f"uniforme escuro [dim]({counts[1]} recortes)[/]", "bold dark_orange")
    else:
        with step("Carregando o FashionCLIP"):
            classifier = TeamClassifierFashionCLIP(args.fashionclip)
            classifier.fit(crops=[])

    vote_manager = TeamVoteManager(decay=args.vote_decay)
    team_assignment = TeamAssignmentStep(
        classifier=classifier,
        segmenter=segmenter,
        vote_manager=vote_manager,
        player_class_ids=list(TEAM_PLAYER_CLASS_IDS),
        team_names={i: n for i, n in enumerate(team_names)},
        max_vote_overlap=args.vote_max_overlap,
        no_team_is_referee=args.referee_by_color,
    )
    shooting_detection = ShootingDetectionStep(
        pose_estimator=pose_estimator,
        state_manager=shooting_state,
        player_class_ids=list(PLAYER_CLASS_IDS),
    )
    stats_step = StatsStep(
        tracker=PlayerHeatmapTracker(),
        output_dir=args.stats_dir,
        min_track_seconds=1.0,
        pixels_per_meter=court.px_per_m,
        court_image=court_image,
        shot_outcomes=(lambda shots, fps: shot_outcome.apply(args.video, shots, fps)) if shot_outcome else None,
        results_meta={
            "title": name,
            "court_template": "half" if "half" in Path(args.court).stem else "fiba",
        },
    )
    stats_step.defer_file_listing = True  # a lista de arquivos sai no resumo final, abaixo

    if args.filter_before_tracking:
        detector.pre_track_filter = PreTrackFilter(
            play_area_px=court.play_area_px(margin_m=args.court_margin, depth_m=args.play_depth),
            homography=(lambda: homography_step.H) if args.auto_homography else homography_step.H,
        )
    segment_reset = []
    if args.segments:
        with open(args.segments, "r", encoding="utf-8") as f:
            segment_reset = [SegmentResetStep(detector, json.load(f)["segment_starts"])]

    pipeline = [
        *([] if args.auto_homography else [homography_step]),
        *segment_reset,
        DetectionStep(detector, use_tracking=True),
        # a automática usa as detecções do próprio frame; a fixa não precisa delas
        *([homography_step] if args.auto_homography else []),
        court_filter,
        shooting_detection,
        team_assignment,
        *([RosterLimitStep(vote_manager)] if args.roster_limit else []),
        *([PredictionDumpStep(args.dump_dir or str(run_dir / "eval"), args.dump_every)] if args.dump_every else []),
        stats_step,
        DrawStep(
            overlay_size=(200, int(200 * court_image.shape[0] / court_image.shape[1])),
            template_path=None,
            court_image=court_image,
            draw_segmentation=True,
            draw_frame_keypoints=False,
            draw_minimap_keypoints=False,
            draw_template_keypoints=False,
            draw_poses=True,
        ),
        *([HomographyPanelStep()] if args.auto_homography and not args.no_panel else []),
    ]

    # ----------------------------------------------------------------- vídeo
    console.print()
    if args.live:
        timing = VideoProcessor(pipeline_steps=pipeline).run_live(
            source, output_path=output_video, show_video=args.show, max_seconds=args.live_seconds,
            status_fn=make_status_fn(PLAYER_CLASS_IDS))
        (run_dir / "tempo_real.json").write_text(json.dumps(timing, ensure_ascii=False, indent=2), encoding="utf-8")
        info("Tempo real", f"{timing['fps_processado']} fps · latência {timing['latencia_mediana_s']} s · "
                           f"{timing['frames_descartados']} frames descartados")
    else:
        VideoProcessor(pipeline_steps=pipeline).run(
            input_path=args.video,
            output_path=output_video,
            show_video=args.show,
            start_frame=args.start_frame,
            max_frames=args.max_frames,
            status_fn=make_status_fn(PLAYER_CLASS_IDS),
        )

    # ---------------------------------------------------------------- resumo
    tree = Tree("[bold]Arquivos gerados[/]", guide_style="dim")
    tree.add(f"[cyan]Vídeo anotado[/]  {output_video}")
    for label, path in stats_step.saved_files:
        tree.add(f"[cyan]{label}[/]  {path}")
    if teams_check.exists():
        tree.add(f"[cyan]Conferência dos times[/]  {teams_check}")
    console.print()
    console.print(tree)
    console.print()
    console.print(Panel(f"[bold green]✔ Análise concluída[/] em {_fmt_time(time.perf_counter() - started)}",
                        border_style="green", expand=False))


if __name__ == "__main__":
    logging.basicConfig(level=logging.ERROR)
    main()
