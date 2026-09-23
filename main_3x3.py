"""Pipeline para jogos 3x3 com câmera fixa.

Diferenças em relação ao pipeline 5x5:
- Sem detector de quadra: a homografia vem de uma calibração manual
  (scripts/calibrate_3x3_court.py) e vale para o vídeo inteiro.
- Modelo da quadra = meia quadra em metros (assets/court_3x3_half.json).
- CourtFilterStep descarta pessoas fora da área de jogo (aquecimento, banco, torcida).

Uso:
    python scripts/calibrate_3x3_court.py --video videos/jogo.mp4
    python main_3x3.py --video videos/jogo.mp4 --calibration assets/calibration/jogo.json
"""

import argparse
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
    parser.add_argument("--calibration", required=True, help="JSON gerado por scripts/calibrate_3x3_court.py")
    parser.add_argument("--output", default=None, help="Vídeo anotado (padrão: outputs/<video>_3x3.mp4)")
    parser.add_argument("--stats-dir", default="outputs/stats/", help="Pasta do CSV e dos heatmaps")
    parser.add_argument("--court", default="assets/court_3x3_half.json", help="Modelo da meia quadra")
    parser.add_argument("--court-margin", type=float, default=0.5, help="Margem (m) em volta da quadra no filtro")
    parser.add_argument("--play-depth", type=float, default=11.0,
                        help="Profundidade (m) da área de jogo a partir da linha de fundo (quadra 3x3 oficial = 11)")
    parser.add_argument("--detector", default="models/detector/rfdetr-m-basketball.pth")
    parser.add_argument("--detector-resolution", type=int, default=576, help="Múltiplo de 32; teste 704/768 para jogadores pequenos")
    parser.add_argument("--confidence", type=float, default=0.5)
    parser.add_argument("--segmenter", default="models/seg/yolo26m-seg.pt")
    parser.add_argument("--teams", choices=["color", "fashionclip"], default="color",
                        help="color: agrupa as cores do próprio jogo (sem treino); fashionclip: modelo treinado")
    parser.add_argument("--team-names", default="Time claro,Time escuro",
                        help="Nomes dos times, na ordem: uniforme mais claro, mais escuro")
    parser.add_argument("--fashionclip", default="fashionclip_trained/best_model")
    parser.add_argument("--start-frame", type=int, default=0, help="Frame inicial (para testar um trecho)")
    parser.add_argument("--max-frames", type=int, default=None, help="Processa no máximo N frames")
    parser.add_argument("--show", action="store_true", help="Mostra o vídeo enquanto processa")
    return parser.parse_args()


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
    grid.add_row("Quadra", f"meia quadra · área de jogo até {args.play_depth:g} m da linha de fundo")
    console.print()
    console.print(Panel(grid, title="[bold]LPB Vision 3x3[/] · análise de partida", title_align="left",
                        border_style="bright_blue", padding=(1, 2)))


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
    output_video = args.output or str(Path("outputs") / f"{Path(args.video).stem}_3x3.mp4")
    Path(output_video).parent.mkdir(parents=True, exist_ok=True)
    teams_check = Path(args.stats_dir) / "teams_check.png"

    print_header(args, team_names)

    with step("Carregando bibliotecas (PyTorch, RF-DETR, YOLO)"):
        import torch
        from src.actions import RuleBasedShootingClassifier, ShootingDetectionStep, ShootingStateManager
        from src.core import CourtFilterStep, DrawStep, VideoProcessor
        from src.detectors.players.classes import PLAYER_CLASS_IDS, REFEREE, TEAM_PLAYER_CLASS_IDS
        from src.detectors.players.detection_step import DetectionStep
        from src.detectors.players.rfdetr_detector import RFDETRDetector
        from src.homography import HalfCourtModel, StaticHomographyStep
        from src.pose import PoseEstimator
        from src.segmentation.player_segmentation import PlayerSegmenter
        from src.stats.player_heatmap_stats import PlayerHeatmapTracker
        from src.stats.stats_step import StatsStep
        from src.teams import (
            CourtTeamCalibrator,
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
        homography_step = StaticHomographyStep(args.calibration, court)
    rms = homography_step.rms_m
    if rms <= GOOD_CALIBRATION_M:
        quality = f"[green]{rms:.2f} m · boa[/]"
    elif rms <= OK_CALIBRATION_M:
        quality = f"[yellow]{rms:.2f} m · aceitável[/]"
    else:
        quality = f"[red]{rms:.2f} m · ruim, refaça a calibração[/]"
    info("Erro", f"{quality}  [dim]({homography_step.n_observations} marcações)[/]")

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
    info("Detector", f"RF-DETR Medium [dim]({Path(args.detector).name})[/]")
    info("Segmentação", f"YOLO26m-seg [dim]({Path(args.segmenter).name})[/]")
    info("Pose", "YOLO11n-pose")

    court_filter = CourtFilterStep(
        play_area_px=court.play_area_px(margin_m=args.court_margin, depth_m=args.play_depth),
        person_class_ids=TEAM_PLAYER_CLASS_IDS | {REFEREE},
    )

    # ------------------------------------------------------------------- times
    if args.teams == "color":
        classifier = TeamClassifierColor()
        with step("Separando os times pelas cores dos uniformes"):
            counts = CourtTeamCalibrator(
                detector=detector,
                segmenter=segmenter,
                court_filter=court_filter,
                homography=homography_step.H,
                player_class_ids=TEAM_PLAYER_CLASS_IDS,
            ).calibrate(args.video, classifier, preview_path=str(teams_check))
        info(team_names[0], f"uniforme claro  [dim]({counts[0]} recortes)[/]", "bold green")
        info(team_names[1], f"uniforme escuro [dim]({counts[1]} recortes)[/]", "bold dark_orange")
    else:
        with step("Carregando o FashionCLIP"):
            classifier = TeamClassifierFashionCLIP(args.fashionclip)
            classifier.fit(crops=[])

    team_assignment = TeamAssignmentStep(
        classifier=classifier,
        segmenter=segmenter,
        vote_manager=TeamVoteManager(),
        player_class_ids=list(TEAM_PLAYER_CLASS_IDS),
        team_names={i: n for i, n in enumerate(team_names)},
    )
    shooting_detection = ShootingDetectionStep(
        pose_estimator=pose_estimator,
        state_manager=ShootingStateManager(classifier=RuleBasedShootingClassifier()),
        player_class_ids=list(PLAYER_CLASS_IDS),
    )
    stats_step = StatsStep(
        tracker=PlayerHeatmapTracker(),
        output_dir=args.stats_dir,
        min_track_seconds=1.0,
        pixels_per_meter=court.px_per_m,
        court_image=court_image,
    )
    stats_step.defer_file_listing = True  # a lista de arquivos sai no resumo final, abaixo

    pipeline = [
        homography_step,
        DetectionStep(detector, use_tracking=True),
        court_filter,
        shooting_detection,
        team_assignment,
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
    ]

    # ----------------------------------------------------------------- vídeo
    console.print()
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
