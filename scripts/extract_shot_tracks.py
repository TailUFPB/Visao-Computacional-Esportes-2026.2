"""Extrai o cache de detecção + track + pose de um ou mais jogos (etapa 1 do dataset de arremessos).

Roda RF-DETR + ByteTrack + YOLO-pose uma vez por vídeo e grava
data/shooting/tracks/<game_id>.npz. Todas as etapas seguintes (candidatos,
treino, avaliação) só fazem replay desse cache.

A pose é estimada em TODOS os jogadores (min_crop_height_px=0): o limiar
de altura mínima da produção é aplicado no replay, então pode ser ajustado
sem reextrair.

O game_id identifica o JOGO, não o arquivo: o mesmo jogo aparece em mais de
uma pasta do Drive (bruto, "partidas_limpas", "Limpos"). Use o mesmo id para
todas as cópias, senão o split por jogo vaza. Padrão sugerido:
LPB<torneio>_Jogo<n> (ex.: LPB1_Jogo11).

Vários jogos de uma vez (os modelos são carregados uma só vez): repita
--job GAME_ID=VIDEO ou passe --queue com um GAME_ID=VIDEO por linha. Jogos
que já têm cache são pulados (a menos que --overwrite).

Uso:
    uv run python scripts/extract_shot_tracks.py --video videos/Jogo11_IMPERIAL_vs_MNC.mp4 --game-id LPB1_Jogo11
    uv run python scripts/extract_shot_tracks.py --video videos/x.mp4 --game-id LPB1_Jogo11 --debug-video outputs/LPB1_Jogo11_ids.mp4
    uv run python scripts/extract_shot_tracks.py --queue fila.txt --debug-dir outputs/shooting
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

# scripts/ esta fora do PYTHONPATH default — adiciona a raiz do projeto.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.core.console import silence_library_noise

silence_library_noise()

import cv2
import torch
from rich.progress import (
    BarColumn, MofNCompleteColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn, TimeRemainingColumn,
)
from rich.table import Table

from src.actions import RuleBasedShootingClassifier, ShootingDetectionStep, ShootingStateManager
from src.actions.shot_dataset import ShotDatasetLayout, TrackRecorderStep
from src.core.console import console, info, step
from src.core.draw_step import DrawStep
from src.core.frame_data import FrameData
from src.detectors.players.classes import CLASS_NAMES
from src.detectors.players.detection_step import DetectionStep
from src.detectors.players.rfdetr_detector import RFDETRDetector
from src.pose import DEFAULT_POSE_WEIGHTS, PoseEstimator
from src.trackers.bytetrack_tracker import ByteTrackTracker
from src.trackers.tracking_step import TrackingStep

# o rf-detr reconfigura o próprio logger no import
silence_library_noise()


@dataclass
class Job:
    game_id: str
    video: Path
    debug_video: Optional[Path] = None


@dataclass
class JobResult:
    game_id: str
    status: str
    frames: int = 0
    detections: int = 0
    tracks: int = 0
    seconds: float = 0.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--video", type=Path, default=None)
    parser.add_argument("--game-id", default=None, help="Id do jogo (ex.: LPB1_Jogo11).")
    parser.add_argument("--job", action="append", default=[], metavar="GAME_ID=VIDEO",
                        help="Um jogo da fila; pode repetir.")
    parser.add_argument("--queue", type=Path, default=None,
                        help="Arquivo com um GAME_ID=VIDEO por linha (# comenta).")
    parser.add_argument("--dataset-dir", type=Path, default=ShotDatasetLayout().root)
    parser.add_argument("--weights", type=Path, default=Path("models/detector/rfdetr-m-basketball.pth"))
    parser.add_argument("--conf", type=float, default=0.5)
    parser.add_argument("--pose-weights", type=Path, default=Path(DEFAULT_POSE_WEIGHTS))
    parser.add_argument("--max-frames", type=int, default=0, help="0 = vídeo inteiro.")
    parser.add_argument(
        "--debug-video", type=Path, default=None,
        help="Vídeo com os IDs de track DESTA extração — use para anotar arremessos perdidos (source=manual).",
    )
    parser.add_argument("--debug-dir", type=Path, default=None,
                        help="Na fila: grava <dir>/<game_id>_ids.mp4 para cada jogo.")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def _parse_job(text: str) -> Job:
    game_id, sep, video = text.partition("=")
    if not sep or not game_id.strip() or not video.strip():
        raise SystemExit(f"job inválido (esperado GAME_ID=VIDEO): {text!r}")
    return Job(game_id.strip(), Path(video.strip()))


def collect_jobs(args: argparse.Namespace) -> List[Job]:
    jobs: List[Job] = []
    if args.video or args.game_id:
        if not (args.video and args.game_id):
            raise SystemExit("--video e --game-id andam juntos.")
        jobs.append(Job(args.game_id, args.video, args.debug_video))
    jobs += [_parse_job(text) for text in args.job]
    if args.queue:
        for line in args.queue.read_text(encoding="utf-8").splitlines():
            line = line.split("#", 1)[0].strip()
            if line:
                jobs.append(_parse_job(line))
    if not jobs:
        raise SystemExit("nada a extrair: use --video/--game-id, --job ou --queue.")
    if args.debug_dir:
        for job in jobs:
            job.debug_video = job.debug_video or args.debug_dir / f"{job.game_id}_ids.mp4"
    return jobs


def _frame_progress() -> Progress:
    return Progress(
        SpinnerColumn(),
        TextColumn("[bold cyan]{task.description:<12}[/]"),
        BarColumn(bar_width=None),
        MofNCompleteColumn(),
        TextColumn("[magenta]{task.fields[rate]}[/]"),
        TimeElapsedColumn(),
        TextColumn("[dim]restam[/]"),
        TimeRemainingColumn(),
        console=console,
    )


def extract_game(job: Job, detector, pose: PoseEstimator, out_path: Path, max_frames: int,
                 progress: Progress, task) -> JobResult:
    cap = cv2.VideoCapture(str(job.video))
    if not cap.isOpened():
        return JobResult(job.game_id, "vídeo não abre")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if max_frames > 0:
        total = min(total, max_frames)

    recorder = TrackRecorderStep(job.game_id, str(job.video), fps)
    pipeline = [
        DetectionStep(detector),
        TrackingStep(ByteTrackTracker(frame_rate=int(round(fps)))),
        ShootingDetectionStep(
            pose_estimator=pose,
            state_manager=ShootingStateManager(RuleBasedShootingClassifier()),
            min_crop_height_px=0,
        ),
        recorder,
    ]
    writer = None
    if job.debug_video:
        pipeline.append(DrawStep(draw_segmentation=False, minimap_image_path=None, draw_poses=True))
        job.debug_video.parent.mkdir(parents=True, exist_ok=True)
        width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        writer = cv2.VideoWriter(str(job.debug_video), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

    progress.reset(task, total=total, completed=0, rate="")
    progress.update(task, description=job.game_id)
    start = time.perf_counter()
    frame_id = 0
    while frame_id < total:
        ok, frame = cap.read()
        if not ok:
            break
        data = FrameData(frame_id=frame_id, image=frame, fps=fps)
        for pipeline_step in pipeline:
            data = pipeline_step.process(data)
        if writer is not None:
            writer.write(data.image)
        frame_id += 1
        if frame_id % 15 == 0 or frame_id == total:
            progress.update(task, completed=frame_id, rate=f"{frame_id / (time.perf_counter() - start):5.1f} fps")

    cap.release()
    if writer is not None:
        writer.release()

    tracks = recorder.build()
    tracks.save(out_path)
    return JobResult(
        job.game_id, "ok", frame_id, len(tracks), len(set(tracks.track_ids.tolist()) - {-1}),
        time.perf_counter() - start,
    )


def _summary(results: List[JobResult]) -> Table:
    table = Table(title="Resumo", title_justify="left", title_style="bold")
    for column, justify in (("jogo", "left"), ("status", "left"), ("frames", "right"),
                            ("detecções", "right"), ("tracks", "right"), ("tempo", "right"), ("fps", "right")):
        table.add_column(column, justify=justify)
    for r in results:
        style = "green" if r.status == "ok" else "yellow" if r.status.startswith("pulado") else "red"
        fps = f"{r.frames / r.seconds:.1f}" if r.seconds else "-"
        tempo = f"{r.seconds / 60:.1f} min" if r.seconds else "-"
        table.add_row(r.game_id, f"[{style}]{r.status}[/]", str(r.frames or "-"), str(r.detections or "-"),
                      str(r.tracks or "-"), tempo, fps)
    return table


def main() -> int:
    args = parse_args()
    jobs = collect_jobs(args)
    layout = ShotDatasetLayout(args.dataset_dir)

    console.rule("[bold]Extração do cache de arremessos")
    device = f"GPU {torch.cuda.get_device_name(0)}" if torch.cuda.is_available() else "CPU (sem CUDA: bem mais lento)"
    info("dispositivo", device, "bold green" if torch.cuda.is_available() else "bold yellow")
    info("destino", str(layout.root / "tracks"))
    info("fila", f"{len(jobs)} jogo(s)")

    queue = Table(show_header=True, header_style="bold", box=None, padding=(0, 2))
    queue.add_column("#", justify="right", style="dim")
    queue.add_column("jogo", style="cyan")
    queue.add_column("vídeo")
    queue.add_column("frames", justify="right")
    queue.add_column("duração", justify="right")
    queue.add_column("situação")
    pending: List[Job] = []
    results: List[JobResult] = []
    for i, job in enumerate(jobs, 1):
        cap = cv2.VideoCapture(str(job.video))
        opened = cap.isOpened()
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if opened else 0
        fps = (cap.get(cv2.CAP_PROP_FPS) or 30.0) if opened else 30.0
        cap.release()
        if args.max_frames > 0:
            n = min(n, args.max_frames)
        exists = layout.tracks_path(job.game_id).exists()
        if not opened:
            status = "[red]vídeo não encontrado[/]"
            results.append(JobResult(job.game_id, "vídeo não encontrado"))
        elif exists and not args.overwrite:
            status = "[yellow]já tem cache (pula)[/]"
            results.append(JobResult(job.game_id, "pulado (já tem cache)"))
        else:
            status = "[green]na fila[/]"
            pending.append(job)
        queue.add_row(str(i), job.game_id, job.video.name, str(n or "-"),
                      f"{n / fps / 60:.1f} min" if n else "-", status)
    console.print(queue)

    if not pending:
        console.print(_summary(results))
        return 0

    with step("Carregando detector e pose"):
        detector = RFDETRDetector(weights_path=str(args.weights), confidence=args.conf)
        detector.class_names = CLASS_NAMES
        pose = PoseEstimator(weights_path=str(args.pose_weights))

    with _frame_progress() as progress:
        overall = progress.add_task("jogos", total=len(pending), rate="")
        frames_task = progress.add_task("", total=None, rate="")
        for job in pending:
            out_path = layout.tracks_path(job.game_id)
            try:
                result = extract_game(job, detector, pose, out_path, args.max_frames, progress, frames_task)
            except KeyboardInterrupt:
                results.append(JobResult(job.game_id, "interrompido"))
                progress.console.print(f"[bold red]✘[/] {job.game_id} interrompido (cache não gravado)")
                break
            except Exception as exc:  # um jogo com problema não derruba a fila
                result = JobResult(job.game_id, f"erro: {exc}")
            results.append(result)
            if result.status == "ok":
                progress.console.print(
                    f"[bold green]✔[/] {job.game_id}: {result.frames} frames, {result.tracks} tracks "
                    f"[dim]({result.seconds / 60:.1f} min, {result.frames / result.seconds:.1f} fps)[/]"
                )
            else:
                progress.console.print(f"[bold red]✘[/] {job.game_id}: {result.status}")
            progress.advance(overall)

    console.print(_summary(results))
    return 0 if all(r.status == "ok" or r.status.startswith("pulado") for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
