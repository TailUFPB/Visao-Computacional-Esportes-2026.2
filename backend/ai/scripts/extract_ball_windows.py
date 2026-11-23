"""Cache de bola e aro com limiar baixo nas janelas pós-release (data/shooting/ball/<game_id>.npz).

Roda o RF-DETR de novo, com --conf baixo (padrão 0.05), só nos frames de
release - 0,3 s até release + 3 s de cada clipe label=shot, e guarda só
ball, ball-in-basket e rim. É incremental: frames já cobertos são pulados,
então dá para interromper (Ctrl+C grava o que já foi feito) e rodar de novo
depois de anotar mais arremessos. O cache de tracks não é tocado.

Uso:
    uv run python scripts/extract_ball_windows.py                       # todos os jogos com arremessos
    uv run python scripts/extract_ball_windows.py --games LPB1_Jogo4 --video-dir videos
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import List, Optional

# scripts/ esta fora do PYTHONPATH default — adiciona a raiz do projeto.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.core.console import silence_library_noise

silence_library_noise()

import cv2
import numpy as np

from src.actions.shot_dataset import (
    LABEL_SHOT,
    BallDetections,
    GameTracks,
    ShotDatasetLayout,
    frames_to_cover,
    load_clips,
)
from src.core.console import console, info, step
from src.core.progress import progress_bar
from src.detectors.players.rfdetr_detector import RFDETRDetector

silence_library_noise()

SAVE_EVERY = 600    # frames: grava no meio do jogo para não perder trabalho


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset-dir", type=Path, default=ShotDatasetLayout().root)
    parser.add_argument("--games", nargs="*", default=None, help="Padrão: todos os jogos com clipes shot.")
    parser.add_argument("--video-dir", type=Path, default=Path("videos"),
                        help="Procura o vídeo por nome aqui, se o caminho gravado no cache não existir.")
    parser.add_argument("--weights", type=Path, default=Path("models/detector/rfdetr-m-basketball.pth"))
    parser.add_argument("--conf", type=float, default=0.05)
    return parser.parse_args()


def resolve_video(tracks: GameTracks, video_dir: Optional[Path]) -> Optional[Path]:
    path = Path(tracks.video_path)
    if path.exists():
        return path
    if video_dir is not None and (video_dir / path.name).exists():
        return video_dir / path.name
    return None


def runs(frames: List[int]) -> List[List[int]]:
    """Agrupa frames ordenados em trechos contínuos (um seek por trecho)."""
    out: List[List[int]] = []
    for f in frames:
        if out and f == out[-1][-1] + 1:
            out[-1].append(f)
        else:
            out.append([f])
    return out


def main() -> int:
    args = parse_args()
    layout = ShotDatasetLayout(args.dataset_dir)
    clips = load_clips(layout.clips_csv)
    games = args.games or sorted({c.game_id for c in clips if c.label == LABEL_SHOT})

    console.rule("[bold]Cache de bola e aro nas janelas pós-release")
    info("limiar", f"{args.conf}")
    info("destino", str(layout.ball_dir))

    plan = []
    for game_id in games:
        tracks = GameTracks.load(layout.tracks_path(game_id))
        video = resolve_video(tracks, args.video_dir)
        path = layout.ball_path(game_id)
        cache = BallDetections.load(path) if path.exists() else BallDetections.empty(
            game_id, args.conf, str(args.weights))
        if path.exists() and abs(cache.conf_threshold - args.conf) > 1e-9:
            console.print(f"[red]✘[/] {game_id}: cache com conf {cache.conf_threshold}, pedido {args.conf} "
                          "(apague o arquivo para refazer)")
            continue
        if video is None:
            console.print(f"[yellow]![/] {game_id}: vídeo {tracks.video_path} não encontrado (use --video-dir); pulado")
            continue
        cap = cv2.VideoCapture(str(video))
        n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        # Outra versão do vídeo com o mesmo nome (outros cortes) desalinha a bola dos arremessos sem erro nenhum
        n_cache = int(tracks.frame_ids.max()) + 1
        if n_frames != n_cache:
            console.print(f"[red]✘[/] {game_id}: {video} tem {n_frames} frames e o cache {n_cache}; "
                          "não é o vídeo do cache, pulado")
            continue
        # a janela do último arremesso pode passar do fim do vídeo
        todo = sorted(f for f in frames_to_cover(clips, game_id, tracks.fps) - set(cache.covered_frames.tolist())
                      if f < n_frames)
        info(game_id, f"{len(todo)} frames a processar")
        if todo:
            plan.append((game_id, video, path, cache, todo))

    if not plan:
        console.print("[green]✔[/] nada a fazer.")
        return 0

    with step("Carregando o RF-DETR"):
        detector = RFDETRDetector(weights_path=str(args.weights), confidence=args.conf)

    interrupted = False
    with progress_bar("bola") as progress:
        for game_id, video, path, cache, todo in plan:
            task = progress.add_task(game_id, total=len(todo))
            cap = cv2.VideoCapture(str(video))
            done_frames: List[int] = []
            dets: List[list] = []
            start = time.perf_counter()
            try:
                for run in runs(todo):
                    cap.set(cv2.CAP_PROP_POS_FRAMES, run[0])
                    for frame_id in run:
                        ok, image = cap.read()
                        if not ok:
                            break
                        dets.extend(d + [frame_id] for d in detector.detect(image))
                        done_frames.append(frame_id)
                        progress.advance(task)
                        if len(done_frames) % SAVE_EVERY == 0:
                            cache.extend(done_frames, dets)
                            cache.save(path)
                            done_frames, dets = [], []
            except KeyboardInterrupt:
                interrupted = True
            cap.release()
            cache.extend(done_frames, dets)
            cache.save(path)
            n = np.bincount(cache.class_ids, minlength=11)
            progress.console.print(
                f"[bold green]✔[/] {game_id}: {len(cache.covered_frames)} frames, ball {n[0]}, "
                f"ball-in-basket {n[1]}, rim {n[10]} [dim]({(time.perf_counter() - start) / 60:.1f} min)[/]")
            if interrupted:
                progress.console.print("[bold red]✘[/] interrompido: o que já foi feito está gravado.")
                return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
