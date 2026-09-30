"""Extrai o cache de detecção + track + pose de um jogo (etapa 1 do dataset de arremessos).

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

Uso:
    uv run python scripts/extract_shot_tracks.py --video videos/Jogo11_IMPERIAL_vs_MNC.mp4 --game-id LPB1_Jogo11
    uv run python scripts/extract_shot_tracks.py --video videos/x.mp4 --game-id LPB1_Jogo11 --debug-video outputs/LPB1_Jogo11_ids.mp4
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

# scripts/ esta fora do PYTHONPATH default — adiciona a raiz do projeto.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2

from src.actions import RuleBasedShootingClassifier, ShootingDetectionStep, ShootingStateManager
from src.actions.shot_dataset import ShotDatasetLayout, TrackRecorderStep
from src.core.draw_step import DrawStep
from src.core.frame_data import FrameData
from src.detectors.players.classes import CLASS_NAMES
from src.detectors.players.detection_step import DetectionStep
from src.detectors.players.rfdetr_detector import RFDETRDetector
from src.pose import DEFAULT_POSE_WEIGHTS, PoseEstimator
from src.trackers.bytetrack_tracker import ByteTrackTracker
from src.trackers.tracking_step import TrackingStep


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--game-id", required=True, help="Id do jogo (ex.: LPB1_Jogo11).")
    parser.add_argument("--dataset-dir", type=Path, default=ShotDatasetLayout().root)
    parser.add_argument("--weights", type=Path, default=Path("models/detector/rfdetr-m-basketball.pth"))
    parser.add_argument("--conf", type=float, default=0.5)
    parser.add_argument("--pose-weights", type=Path, default=Path(DEFAULT_POSE_WEIGHTS))
    parser.add_argument("--max-frames", type=int, default=0, help="0 = vídeo inteiro.")
    parser.add_argument(
        "--debug-video", type=Path, default=None,
        help="Vídeo com os IDs de track DESTA extração — use para anotar arremessos perdidos (source=manual).",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    layout = ShotDatasetLayout(args.dataset_dir)
    out_path = layout.tracks_path(args.game_id)
    if out_path.exists() and not args.overwrite:
        print(f"ERROR: {out_path} já existe (use --overwrite).", file=sys.stderr)
        return 1

    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        print(f"ERROR: nao foi possivel abrir {args.video}", file=sys.stderr)
        return 1
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if args.max_frames > 0:
        total = min(total, args.max_frames)

    detector = RFDETRDetector(weights_path=str(args.weights), confidence=args.conf)
    detector.class_names = CLASS_NAMES
    recorder = TrackRecorderStep(args.game_id, str(args.video), fps)
    pipeline = [
        DetectionStep(detector),
        TrackingStep(ByteTrackTracker(frame_rate=int(round(fps)))),
        ShootingDetectionStep(
            pose_estimator=PoseEstimator(weights_path=str(args.pose_weights)),
            state_manager=ShootingStateManager(RuleBasedShootingClassifier()),
            min_crop_height_px=0,
        ),
        recorder,
    ]

    writer = None
    if args.debug_video:
        pipeline.append(DrawStep(draw_segmentation=False, minimap_image_path=None, draw_poses=True))
        args.debug_video.parent.mkdir(parents=True, exist_ok=True)
        width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        writer = cv2.VideoWriter(str(args.debug_video), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

    print(f"[*] {args.game_id}: {args.video} ({total} frames @ {fps:.1f} fps) -> {out_path}", flush=True)
    start = time.perf_counter()
    frame_id = 0
    while frame_id < total:
        ok, frame = cap.read()
        if not ok:
            break
        data = FrameData(frame_id=frame_id, image=frame, fps=fps)
        for step in pipeline:
            data = step.process(data)
        if writer is not None:
            writer.write(data.image)
        frame_id += 1
        if frame_id % 300 == 0 or frame_id == total:
            elapsed = time.perf_counter() - start
            # flush: com a saída redirecionada para um log, o progresso aparece na hora
            print(f"    frame {frame_id}/{total} ({frame_id / elapsed:.1f} fps, "
                  f"~{(total - frame_id) / max(frame_id / elapsed, 1e-6) / 60:.0f} min restantes)",
                  flush=True)

    cap.release()
    if writer is not None:
        writer.release()

    tracks = recorder.build()
    tracks.save(out_path)
    n_tracks = len(set(tracks.track_ids.tolist()) - {-1})
    print(f"[*] {len(tracks)} detecções, {n_tracks} tracks, {frame_id} frames -> {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
