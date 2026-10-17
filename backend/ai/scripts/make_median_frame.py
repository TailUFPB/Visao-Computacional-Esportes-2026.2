"""Gera um frame de mediana temporal a partir dos trechos de um jogo.

Com a câmera fixa, a mediana de frames espaçados no tempo apaga os jogadores
e reduz o ruído de compressão: sobra só a quadra, com as linhas mais nítidas
do que em qualquer frame isolado. É a imagem usada para marcar/refinar a
homografia dos vídeos da LPB.

Exemplo:
    python scripts/make_median_frame.py --clips-dir "<pasta com trecho_XX.mp4>" --output videos/Jogo11_mediana.png
"""

import argparse
import glob
import os

import cv2
import numpy as np


def read_video_frames(path: str, step_s: float, max_frames: int) -> list:
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = []
    for idx in range(0, total, max(1, int(round(step_s * fps)))):
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
        if len(frames) >= max_frames:
            break
    cap.release()
    return frames


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--clips-dir", required=True, help="Pasta com os trechos .mp4 do jogo")
    p.add_argument("--output", required=True, help="PNG de saída")
    p.add_argument("--max-clips", type=int, default=12, help="Quantos trechos usar (os mais longos)")
    p.add_argument("--step", type=float, default=2.0, help="Intervalo entre frames amostrados, em segundos")
    p.add_argument("--max-per-clip", type=int, default=30)
    args = p.parse_args()

    clips = sorted(glob.glob(os.path.join(args.clips_dir, "*.mp4")), key=os.path.getsize, reverse=True)
    clips = clips[: args.max_clips]
    if not clips:
        raise SystemExit(f"Nenhum .mp4 em {args.clips_dir}")

    frames = []
    for clip in clips:
        got = read_video_frames(clip, args.step, args.max_per_clip)
        print(f"  {os.path.basename(clip)}: {len(got)} frames")
        frames.extend(got)

    stack = np.stack(frames)
    median = np.median(stack, axis=0).astype(np.uint8)
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    # imwrite falha com acento no caminho no Windows; grava via imencode + tofile
    cv2.imencode(".png", median)[1].tofile(args.output)
    print(f"Mediana de {len(frames)} frames salva em {args.output} ({median.shape[1]}x{median.shape[0]})")


if __name__ == "__main__":
    main()
