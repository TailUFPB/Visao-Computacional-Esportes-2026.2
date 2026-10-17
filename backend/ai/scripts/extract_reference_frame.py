"""Extrai um frame de referência de um vídeo, para marcar os pontos da homografia.

Por padrão calcula a mediana de vários frames espalhados pelo vídeo: quem se
mexe (jogadores, árbitro, público) desaparece e sobram o piso e as linhas, que
é o que interessa para marcar. Com --frame N salva o frame N sem mediana.

Exemplos:
    python scripts/extract_reference_frame.py --video videos/Jogo1_ICP_vs_JICS.mp4
    python scripts/extract_reference_frame.py --video videos/Jogo1_ICP_vs_JICS.mp4 --frame 2700
"""

import argparse
from pathlib import Path

import cv2
import numpy as np


def median_frame(video_path: str, samples: int) -> np.ndarray:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise SystemExit(f"[ERRO] Não foi possível abrir o vídeo: {video_path}")

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = []
    for index in np.linspace(0, max(total - 1, 0), samples, dtype=int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
        ok, frame = cap.read()
        if ok:
            frames.append(frame)
    cap.release()

    if not frames:
        raise SystemExit(f"[ERRO] Nenhum frame lido de {video_path}")
    print(f"[*] {len(frames)} frames amostrados de {total}")
    return np.median(np.stack(frames), axis=0).astype(np.uint8)


def single_frame(video_path: str, frame_index: int) -> np.ndarray:
    cap = cv2.VideoCapture(video_path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise SystemExit(f"[ERRO] Não foi possível ler o frame {frame_index}")
    return frame


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--video", required=True)
    p.add_argument("--output", default=None, help="Padrão: videos/<nome_do_video>_ref.png")
    p.add_argument("--samples", type=int, default=41, help="Frames usados na mediana")
    p.add_argument("--frame", type=int, default=None, help="Salva este frame, sem mediana")
    args = p.parse_args()

    image = single_frame(args.video, args.frame) if args.frame is not None \
        else median_frame(args.video, args.samples)

    output = Path(args.output) if args.output else Path(args.video).with_name(Path(args.video).stem + "_ref.png")
    # cv2.imwrite falha com caminhos com acento no Windows; grava via NumPy
    ok, buffer = cv2.imencode(".png", image)
    if not ok:
        raise SystemExit("[ERRO] Falha ao codificar a imagem")
    buffer.tofile(str(output))
    print(f"[*] Frame de referência salvo em {output} ({image.shape[1]}x{image.shape[0]})")


if __name__ == "__main__":
    main()
