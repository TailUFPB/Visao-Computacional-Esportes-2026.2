"""Extrai um frame de referência da quadra vazia a partir de um vídeo de câmera fixa.

Com a câmera parada, a mediana pixel a pixel de vários frames espalhados no
tempo remove quem se move (jogadores, bola, árbitros) e deixa só a quadra.
Esse frame é a base para calibrar a homografia sem gente cobrindo as linhas.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


DEFAULT_SAMPLE_COUNT = 30
REFERENCE_FRAMES_DIR = Path("frames/homography")


def sample_frame_indices(
    frame_count: int,
    fps: float,
    sample_count: int = DEFAULT_SAMPLE_COUNT,
    start_seconds: float = 0.0,
    end_seconds: float | None = None,
) -> list[int]:
    """Índices igualmente espaçados dentro do intervalo [start, end) do vídeo."""
    if frame_count <= 0:
        raise ValueError("O vídeo não informa a quantidade de frames.")
    if sample_count < 1:
        raise ValueError("sample_count deve ser pelo menos 1.")

    fps = fps if fps > 0 else 30.0
    first = max(0, int(round(start_seconds * fps)))
    last = frame_count if end_seconds is None else int(round(end_seconds * fps))
    last = min(last, frame_count)
    if first >= last:
        raise ValueError(
            f"Intervalo vazio: início {start_seconds}s, fim {end_seconds}s, "
            f"vídeo com {frame_count / fps:.1f}s."
        )

    indices = np.linspace(first, last - 1, num=min(sample_count, last - first))
    return sorted({int(round(index)) for index in indices})


def extract_median_frame(
    video_path: Path,
    sample_count: int = DEFAULT_SAMPLE_COUNT,
    start_seconds: float = 0.0,
    end_seconds: float | None = None,
) -> np.ndarray:
    """Retorna a mediana de ``sample_count`` frames espalhados no intervalo."""
    if not video_path.is_file():
        raise FileNotFoundError(f"Vídeo não encontrado: {video_path}")

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise ValueError(f"Não foi possível abrir o vídeo: {video_path}")

    try:
        indices = sample_frame_indices(
            int(capture.get(cv2.CAP_PROP_FRAME_COUNT)),
            capture.get(cv2.CAP_PROP_FPS),
            sample_count,
            start_seconds,
            end_seconds,
        )
        frames = []
        for index in indices:
            capture.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = capture.read()
            if ok:
                frames.append(frame)
    finally:
        capture.release()

    if not frames:
        raise ValueError(f"Nenhum frame pôde ser lido de {video_path}")
    return np.median(np.stack(frames), axis=0).astype(np.uint8)


def reference_frame_path(video_path: Path, frames_dir: Path = REFERENCE_FRAMES_DIR) -> Path:
    """Caminho padrão onde o frame mediano de um vídeo fica salvo."""
    return frames_dir / f"{video_path.stem}_median.png"


def load_or_extract_reference_frame(
    video_path: Path,
    output_path: Path | None = None,
    sample_count: int = DEFAULT_SAMPLE_COUNT,
    start_seconds: float = 0.0,
    end_seconds: float | None = None,
    refresh: bool = False,
) -> tuple[Path, bool]:
    """Reaproveita o frame salvo ou extrai um novo. Retorna (caminho, extraiu_agora)."""
    output_path = output_path or reference_frame_path(video_path)
    if output_path.is_file() and not refresh:
        return output_path, False

    frame = extract_median_frame(video_path, sample_count, start_seconds, end_seconds)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    # imencode + tofile aceita caminhos com acento no Windows (cv2.imwrite não).
    ok, buffer = cv2.imencode(output_path.suffix or ".png", frame)
    if not ok:
        raise ValueError(f"Não foi possível codificar o frame em {output_path}")
    buffer.tofile(str(output_path))
    return output_path, True
