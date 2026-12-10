"""Trocas de câmera no vídeo de um jogo (camera_cuts.json).

A transmissão às vezes troca de câmera (ou de zoom) no meio do jogo e o
aro muda de lugar na imagem. Cada troca é um corte seco: a faixa de cima
do frame (arquibancada, placas, tabela) muda de uma vez entre dois frames
seguidos, coisa que jogador correndo não faz. Os cortes dividem o vídeo em
trechos, e cada trecho tem o seu aro (RimTimeline em rims.py).

Achar os cortes lê o vídeo inteiro (~40 s num jogo de 10 min), então o
resultado fica em cache por jogo.
"""

import json
from pathlib import Path
from typing import Dict, List, Optional, Union

import cv2
import numpy as np

# diferença média (0-255) da faixa de cima entre frames seguidos. Num corte
# fica perto de 50; com o jogo correndo, abaixo de 6.
CUT_THRESHOLD = 25.0
TOP_FRACTION = 1 / 3
SIGNATURE_SIZE = (160, 30)


def frame_signature(frame: np.ndarray) -> np.ndarray:
    top = frame[: max(1, int(frame.shape[0] * TOP_FRACTION))]
    small = cv2.resize(top, SIGNATURE_SIZE, interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)


def is_cut(previous: np.ndarray, current: np.ndarray, threshold: float = CUT_THRESHOLD) -> bool:
    return float(np.abs(current - previous).mean()) > threshold


def find_camera_cuts(video_path: Union[str, Path], threshold: float = CUT_THRESHOLD) -> List[int]:
    """Frames em que começa uma câmera nova (o primeiro frame depois do corte)."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"não abriu o vídeo {video_path}")
    cuts: List[int] = []
    previous: Optional[np.ndarray] = None
    frame_id = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            signature = frame_signature(frame)
            if previous is not None and is_cut(previous, signature, threshold):
                cuts.append(frame_id)
            previous, frame_id = signature, frame_id + 1
    finally:
        cap.release()
    return cuts


def load_cuts(path: Union[str, Path]) -> Dict[str, List[int]]:
    path = Path(path)
    if not path.exists():
        return {}
    return {game: [int(f) for f in cuts] for game, cuts in json.loads(path.read_text(encoding="utf-8")).items()}


def save_cuts(path: Union[str, Path], cuts: Dict[str, List[int]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(dict(sorted(cuts.items())), indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def take_bounds(cuts: List[int], frame: int) -> "tuple[int, Optional[int]]":
    """Trecho de câmera que contém frame: (primeiro frame, primeiro frame do próximo trecho ou None)."""
    start = max((c for c in cuts if c <= frame), default=0)
    end = min((c for c in cuts if c > frame), default=None)
    return start, end
