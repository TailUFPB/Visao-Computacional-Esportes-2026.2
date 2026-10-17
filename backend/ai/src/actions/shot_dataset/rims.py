"""Posição do aro por jogo (rims.json).

A câmera dos jogos é parada e há uma cesta só (3x3), então um ponto por
jogo basta para recortar o aro ampliado na anotação de resultado e, depois,
para medir a bola em relação ao aro. O RF-DETR quase não detecta o aro
(ver docs/modelos/arremesso.md), então a posição é confirmada à mão; as
poucas detecções do cache servem só de palpite inicial.
"""

import json
import numpy as np

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Union

from ...detectors.players.classes import RIM
from .tracks import GameTracks

# Sem nenhuma detecção de aro: posição típica nos vídeos da LPB (fração de largura/altura)
DEFAULT_RIM_FRACTION = (0.75, 0.255)
MIN_RIM_DETECTIONS = 3


@dataclass
class RimPosition:
    x: float          # centro do aro, px no frame original
    y: float
    width: float      # largura do aro em px (escala do recorte)
    source: str       # manual, detector ou default


def load_rims(path: Union[str, Path]) -> Dict[str, RimPosition]:
    path = Path(path)
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return {game_id: _from_json(rim) for game_id, rim in data.items()}


def _from_json(rim: dict) -> RimPosition:
    if "half_size" in rim:
        # primeira versão do --outcome: {x, y, half_size} do recorte quadrado.
        # O recorte da anotação tem 8 larguras de aro de lado (2 * half_size).
        return RimPosition(float(rim["x"]), float(rim["y"]), 2 * float(rim["half_size"]) / 8, "manual")
    return RimPosition(**rim)


def save_rims(path: Union[str, Path], rims: Dict[str, RimPosition]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {game_id: asdict(rim) for game_id, rim in sorted(rims.items())}
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def guess_rim(tracks: GameTracks) -> RimPosition:
    """Palpite: mediana das detecções de aro do cache, ou a posição típica da LPB."""
    height, width = tracks.frame_size
    boxes = tracks.boxes[tracks.class_ids == RIM]
    if len(boxes) >= MIN_RIM_DETECTIONS:
        x1, y1, x2, y2 = np.median(boxes, axis=0)
        return RimPosition(float((x1 + x2) / 2), float((y1 + y2) / 2), float(x2 - x1), "detector")
    return _default_rim(width, height)


def _default_rim(width: int, height: int) -> RimPosition:
    fx, fy = DEFAULT_RIM_FRACTION
    # aro de ~20 px num vídeo 640x360
    return RimPosition(fx * width, fy * height, width / 32, "default")
