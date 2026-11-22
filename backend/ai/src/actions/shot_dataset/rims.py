"""Posição do aro por jogo (rims.json).

A câmera dos jogos é parada e há uma cesta só (3x3), então um ponto por
jogo quase sempre basta para recortar o aro ampliado na anotação de
resultado e, depois, para medir a bola em relação ao aro. Quando a
transmissão troca de câmera no meio do vídeo, o aro muda de lugar: o jogo
guarda uma lista de posições, cada uma valendo a partir do seu from_frame
(RimTimeline). O RF-DETR quase não detecta o aro
(ver docs/modelos/arremesso.md), então a posição é confirmada à mão; as
poucas detecções do cache servem só de palpite inicial.
"""

import json
import numpy as np

from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

from ...detectors.players.classes import RIM
from .tracks import GameTracks

# Sem nenhuma detecção de aro: posição típica nos vídeos da LPB (fração de largura/altura)
DEFAULT_RIM_FRACTION = (0.75, 0.255)
MIN_RIM_DETECTIONS = 3
SOURCE_INHERITED = "herdado"   # copiado do trecho de câmera vizinho, ainda não conferido


@dataclass
class RimPosition:
    x: float          # centro do aro, px no frame original
    y: float
    width: float      # largura do aro em px (escala do recorte)
    source: str       # manual, detector, default ou herdado


@dataclass(frozen=True)
class RimTimeline:
    """Posições do aro de um jogo: cada uma vale do seu frame inicial até a próxima."""

    changes: Tuple[Tuple[int, RimPosition], ...]   # (from_frame, aro), ordenado; o primeiro em 0

    @classmethod
    def single(cls, rim: RimPosition) -> "RimTimeline":
        return cls(((0, rim),))

    def at(self, frame: int) -> RimPosition:
        current = self.changes[0][1]
        for start, rim in self.changes:
            if start > frame:
                break
            current = rim
        return current

    def with_take(self, start: int, end: Optional[int], rim: RimPosition) -> "RimTimeline":
        """Novo aro só no trecho de câmera [start, end): de end em diante volta o que valia."""
        start = max(0, int(start))
        # o trecho seguinte continua com o aro que tinha, mas fica como não conferido
        after = None if end is None else replace(self.at(end), source=SOURCE_INHERITED)
        inside = [(s, r) for s, r in self.changes if s < start or (end is not None and s >= end)]
        changes = inside + [(start, rim)]
        if end is not None and not any(s == end for s, _ in changes):
            changes.append((end, after))
        return RimTimeline(tuple(sorted(changes, key=lambda c: c[0])))


def load_rims(path: Union[str, Path]) -> Dict[str, RimTimeline]:
    path = Path(path)
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return {game_id: _timeline_from_json(entry) for game_id, entry in data.items()}


def _timeline_from_json(entry: Union[dict, List[dict]]) -> RimTimeline:
    if isinstance(entry, dict):
        return RimTimeline.single(_from_json(entry))
    changes = []
    for item in entry:
        item = dict(item)
        start = int(item.pop("from_frame", 0))
        changes.append((start, _from_json(item)))
    changes.sort(key=lambda c: c[0])
    if not changes or changes[0][0] != 0:
        raise ValueError(f"rims.json: a primeira posição do aro tem que valer do frame 0 ({entry})")
    return RimTimeline(tuple(changes))


def _from_json(rim: dict) -> RimPosition:
    if "half_size" in rim:
        # primeira versão do --outcome: {x, y, half_size} do recorte quadrado.
        # O recorte da anotação tem 8 larguras de aro de lado (2 * half_size).
        return RimPosition(float(rim["x"]), float(rim["y"]), 2 * float(rim["half_size"]) / 8, "manual")
    return RimPosition(**rim)


def save_rims(path: Union[str, Path], rims: Dict[str, RimTimeline]) -> None:
    """Um objeto por jogo com uma posição só (formato antigo); lista com from_frame se a câmera muda."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {game_id: _timeline_to_json(timeline) for game_id, timeline in sorted(rims.items())}
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def _timeline_to_json(timeline: RimTimeline) -> Union[dict, List[dict]]:
    if len(timeline.changes) == 1:
        return asdict(timeline.changes[0][1])
    return [{"from_frame": start, **asdict(rim)} for start, rim in timeline.changes]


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
