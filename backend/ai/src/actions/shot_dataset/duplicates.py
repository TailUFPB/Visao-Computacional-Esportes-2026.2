"""Lances rotulados duas vezes: o mesmo arremesso (ou rebote) em dois clipes do jogo.

Quatro casos, do mais claro ao que pede o olho do anotador:

- linha repetida: o mesmo clip_id duas vezes no CSV (fontes que se somaram);
- mesmo jogador: o mesmo track com releases a poucos frames;
- caixa sobreposta: dois tracks na mesma pessoa (fantasma do detector ou
  troca de ID). As caixas se cobrem (IoU >= ID_SWITCH_IOU);
- vizinho: outro jogador perto, quase sempre o defensor colado em quem
  arremessou. Só vendo o vídeo para saber qual é o real.

Os três primeiros saem do CSV (rotular "não" ensinaria que a caixa de quem
arremessou "não arremessa"). No vizinho, o defensor vira "não" pelo
anotador: é um negativo válido, como no --defender-negatives.

Rebote: dois jogadores disputando a bola se encostam e o tracker troca as
caixas por alguns frames. Ao longo da janela as caixas mal se cobrem, mas
no instante marcado as duas estão em quem pegou a bola, e os dois clipes
mostram o mesmo rebote. Por isso, no rebote, a sobreposição é medida no
instante marcado de cada clipe (overlap_at_moment), não na janela.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Set, Tuple, Union

import numpy as np

from .clips import LABEL_PENDING, LABEL_REBOUND, LABEL_SHOT, NO_RIM_FRAME, OUTCOME_PENDING, SOURCE_MANUAL, Clip
from .diagnostics import ID_SWITCH_IOU, box_iou, box_near
from .tracks import GameTracks

KIND_EXACT = "linha repetida"
KIND_SAME_TRACK = "mesmo jogador"
KIND_OVERLAP = "caixa sobreposta"
KIND_NEIGHBOR = "vizinho"
REMOVABLE_KINDS = (KIND_SAME_TRACK, KIND_OVERLAP)

DEFAULT_WINDOW_S = 2.0
# Releases mais longe que isso podem ser dois arremessos do mesmo jogador
# (errou, pegou o rebote e arremessou de novo): sem o mesmo frame de aro, só revisando.
SAME_SHOT_MAX_GAP_S = 0.5
SAME_RIM_MAX_GAP_FRAMES = 10
MOMENT_TOLERANCE_FRAMES = 2   # caixa do track até 2 frames do instante marcado
AUDITED_LABELS = (LABEL_SHOT, LABEL_REBOUND)


@dataclass(frozen=True)
class DuplicateShot:
    keep: Clip          # o clipe que parece ser o real
    other: Clip         # o duplicado (ou, no vizinho, o provável defensor)
    kind: str
    gap_frames: int
    iou: float
    removable: bool     # dá para tirar o "other" sem ver o vídeo


def track_lengths(tracks: GameTracks) -> Dict[int, int]:
    ids, counts = np.unique(tracks.track_ids, return_counts=True)
    return {int(i): int(n) for i, n in zip(ids, counts)}


def keep_priority(clip: Clip, lengths: Dict[int, int]) -> Tuple[bool, bool, bool, int]:
    """Ordem para escolher o clipe real: momento marcado, resultado, origem manual, track mais longo.

    Origem manual vem antes do track: na varredura o anotador clicou na caixa.
    """
    return (clip.moment_marked, clip.outcome != OUTCOME_PENDING,
            SOURCE_MANUAL in clip.source.split("+"), lengths.get(clip.track_id, 0))


def max_overlap(tracks: GameTracks, a: Clip, b: Clip, window_frames: int) -> float:
    """Maior IoU entre os dois tracks perto do lance.

    Nos frames em que os dois existem, a maior IoU. Se nunca coexistem
    (troca de ID: um termina, o outro começa), compara a caixa de cada um
    perto do próprio release.
    """
    if a.track_id == b.track_id:
        return 1.0
    lo = min(a.center_frame, b.center_frame) - window_frames
    hi = max(a.center_frame, b.center_frame) + window_frames
    near = (tracks.frame_ids >= lo) & (tracks.frame_ids <= hi)
    rows_a = np.flatnonzero(near & (tracks.track_ids == a.track_id))
    rows_b = np.flatnonzero(near & (tracks.track_ids == b.track_id))
    by_frame_b = {int(tracks.frame_ids[i]): i for i in rows_b}
    shared = [(i, by_frame_b[int(tracks.frame_ids[i])]) for i in rows_a if int(tracks.frame_ids[i]) in by_frame_b]
    if shared:
        return max(box_iou(tracks.boxes[i], tracks.boxes[j]) for i, j in shared)
    box_a = _closest_box(tracks, rows_a, a.center_frame)
    box_b = _closest_box(tracks, rows_b, b.center_frame)
    return box_iou(box_a, box_b)


def overlap_at_moment(tracks: GameTracks, a: Clip, b: Clip,
                      tolerance_frames: int = MOMENT_TOLERANCE_FRAMES) -> float:
    """Maior IoU entre as caixas dos dois tracks no instante marcado de cada clipe."""
    if a.track_id == b.track_id:
        return 1.0
    return max(box_iou(box_near(tracks, a.track_id, f, tolerance_frames),
                       box_near(tracks, b.track_id, f, tolerance_frames))
               for f in (a.center_frame, b.center_frame))


def _closest_box(tracks: GameTracks, rows: np.ndarray, frame: int):
    if rows.size == 0:
        return None
    return tracks.boxes[rows[int(np.argmin(np.abs(tracks.frame_ids[rows] - frame)))]]


def classify_pair(tracks: GameTracks, keep: Clip, other: Clip, window_frames: int) -> Tuple[str, float]:
    if keep.clip_id == other.clip_id:
        return KIND_EXACT, 1.0
    if keep.track_id == other.track_id:
        return KIND_SAME_TRACK, 1.0
    if keep.label == LABEL_REBOUND:
        iou = overlap_at_moment(tracks, keep, other)
    else:
        iou = max_overlap(tracks, keep, other, window_frames)
    return (KIND_OVERLAP if iou >= ID_SWITCH_IOU else KIND_NEIGHBOR), iou


def same_rim(a: Clip, b: Clip) -> bool:
    """Os dois resultados apontam a bola no aro no mesmo instante: é o mesmo arremesso."""
    if a.rim_frame == NO_RIM_FRAME or b.rim_frame == NO_RIM_FRAME:
        return False
    return abs(a.rim_frame - b.rim_frame) <= SAME_RIM_MAX_GAP_FRAMES


def shot_clusters(shots: Sequence[Clip], window_frames: int) -> List[List[Clip]]:
    """Grupos de arremessos com release a até window_frames do primeiro do grupo (sem encadear)."""
    ordered = sorted(shots, key=lambda c: c.center_frame)
    clusters: List[List[Clip]] = []
    for clip in ordered:
        if clusters and clip.center_frame - clusters[-1][0].center_frame <= window_frames:
            clusters[-1].append(clip)
        else:
            clusters.append([clip])
    return [c for c in clusters if len(c) > 1]


def find_duplicate_shots(clips: Iterable[Clip], tracks: GameTracks, window_frames: int,
                         label: str = LABEL_SHOT) -> List[DuplicateShot]:
    """Para cada grupo de lances (label) próximos do jogo: o real e cada um dos outros."""
    shots = [c for c in clips if c.game_id == tracks.game_id and c.label == label]
    lengths = track_lengths(tracks)
    max_gap = int(round(SAME_SHOT_MAX_GAP_S * tracks.fps))
    found: List[DuplicateShot] = []
    for cluster in shot_clusters(shots, window_frames):
        keep = max(cluster, key=lambda c: keep_priority(c, lengths))
        for other in cluster:
            if other is keep:
                continue
            kind, iou = classify_pair(tracks, keep, other, window_frames)
            gap = abs(other.center_frame - keep.center_frame)
            removable = kind == KIND_EXACT or (
                kind in REMOVABLE_KINDS and (gap <= max_gap or same_rim(keep, other)))
            found.append(DuplicateShot(keep=keep, other=other, kind=kind, gap_frames=gap, iou=iou,
                                       removable=removable))
    return found


def _completeness(clip: Clip) -> Tuple[bool, bool, bool, bool, str]:
    return (clip.label != LABEL_PENDING, clip.label == LABEL_SHOT, clip.outcome != OUTCOME_PENDING,
            clip.moment_marked, clip.labeled_at)


def dedupe_exact(clips: Sequence[Clip]) -> Tuple[List[Clip], List[Clip]]:
    """Uma linha por clip_id: fica a mais completa. Devolve (mantidos, removidos), na ordem original."""
    best: Dict[str, int] = {}
    for i, clip in enumerate(clips):
        j = best.get(clip.clip_id)
        if j is None or _completeness(clip) > _completeness(clips[j]):
            best[clip.clip_id] = i
    keep_rows = set(best.values())
    kept = [c for i, c in enumerate(clips) if i in keep_rows]
    removed = [c for i, c in enumerate(clips) if i not in keep_rows]
    return kept, removed


def remove_by_id(clips: Sequence[Clip], clip_ids: Set[str]) -> Tuple[List[Clip], List[Clip]]:
    """Tira os clipes pedidos. Devolve (mantidos, removidos)."""
    kept = [c for c in clips if c.clip_id not in clip_ids]
    removed = [c for c in clips if c.clip_id in clip_ids]
    return kept, removed


def repeated_ids(clips: Iterable[Clip]) -> Set[str]:
    seen: Set[str] = set()
    repeated: Set[str] = set()
    for clip in clips:
        (repeated if clip.clip_id in seen else seen).add(clip.clip_id)
    return repeated


PairKey = Tuple[str, str]


def pair_key(a: str, b: str) -> PairKey:
    """Identidade do par, sem ordem."""
    return (a, b) if a <= b else (b, a)


def load_reviewed(path: Union[str, Path]) -> Set[PairKey]:
    """Pares que o anotador viu no vídeo e confirmou como dois lances de verdade."""
    path = Path(path)
    if not path.exists():
        return set()
    data = json.loads(path.read_text(encoding="utf-8"))
    return {pair_key(*entry["pair"]) for entry in data}


def add_reviewed(path: Union[str, Path], pairs: Iterable[PairKey], annotator: str) -> List[PairKey]:
    """Acrescenta pares conferidos (sem repetir). Devolve os novos."""
    path = Path(path)
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
    known = {pair_key(*entry["pair"]) for entry in data}
    at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    added = []
    for key in (pair_key(*p) for p in pairs):
        if key in known:
            continue
        known.add(key)
        added.append(key)
        data.append({"pair": list(key), "annotator": annotator, "at": at})
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)
    return added


def is_reviewed(d: DuplicateShot, reviewed: Set[PairKey]) -> bool:
    return pair_key(d.keep.clip_id, d.other.clip_id) in reviewed
