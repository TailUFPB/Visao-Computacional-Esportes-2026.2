"""Diagnóstico dos erros por evento: por que cada arremesso foi perdido e o que cada FP é.

Separa o que é limitação do classificador (score baixo) do que acontece
antes dele (track curto, jogador pequeno, pose ruim, troca de ID). É o que
decide onde vale investir: no modelo, na pose ou no tracker.
"""

import numpy as np

from collections import Counter
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Sequence

from ...detectors.players.classes import CLASS_NAMES
from ..pose_features import PoseFeatureExtractor, best_arm
from .clips import LABEL_REBOUND, LABEL_SHOT, NEGATIVE_LABELS, Clip, find_nearby
from .events import ShotEvent
from .replay import ReplayResult
from .tracks import GameTracks

# Causas de um arremesso perdido, na ordem em que são testadas (a primeira que vale)
FN_TRACK_ABSENT = "track_absent"            # o track rotulado não aparece perto do release
FN_SMALL_PLAYER = "small_player"            # aparece, mas nunca é avaliado (crop < min_crop_height)
FN_SHORT_TRACK = "short_track"              # menos de window_size frames avaliados até o release
FN_FIRED_OUTSIDE = "fired_outside_tolerance"  # score passou do enter, mas a borda caiu fora da tolerância
FN_LOW_POSE = "low_valid_pose"              # modelo nem rodou: < min_valid_frames poses válidas
FN_WRIST_GATE = "wrist_gate"                # modelo nem rodou: punho nunca acima do ombro
FN_LOW_SCORE = "low_score"                  # modelo rodou e deu score abaixo do enter

# Tipos de falso positivo
FP_DUPLICATE = "duplicate"          # segundo disparo sobre um arremesso do mesmo track
FP_ID_SWITCH = "id_switch_twin"     # disparo num track vizinho de um arremesso rotulado (troca de ID)
FP_NO_SHOT = "no_shot"              # caiu num clipe rotulado como não arremesso
FP_REBOUND = "rebound"              # caiu num clipe rotulado como rebote
FP_UNLABELED = "unlabeled"          # fora de qualquer clipe rotulado
FP_NEIGHBOR = "neighbor_shot"       # alvo errado: jogador colado em quem arremessou (em geral o defensor)

ID_SWITCH_IOU = 0.5   # troca de ID ocupa o mesmo box; um defensor colado fica abaixo disso
NEIGHBOR_DIST_H = 1.5  # "colado": centros dos boxes a menos de 1,5 altura de box


@dataclass
class MissedShot:
    clip_id: str
    cause: str
    max_score: float          # maior score do track a ±tolerância do release
    evaluated_frames: int     # frames avaliados do track até release + tolerância, desde a última janela zerada
    small_frac: float         # fração das observações da janela com crop < min_crop_height
    box_height: float         # altura do box (px) mais perto do release; NaN sem observação
    other_track_fired: bool   # outro track disparou ali, sobreposto ao jogador (troca de ID)


@dataclass
class FalseEvent:
    game_id: str
    track_id: int
    frame_id: int
    score: float
    kind: str
    detector_class: str       # classe do detector no frame do disparo


def diagnose_missed_shot(
    tracks: GameTracks,
    replay: ReplayResult,
    clip: Clip,
    events: Sequence[ShotEvent],
    window_size: int,
    enter_score: float,
    tolerance_frames: int,
    min_crop_height_px: int = 64,
    crop_padding: float = 0.15,
    min_valid_frames: int = 5,
    min_wrist_height: Optional[float] = 0.0,
    stale_after_frames: int = 60,
) -> MissedShot:
    """Causa mais provável de um arremesso rotulado não ter virado evento."""
    release = clip.center_frame
    same_track = tracks.track_ids == clip.track_id
    near = same_track & (np.abs(tracks.frame_ids - release) <= tolerance_frames)
    near_eval = near & replay.evaluated

    in_window = same_track & (tracks.frame_ids > release - window_size - tolerance_frames) \
        & (tracks.frame_ids <= release + tolerance_frames)
    heights = (tracks.boxes[:, 3] - tracks.boxes[:, 1]) * (1.0 + crop_padding)
    small_frac = float((heights[in_window] < min_crop_height_px).mean()) if in_window.any() else float("nan")
    evaluated_frames = _frames_since_reset(
        tracks.frame_ids[same_track & replay.evaluated & (tracks.frame_ids <= release + tolerance_frames)],
        stale_after_frames,
    )
    max_score = float(replay.scores[near_eval].max()) if near_eval.any() else 0.0

    box = _box_near(tracks, clip.track_id, release, tolerance_frames)
    box_height = float(box[3] - box[1]) if box is not None else float("nan")
    other_fired = box is not None and any(
        e.game_id == clip.game_id and e.track_id != clip.track_id
        and abs(e.frame_id - release) <= tolerance_frames
        and box_iou(box, _box_near(tracks, e.track_id, e.frame_id, tolerance_frames)) >= ID_SWITCH_IOU
        for e in events
    )

    if not near.any():
        cause = FN_TRACK_ABSENT
    elif not near_eval.any():
        cause = FN_SMALL_PLAYER
    elif evaluated_frames < window_size:
        cause = FN_SHORT_TRACK
    elif max_score >= enter_score:
        cause = FN_FIRED_OUTSIDE
    elif max_score == 0.0:
        cause = _gate_cause(tracks, replay, in_window, min_valid_frames, min_wrist_height)
    else:
        cause = FN_LOW_SCORE

    return MissedShot(
        clip_id=clip.clip_id,
        cause=cause,
        max_score=round(max_score, 4),
        evaluated_frames=evaluated_frames,
        small_frac=round(small_frac, 3),
        box_height=round(box_height, 1),
        other_track_fired=bool(other_fired),
    )


def classify_false_event(
    tracks: GameTracks,
    event: ShotEvent,
    clips: Sequence[Clip],
    tolerance_frames: int,
    confirmed: bool,
) -> FalseEvent:
    """Tipo de um disparo que não casou com arremesso (confirmed = caiu num clipe rotulado)."""
    shots = [c for c in clips if c.game_id == event.game_id and c.label == LABEL_SHOT
             and abs(c.center_frame - event.frame_id) <= tolerance_frames]
    box = _box_near(tracks, event.track_id, event.frame_id, 0)

    if any(c.track_id == event.track_id for c in shots):
        kind = FP_DUPLICATE
    elif box is not None and any(
        box_iou(box, _box_near(tracks, c.track_id, c.center_frame, tolerance_frames)) >= ID_SWITCH_IOU
        for c in shots
    ):
        kind = FP_ID_SWITCH
    elif nearest_other_shot(tracks, event, clips, tolerance_frames) is not None:
        kind = FP_NEIGHBOR
    elif not confirmed:
        kind = FP_UNLABELED
    else:
        negatives = [c for c in clips if c.label in NEGATIVE_LABELS]
        near = find_nearby(negatives, event.game_id, event.track_id, event.frame_id, tolerance_frames)
        kind = FP_REBOUND if near is not None and near.label == LABEL_REBOUND else FP_NO_SHOT

    at = np.flatnonzero((tracks.track_ids == event.track_id) & (tracks.frame_ids == event.frame_id))
    class_name = CLASS_NAMES.get(int(tracks.class_ids[at[0]]), "?") if at.size else "?"
    return FalseEvent(event.game_id, event.track_id, event.frame_id, round(event.score, 4), kind, class_name)


def box_distance_h(a: Optional[np.ndarray], b: Optional[np.ndarray]) -> float:
    """Distância entre os centros de dois boxes, em alturas do box maior; inf sem box."""
    if a is None or b is None:
        return float("inf")
    height = max(a[3] - a[1], b[3] - b[1])
    if height <= 0:
        return float("inf")
    dx = (a[0] + a[2] - b[0] - b[2]) / 2
    dy = (a[1] + a[3] - b[1] - b[3]) / 2
    return float(np.hypot(dx, dy) / height)


def nearest_other_shot(
    tracks: GameTracks, event: ShotEvent, clips: Sequence[Clip], tolerance_frames: int,
    max_dist_h: float = NEIGHBOR_DIST_H,
) -> Optional[Clip]:
    """Arremesso rotulado de OUTRO jogador colado no disparo (o disparo caiu no alvo errado).

    Mesmo jogo, até tolerance_frames no tempo e centros dos boxes a menos de
    max_dist_h alturas de box. Entre vários, o mais próximo no espaço.
    """
    box = _box_near(tracks, event.track_id, event.frame_id, 0)
    if box is None:
        return None
    best, best_dist = None, max_dist_h
    for clip in clips:
        if (clip.game_id != event.game_id or clip.label != LABEL_SHOT or clip.track_id == event.track_id
                or abs(clip.center_frame - event.frame_id) > tolerance_frames):
            continue
        dist = box_distance_h(box, _box_near(tracks, clip.track_id, clip.center_frame, tolerance_frames))
        if dist < best_dist:
            best, best_dist = clip, dist
    return best


def summarize(missed: Sequence[MissedShot], false_events: Sequence[FalseEvent]) -> Dict:
    """Contagens por causa/tipo, prontas para imprimir ou salvar em JSON."""
    return {
        "fn_by_cause": dict(Counter(m.cause for m in missed).most_common()),
        "fn_with_other_track_fired": sum(m.other_track_fired for m in missed),
        "fp_by_kind": dict(Counter(f.kind for f in false_events).most_common()),
        "fp_by_detector_class": dict(Counter(f.detector_class for f in false_events).most_common()),
        "missed": [asdict(m) for m in missed],
        "false_events": [asdict(f) for f in false_events],
    }


def _gate_cause(
    tracks: GameTracks, replay: ReplayResult, in_window: np.ndarray,
    min_valid_frames: int, min_wrist_height: Optional[float],
) -> str:
    """Score 0 com janela cheia: o modelo foi barrado por pose insuficiente ou pelo filtro do punho."""
    extractor = PoseFeatureExtractor()
    feats = [extractor.extract(_keypoints_or_none(tracks.keypoints[i]))
             for i in np.flatnonzero(in_window & replay.evaluated)]
    valid = [f for f in feats if f.valid]
    if len(valid) < min_valid_frames:
        return FN_LOW_POSE
    if min_wrist_height is not None and not any(best_arm(f)[0] >= min_wrist_height for f in valid):
        return FN_WRIST_GATE
    return FN_LOW_SCORE


def _frames_since_reset(frames: np.ndarray, stale_after_frames: int) -> int:
    """Frames avaliados desde o último buraco > stale_after_frames (o prune_stale zera a janela ali)."""
    frames = np.sort(frames)
    gaps = np.flatnonzero(np.diff(frames) > stale_after_frames)
    return int(len(frames) - (gaps[-1] + 1 if gaps.size else 0))


def _keypoints_or_none(kpts: np.ndarray) -> Optional[np.ndarray]:
    return None if np.isnan(kpts[:, 0]).all() else kpts


def _box_near(tracks: GameTracks, track_id: int, frame: int, tolerance_frames: int) -> Optional[np.ndarray]:
    """Box do track na observação mais próxima de `frame` (dentro da tolerância)."""
    idxs = np.flatnonzero(tracks.track_ids == track_id)
    if idxs.size == 0:
        return None
    dist = np.abs(tracks.frame_ids[idxs] - frame)
    best = int(np.argmin(dist))
    return tracks.boxes[idxs[best]] if dist[best] <= tolerance_frames else None


def box_iou(a: Optional[np.ndarray], b: Optional[np.ndarray]) -> float:
    if a is None or b is None:
        return 0.0
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return float(inter / union) if union > 0 else 0.0
