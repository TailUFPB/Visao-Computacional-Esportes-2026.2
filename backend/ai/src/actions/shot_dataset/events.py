"""Eventos de arremesso (quem, quando) e avaliação por evento.

Um evento é a borda de subida do estado SHOOTING de um track — o mesmo
critério que o PlayerHeatmapTracker usa para registrar o arremesso no
shotmap. A avaliação casa eventos previstos com clipes rotulados.
"""

import numpy as np

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple

from .clips import LABEL_SHOT, LABEL_UNSURE, NEGATIVE_LABELS, Clip, find_nearby
from .replay import ReplayResult
from .tracks import GameTracks


@dataclass(frozen=True)
class ShotEvent:
    game_id: str
    track_id: int
    frame_id: int        # borda de subida do estado SHOOTING
    score: float         # maior score enquanto o estado ficou ligado


def detect_events(
    tracks: GameTracks,
    replay: ReplayResult,
    enter_score: float,
    exit_score: float,
    stale_after_frames: int = 60,
    refractory_frames: int = 0,
) -> List[ShotEvent]:
    """Reaplica a histerese do ShootingStateManager sobre os scores do replay.

    Os scores não dependem dos limiares, então um único replay serve para
    varrer vários (enter, exit). Só observações avaliadas mudam o estado;
    um buraco maior que stale_after_frames zera o track, como o prune_stale;
    refractory_frames impede reentrar logo após sair, como no manager.
    """
    events: List[ShotEvent] = []
    for track_id in np.unique(tracks.track_ids[replay.evaluated]):
        idxs = np.flatnonzero(replay.evaluated & (tracks.track_ids == track_id))
        idxs = idxs[np.argsort(tracks.frame_ids[idxs], kind="stable")]
        frames, scores = tracks.frame_ids[idxs], replay.scores[idxs]

        on, last_frame, start, peak, last_exit = False, None, 0, 0.0, None
        for frame, score in zip(frames.tolist(), scores.tolist()):
            if last_frame is not None and frame - last_frame > stale_after_frames:
                if on:
                    events.append(ShotEvent(tracks.game_id, int(track_id), start, peak))
                on, last_exit = False, None
            last_frame = frame

            was_on = on
            if was_on:
                on = score > exit_score
            else:
                refractory = last_exit is not None and frame - last_exit < refractory_frames
                on = score >= enter_score and not refractory
            if on and not was_on:
                start, peak = frame, score
            elif on:
                peak = max(peak, score)
            elif was_on:
                last_exit = frame
                events.append(ShotEvent(tracks.game_id, int(track_id), start, peak))
        if on:
            events.append(ShotEvent(tracks.game_id, int(track_id), start, peak))
    return sorted(events, key=lambda e: (e.frame_id, e.track_id))


@dataclass
class EventMetrics:
    tp: int = 0
    fp_confirmed: int = 0      # caiu num clipe rotulado no_shot
    fp_unlabeled: int = 0      # caiu fora de qualquer clipe rotulado: precisa de revisão
    fn: int = 0
    ignored: int = 0           # caiu num clipe "unsure"
    unlabeled_events: List[ShotEvent] = field(default_factory=list)
    missed_shots: List[Clip] = field(default_factory=list)           # os FN (para diagnóstico)
    confirmed_events: List[ShotEvent] = field(default_factory=list)  # os FP confirmados
    matched: List[Tuple[ShotEvent, Clip]] = field(default_factory=list)  # os TP e o lance de cada um
    ignored_events: List[ShotEvent] = field(default_factory=list)       # os que caíram num "unsure"

    @property
    def fp(self) -> int:
        return self.fp_confirmed + self.fp_unlabeled

    @property
    def precision(self) -> float:
        return self.tp / (self.tp + self.fp) if self.tp + self.fp else 0.0

    @property
    def recall(self) -> float:
        return self.tp / (self.tp + self.fn) if self.tp + self.fn else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if p + r else 0.0

    def as_dict(self) -> Dict[str, float]:
        return {
            "tp": self.tp, "fp": self.fp, "fn": self.fn,
            "fp_confirmed": self.fp_confirmed, "fp_unlabeled": self.fp_unlabeled,
            "ignored": self.ignored,
            "precision": round(self.precision, 4),
            "recall": round(self.recall, 4),
            "f1": round(self.f1, 4),
        }


def match_events(
    predicted: Sequence[ShotEvent], clips: Sequence[Clip], tolerance_frames: int,
    positive_label: str = LABEL_SHOT, require_moment: bool = False,
) -> EventMetrics:
    """Casa previsões com lances rotulados (mesmo jogo e track, |Δt| <= tolerância).

    Casamento guloso 1-para-1 pela menor distância no tempo; uma segunda
    previsão sobre o mesmo lance conta como falso positivo. positive_label
    escolhe o lance (arremesso ou rebote). Com require_moment, um positivo
    sem o instante marcado (rebote antigo) fica fora do gabarito, e uma
    previsão sobre ele é ignorada, como num clipe "unsure".
    """
    metrics = EventMetrics()
    shots_by_key: Dict[Tuple[str, int], List[Clip]] = defaultdict(list)
    for clip in clips:
        if clip.label == positive_label and (clip.moment_marked or not require_moment):
            shots_by_key[(clip.game_id, clip.track_id)].append(clip)
    preds_by_key: Dict[Tuple[str, int], List[ShotEvent]] = defaultdict(list)
    for event in predicted:
        preds_by_key[(event.game_id, event.track_id)].append(event)

    unmatched: List[ShotEvent] = []
    for key in set(shots_by_key) | set(preds_by_key):
        shots, preds = shots_by_key.get(key, []), preds_by_key.get(key, [])
        pairs = sorted(
            (abs(s.center_frame - p.frame_id), si, pi)
            for si, s in enumerate(shots)
            for pi, p in enumerate(preds)
            if abs(s.center_frame - p.frame_id) <= tolerance_frames
        )
        used_shots, used_preds = set(), set()
        for _, si, pi in pairs:
            if si in used_shots or pi in used_preds:
                continue
            used_shots.add(si)
            used_preds.add(pi)
            metrics.matched.append((preds[pi], shots[si]))
        metrics.tp += len(used_shots)
        metrics.fn += len(shots) - len(used_shots)
        metrics.missed_shots.extend(s for si, s in enumerate(shots) if si not in used_shots)
        unmatched.extend(p for pi, p in enumerate(preds) if pi not in used_preds)

    labeled = [c for c in clips if c.label in (*NEGATIVE_LABELS, LABEL_UNSURE, LABEL_SHOT)]
    for event in unmatched:
        near = find_nearby(labeled, event.game_id, event.track_id, event.frame_id, tolerance_frames)
        if near is None:
            metrics.fp_unlabeled += 1
            metrics.unlabeled_events.append(event)
        elif near.label == LABEL_UNSURE or (
            require_moment and near.label == positive_label and not near.moment_marked
        ):
            metrics.ignored += 1
            metrics.ignored_events.append(event)
        else:
            # outro rótulo, ou previsão duplicada sobre um lance já casado
            metrics.fp_confirmed += 1
            metrics.confirmed_events.append(event)
    return metrics
