"""Gabarito de cada previsão de arremesso: acertou, errou (por quê), sem rótulo ou incerto.

Serve à revisão visual das previsões (scripts/review_shot_predictions.py):
o match_events dá os totais, aqui cada disparo do modelo ganha o seu status
e o clipe rotulado que o explica.
"""

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Dict, List, Optional, Sequence, Tuple

from .clips import (
    LABEL_NO_SHOT,
    LABEL_REBOUND,
    LABEL_SHOT,
    LABEL_UNSURE,
    MOMENT_LABELS,
    Clip,
    find_nearby,
)
from .diagnostics import (
    FP_DUPLICATE,
    FP_ID_SWITCH,
    FP_NEIGHBOR,
    FP_NO_SHOT,
    FP_REBOUND,
    classify_false_event,
    nearest_other_shot,
)
from .events import ShotEvent, match_events
from .tracks import GameTracks

STATUS_HIT = "acerto"
STATUS_MISS = "erro"
STATUS_UNLABELED = "sem_rotulo"
STATUS_UNSURE = "incerto"
STATUSES = (STATUS_HIT, STATUS_MISS, STATUS_UNLABELED, STATUS_UNSURE)

# Motivo do erro, como aparece na tela.
MISS_REASONS = {
    FP_NO_SHOT: "rótulo: não arremesso",
    FP_REBOUND: "rótulo: rebote",
    FP_DUPLICATE: "previsão repetida do mesmo arremesso",
    FP_ID_SWITCH: "alvo errado (box sobreposto ou troca de ID): o arremesso é do jogador #{track}",
    FP_NEIGHBOR: "alvo errado: o arremesso é do jogador #{track}",
}
# Disparos colados no arremesso de outro jogador são erro mesmo sem rótulo: o lance tem um arremessador só.
WRONG_TARGET = (FP_NEIGHBOR, FP_ID_SWITCH)

_LABELED = (LABEL_SHOT, LABEL_NO_SHOT, LABEL_REBOUND, LABEL_UNSURE)


@dataclass(frozen=True)
class PredictionReview:
    event: ShotEvent
    status: str                  # um de STATUSES
    reason: str = ""             # FP_* do classify_false_event (só nos erros)
    clip: Optional[Clip] = None  # o lance rotulado que casou ou que explica o erro
    other: Optional[Clip] = None # alvo errado: o arremesso do jogador certo

    @property
    def reason_text(self) -> str:
        text = MISS_REASONS.get(self.reason, self.reason)
        return text.format(track=self.other.track_id if self.other is not None else "?")


def review_predictions(
    tracks: GameTracks, events: Sequence[ShotEvent], clips: Sequence[Clip], tolerance_frames: int,
) -> List[PredictionReview]:
    """Status de cada previsão de um jogo, na ordem do tempo."""
    game_clips = [c for c in clips if c.game_id == tracks.game_id]
    metrics = match_events(events, game_clips, tolerance_frames=tolerance_frames)
    labeled = [c for c in game_clips if c.label in _LABELED]

    def nearby(event: ShotEvent) -> Optional[Clip]:
        return find_nearby(labeled, event.game_id, event.track_id, event.frame_id, tolerance_frames)

    reviews = [PredictionReview(e, STATUS_HIT, clip=c) for e, c in metrics.matched]
    reviews += [PredictionReview(e, STATUS_UNSURE, clip=nearby(e)) for e in metrics.ignored_events]
    for event in metrics.unlabeled_events:
        kind = classify_false_event(tracks, event, game_clips, tolerance_frames, confirmed=False).kind
        if kind in WRONG_TARGET:
            other = nearest_other_shot(tracks, event, game_clips, tolerance_frames)
            reviews.append(PredictionReview(event, STATUS_MISS, kind, other=other))
        else:
            reviews.append(PredictionReview(event, STATUS_UNLABELED))
    for event in metrics.confirmed_events:
        kind = classify_false_event(tracks, event, game_clips, tolerance_frames, confirmed=True).kind
        other = nearest_other_shot(tracks, event, game_clips, tolerance_frames) if kind in WRONG_TARGET else None
        reviews.append(PredictionReview(event, STATUS_MISS, kind, nearby(event), other))
    return sorted(reviews, key=lambda r: (r.event.frame_id, r.event.track_id))


# --- Correção do gabarito a partir da revisão -----------------------------------

SOURCE_REVIEW = "review"   # clipe criado na revisão (a previsão caiu fora de qualquer clipe)
# Campos que a correção altera: o suficiente para desfazer (como no annotate_shot_clips).
SNAPSHOT_FIELDS = ("label", "center_frame", "annotator", "labeled_at", "moment_marked",
                   "shot_type", "outcome", "rim_frame", "outcome_annotator", "outcome_at")


class CorrectionRefused(ValueError):
    """A correção não pode ser gravada (a mensagem diz por quê, para a tela)."""


def correction_target(
    review: PredictionReview, clips: Sequence[Clip], tolerance_frames: int, fps: float,
) -> Tuple[Clip, bool]:
    """Clipe que recebe a correção e se ele é novo.

    Usa o lance que explica a previsão; sem ele, um clipe do mesmo jogador
    perto do disparo (ex.: um pendente); sem nenhum, cria um de ±1 s em volta
    do disparo, como o --export-unlabeled do eval. Uma previsão repetida
    aponta para o arremesso que já casou com outra: corrigi-la mudaria esse
    arremesso, então é recusada.
    """
    if review.reason == FP_DUPLICATE:
        raise CorrectionRefused("Previsão repetida: o lance já casou com outra previsão")
    if review.clip is not None:
        return review.clip, False
    e = review.event
    near = find_nearby(clips, e.game_id, e.track_id, e.frame_id, tolerance_frames)
    if near is not None:
        return near, False
    second = int(round(fps))
    return Clip(e.game_id, e.track_id, e.frame_id, max(0, e.frame_id - second), e.frame_id + second,
                source=SOURCE_REVIEW, rule_score=round(e.score, 4)), True


def snapshot(clip: Clip) -> Dict[str, object]:
    return {f: getattr(clip, f) for f in SNAPSHOT_FIELDS}


def restore(clip: Clip, before: Dict[str, object]) -> None:
    for name, value in before.items():
        setattr(clip, name, value)


def apply_label(clip: Clip, label: str, shot_type: str, moment_frame: int, annotator: str) -> None:
    """Grava o rótulo no clipe, com as mesmas regras da anotação.

    Arremesso e rebote movem o centro para o instante marcado, que precisa
    cair dentro da janela do clipe (a janela é a identidade dele no CSV).
    """
    if label in MOMENT_LABELS and not clip.start_frame <= moment_frame <= clip.end_frame:
        raise CorrectionRefused(
            f"O instante marcado (frame {moment_frame}) está fora do lance "
            f"({clip.start_frame}–{clip.end_frame})")
    if label != LABEL_SHOT:
        clip.clear_outcome()     # deixou de ser arremesso: resultado e tipo não valem mais
    elif shot_type:
        clip.shot_type = shot_type
    clip.moment_marked = label in MOMENT_LABELS
    if clip.moment_marked:
        clip.center_frame = moment_frame
    clip.label = label
    clip.annotator = annotator
    clip.labeled_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
