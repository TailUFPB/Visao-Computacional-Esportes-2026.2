"""Fase de descoberta: lista vídeos novos dos canais, registra e faz a triagem."""

import logging
from dataclasses import dataclass, field
from typing import Protocol

from .config import ChannelConfig, ScoutConfig
from .store import ScoutStore, State, VideoMeta
from .triage import Triager, TriageError, decide
from .youtube import YouTubeError

logger = logging.getLogger(__name__)


class VideoSource(Protocol):
    def list_uploads(self, channel_id: str, max_results: int = 25) -> list[VideoMeta]: ...

    def search(self, query: str, max_results: int = 25) -> list[VideoMeta]: ...


@dataclass(frozen=True)
class Decision:
    video: VideoMeta
    state: State
    reason: str


@dataclass(frozen=True)
class RunSummary:
    new_videos: int = 0
    decisions: tuple[Decision, ...] = ()
    errors: tuple[str, ...] = field(default=())
    # Gasto da triagem nesta execução e saldo que sobrou (None quando o provedor não informa).
    spent_usd: float = 0.0
    credits_usd: float | None = None
    # Vídeos que ficaram para a próxima execução por causa do teto de gasto ou do saldo mínimo.
    deferred: int = 0


def _collect(config: ScoutConfig, source: VideoSource) -> tuple[list[VideoMeta], list[str]]:
    """Junta uploads dos canais e resultados das buscas. Um canal com erro não derruba os outros."""
    videos: list[VideoMeta] = []
    errors: list[str] = []
    for channel in config.channels:
        try:
            videos.extend(source.list_uploads(channel.channel_id, config.max_uploads_per_channel))
        except YouTubeError as error:
            errors.append(f"Canal {channel.name}: {error}")
    for query in config.search_queries:
        try:
            videos.extend(source.search(query, config.max_search_results))
        except YouTubeError as error:
            errors.append(f"Busca {query!r}: {error}")
    return videos, errors


def _triage_one(store: ScoutStore, triager: Triager, video: VideoMeta, channel: ChannelConfig | None,
                config: ScoutConfig) -> Decision:
    if video.duration_s < config.min_duration_s:
        # Filtro barato antes de gastar uma chamada ao modelo: um jogo de 3x3 dura cerca de 10 minutos.
        reason = f"Curto demais para ser um jogo ({video.duration_s} s)"
        store.transition(video.video_id, State.REJECTED, reason=reason)
        return Decision(video, State.REJECTED, reason)
    result = triager.classify(video, channel)
    state, reason = decide(result, channel, config.triage_min_confidence)
    store.transition(video.video_id, state, reason=reason, triage=result.model_dump())
    return Decision(video, state, reason)


def run_discovery(config: ScoutConfig, store: ScoutStore, source: VideoSource, triager: Triager) -> RunSummary:
    """Idempotente: vídeo já conhecido não é registrado de novo, e a triagem pega só os pendentes."""
    videos, errors = _collect(config, source)
    new_videos = sum(store.add_discovered(video) for video in videos)

    decisions: list[Decision] = []
    pending = store.list_by_state(State.DISCOVERED, limit=config.max_triage_per_run)
    credits = triager.credits_usd() if pending else None
    if credits is not None and credits < config.min_credits_usd:
        errors.append(f"Triagem suspensa: saldo de US$ {credits:.2f}, abaixo do mínimo de "
                      f"US$ {config.min_credits_usd:.2f}.")
        return RunSummary(new_videos=new_videos, errors=tuple(errors), credits_usd=credits, deferred=len(pending))

    deferred = 0
    for index, record in enumerate(pending):
        if triager.spent_usd >= config.triage_budget_usd_per_run:
            deferred = len(pending) - index
            logger.info("Teto de gasto da triagem atingido; %d vídeos ficam para a próxima execução.", deferred)
            break
        video = record.meta
        try:
            decisions.append(_triage_one(store, triager, video, config.channel(video.channel_id), config))
        except TriageError as error:
            after = store.record_failure(video.video_id, str(error))
            logger.warning("Triagem falhou para %s (tentativa %d): %s", video.video_id, after.attempts, error)
            errors.append(f"Triagem de {video.video_id} ({video.title[:60]}): {error}")
    return RunSummary(new_videos=new_videos, decisions=tuple(decisions), errors=tuple(errors),
                      spent_usd=triager.spent_usd, credits_usd=triager.credits_usd() if decisions else credits,
                      deferred=deferred)
