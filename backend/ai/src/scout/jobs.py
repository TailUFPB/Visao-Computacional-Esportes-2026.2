"""Leva um vídeo aprovado na triagem do arquivo até a publicação, um estado por vez.

Cada etapa grava seus artefatos na fila antes de mudar de estado, então uma execução
interrompida continua de onde parou. Etapas que dependem de gente (entregar o arquivo,
calibrar, revisar) deixam o vídeo parado com o motivo e o próximo passo.
"""

import json
import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.export.publish import PublishError, with_metadata
from src.export.results import slugify

from .calibration import CalibrationMatch, load_match
from .config import ScoutConfig
from .prepare import AI_ROOT, Prepared, StepError
from .quality import evaluate
from .store import ScoutStore, State, VideoRecord

logger = logging.getLogger(__name__)

MAX_TITLE_SLUG_CHARS = 60


@dataclass(frozen=True)
class Steps:
    """As etapas pesadas, injetadas para que a orquestração seja testável sem GPU nem rede."""

    prepare: Callable[[Path, Path], Prepared]
    find_calibration: Callable[[Path, Sequence[Path]], CalibrationMatch | None]
    run_pipeline: Callable[[Path, Path, Path | None, Sequence[str]], Path]
    publish: Callable[[dict[str, Any]], str]


def build_payload(record: VideoRecord, results: dict[str, Any], config: ScoutConfig,
                  team_names: Mapping[str, str] | None = None) -> dict[str, Any]:
    """Junta o resultado do pipeline com os metadados da triagem."""
    triage = record.triage or {}
    channel = config.channel(record.meta.channel_id)
    teams = (triage.get("team_a"), triage.get("team_b"))
    title = f"{teams[0]} x {teams[1]}" if all(teams) else record.meta.title
    # O id do vídeo entra no slug: dois jogos com o mesmo título não podem sobrescrever um ao outro.
    slug = f"{slugify(title)[:MAX_TITLE_SLUG_CHARS]}-{slugify(record.meta.video_id)}"
    # Os nomes dos times não vêm da triagem: o pipeline ordena por cor do uniforme (claro, escuro)
    # e os metadados do vídeo não dizem qual time veste qual cor. Quem revisa informa no approve.
    return with_metadata(results, title=title, slug=slug, league=triage.get("league") or (channel and channel.league),
                         played_at=triage.get("played_at"), video_url=record.meta.url, team_names=team_names)


def _absolute(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else AI_ROOT / path


def _from_awaiting_file(store: ScoutStore, record: VideoRecord, config: ScoutConfig, steps: Steps,
                        file: Path | None, calibration: Path | None, work_dir: Path) -> State | None:
    source = file or (Path(record.job["file"]) if record.job.get("file") else None)
    if source is None:
        return None
    prepared = steps.prepare(source, work_dir / record.meta.video_id)
    store.update_job(record.meta.video_id, file=str(source), clean_video=str(prepared.clean_video),
                     segments=str(prepared.segments) if prepared.segments else None,
                     kept_fraction=prepared.kept_fraction)
    store.transition(record.meta.video_id, State.PREPARED)
    return State.PREPARED


def _use_calibration(store: ScoutStore, video_id: str, match: CalibrationMatch) -> State:
    store.update_job(video_id, calibration=str(match.path), reprojection_error_m=match.reprojection_error_m)
    store.transition(video_id, State.READY)
    return State.READY


def _from_prepared(store: ScoutStore, record: VideoRecord, config: ScoutConfig, steps: Steps,
                   file: Path | None, calibration: Path | None, work_dir: Path) -> State | None:
    video_id, clean_video = record.meta.video_id, Path(record.job["clean_video"])
    if calibration is not None:
        # Calibração entregue por quem operou a ferramenta para este vídeo: aceita sem conferência.
        return _use_calibration(store, video_id, load_match(_absolute(calibration)))
    channel = config.channel(record.meta.channel_id)
    candidates = [Path(path) for path in channel.calibrations] if channel else []
    match = steps.find_calibration(clean_video, candidates)
    if match is not None:
        return _use_calibration(store, video_id, match)
    reason = (f"Sem calibração compatível. Rode: uv run python scripts/calibrate_3x3_court.py --video "
              f"\"{clean_video}\" e depois scripts/scout.py process {video_id} --calibration <json>")
    store.transition(video_id, State.AWAITING_CALIBRATION, reason=reason)
    return None


def _from_awaiting_calibration(store: ScoutStore, record: VideoRecord, config: ScoutConfig, steps: Steps,
                               file: Path | None, calibration: Path | None, work_dir: Path) -> State | None:
    if calibration is None:
        return None
    return _use_calibration(store, record.meta.video_id, load_match(_absolute(calibration)))


def _from_ready(store: ScoutStore, record: VideoRecord, config: ScoutConfig, steps: Steps,
                file: Path | None, calibration: Path | None, work_dir: Path) -> State | None:
    job = record.job
    segments = Path(job["segments"]) if job.get("segments") else None
    results = steps.run_pipeline(Path(job["clean_video"]), Path(job["calibration"]), segments, config.pipeline_args)
    store.update_job(record.meta.video_id, results=str(results))
    store.transition(record.meta.video_id, State.PROCESSED)
    return State.PROCESSED


def _from_processed(store: ScoutStore, record: VideoRecord, config: ScoutConfig, steps: Steps,
                    file: Path | None, calibration: Path | None, work_dir: Path) -> State | None:
    job, video_id = record.job, record.meta.video_id
    results = json.loads(Path(job["results"]).read_text(encoding="utf-8"))
    report = evaluate(results, job.get("reprojection_error_m"), job.get("kept_fraction", 1.0), config.quality)
    store.update_job(video_id, quality=[{"name": c.name, "passed": c.passed, "detail": c.detail}
                                        for c in report.checks])
    if not report.passed:
        store.transition(video_id, State.IN_REVIEW, reason=report.summary())
        return None
    url = steps.publish(build_payload(record, results, config))
    store.transition(video_id, State.PUBLISHED, reason=f"Publicado automaticamente: {url}")
    return None


_HANDLERS = {
    State.AWAITING_FILE: _from_awaiting_file,
    State.PREPARED: _from_prepared,
    State.AWAITING_CALIBRATION: _from_awaiting_calibration,
    State.READY: _from_ready,
    State.PROCESSED: _from_processed,
}


def advance(store: ScoutStore, video_id: str, config: ScoutConfig, steps: Steps, work_dir: Path, *,
            file: Path | None = None, calibration: Path | None = None) -> VideoRecord:
    """Avança o vídeo o máximo possível e devolve o registro no estado em que parou."""
    record = store.get(video_id)
    if record is None:
        raise KeyError(f"Vídeo desconhecido: {video_id}")
    while record.state in _HANDLERS:
        try:
            moved = _HANDLERS[record.state](store, record, config, steps, file, calibration, work_dir)
        except (StepError, PublishError, OSError, ValueError, KeyError) as error:
            logger.warning("%s falhou em '%s': %s", video_id, record.state, error)
            return store.record_failure(video_id, f"Falha em '{record.state}': {error}")
        record = store.get(video_id)
        if moved is None:
            break
    return record


def approve(store: ScoutStore, video_id: str, config: ScoutConfig, steps: Steps,
            team_names: Mapping[str, str] | None = None) -> VideoRecord:
    """Aprovação humana: libera uma sugestão para a fila ou publica um jogo que estava em revisão."""
    record = store.get(video_id)
    if record is None:
        raise KeyError(f"Vídeo desconhecido: {video_id}")
    if record.state == State.SUGGESTED:
        return store.transition(video_id, State.AWAITING_FILE, reason="Liberado por revisão humana")
    if record.state != State.IN_REVIEW:
        raise ValueError(f"{video_id} está em '{record.state}'; só dá para aprovar 'suggested' ou 'in_review'.")
    results = json.loads(Path(record.job["results"]).read_text(encoding="utf-8"))
    url = steps.publish(build_payload(record, results, config, team_names))
    return store.transition(video_id, State.PUBLISHED, reason=f"Publicado após revisão: {url}")


def reject(store: ScoutStore, video_id: str, reason: str) -> VideoRecord:
    return store.transition(video_id, State.REJECTED, reason=reason)
