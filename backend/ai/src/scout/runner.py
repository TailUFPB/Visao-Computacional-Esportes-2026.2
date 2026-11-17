"""Execução completa do Scout: descobre, busca os arquivos, processa a fila e avisa."""

import logging
import os
import shutil
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import Self

import httpx

from .config import ChannelConfig, ScoutConfig
from .discover import RunSummary, VideoSource, run_discovery
from .jobs import Steps, advance
from .prepare import StepError
from .store import ScoutStore, State, VideoMeta, VideoRecord
from .triage import Triager

logger = logging.getLogger(__name__)

STALE_LOCK_S = 24 * 3600
WEBHOOK_TIMEOUT_S = 15.0
# O Discord aceita até 2000 caracteres por mensagem.
WEBHOOK_MAX_CHARS = 1900
# Estados que o Scout consegue avançar sozinho, na ordem em que vale a pena atacar a fila.
RESUMABLE = (State.PROCESSED, State.READY, State.PREPARED, State.AWAITING_FILE)

Acquire = Callable[[ChannelConfig | None, VideoMeta, Path], Path | None]


class AlreadyRunning(RuntimeError):
    """Já existe uma execução do Scout em andamento."""


class RunLock:
    """Arquivo de trava: impede duas execuções de disputarem a GPU e a fila."""

    def __init__(self, path: Path) -> None:
        self._path = path

    def __enter__(self) -> Self:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        if self._path.exists() and time.time() - self._path.stat().st_mtime > STALE_LOCK_S:
            logger.warning("Removendo trava antiga (mais de 24 h): %s", self._path)
            self._path.unlink()
        try:
            handle = os.open(self._path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError as error:
            raise AlreadyRunning(f"Outra execução está em andamento. Se ela travou, apague {self._path}.") from error
        with os.fdopen(handle, "w") as lock:
            lock.write(str(os.getpid()))
        return self

    def __exit__(self, exc_type: type[BaseException] | None, exc: BaseException | None,
                 traceback: TracebackType | None) -> None:
        self._path.unlink(missing_ok=True)


@dataclass(frozen=True)
class FullRun:
    discovery: RunSummary
    jobs: tuple[VideoRecord, ...]


def _advance_one(store: ScoutStore, record: VideoRecord, config: ScoutConfig, steps: Steps,
                 acquire: Acquire, work_dir: Path) -> VideoRecord | None:
    video_id, file = record.meta.video_id, None
    if record.state == State.AWAITING_FILE and not record.job.get("file"):
        try:
            file = acquire(config.channel(record.meta.channel_id), record.meta, work_dir / "downloads")
        except StepError as error:
            return store.record_failure(video_id, f"Falha ao obter o arquivo: {error}")
        if file is None:
            return None  # o parceiro ainda não entregou; fica para a próxima execução
    after = advance(store, video_id, config, steps, work_dir, file=file)
    if after.state == State.PUBLISHED:
        # Depois de publicado, o Scout não guarda cópia do vídeo; o arquivo do parceiro fica intacto.
        shutil.rmtree(work_dir / video_id, ignore_errors=True)
    return after


def run_once(config: ScoutConfig, store: ScoutStore, source: VideoSource, triager: Triager, steps: Steps,
             acquire: Acquire, work_dir: Path) -> FullRun:
    discovery = run_discovery(config, store, source, triager)
    jobs: list[VideoRecord] = []
    for state in RESUMABLE:
        for record in store.list_by_state(state):
            if len(jobs) >= config.max_jobs_per_run:
                return FullRun(discovery, tuple(jobs))
            after = _advance_one(store, record, config, steps, acquire, work_dir)
            if after is not None:
                jobs.append(after)
    return FullRun(discovery, tuple(jobs))


def notify(text: str, webhook_url: str | None, http: httpx.Client | None = None) -> bool:
    """Manda o resumo para um webhook (Discord ou Slack). Falha de aviso não derruba a execução."""
    if not webhook_url:
        return False
    message = text if len(text) <= WEBHOOK_MAX_CHARS else text[:WEBHOOK_MAX_CHARS] + "\n(resumo cortado)"
    try:
        # "content" é o campo do Discord e "text" o do Slack; cada um ignora o que não conhece.
        response = (http or httpx).post(webhook_url, json={"content": message, "text": message},
                                        timeout=WEBHOOK_TIMEOUT_S)
    except httpx.HTTPError as error:
        logger.warning("Não foi possível enviar o aviso: %s", error)
        return False
    if response.status_code >= 400:
        logger.warning("O webhook recusou o aviso (%d)", response.status_code)
        return False
    return True
