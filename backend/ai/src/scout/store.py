"""Estado do Scout em SQLite: um registro por vídeo e uma máquina de estados explícita."""

import json
import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from types import TracebackType
from typing import Any, Self

MAX_ATTEMPTS = 3


class State(StrEnum):
    DISCOVERED = "discovered"
    REJECTED = "rejected"
    SUGGESTED = "suggested"
    AWAITING_FILE = "awaiting_file"
    PREPARED = "prepared"
    AWAITING_CALIBRATION = "awaiting_calibration"
    READY = "ready"
    PROCESSED = "processed"
    PUBLISHED = "published"
    IN_REVIEW = "in_review"
    FAILED = "failed"


TRANSITIONS: dict[State, frozenset[State]] = {
    State.DISCOVERED: frozenset({State.REJECTED, State.SUGGESTED, State.AWAITING_FILE}),
    # Sugestão de terceiros: vira trabalho quando alguém consegue a autorização.
    State.SUGGESTED: frozenset({State.AWAITING_FILE, State.REJECTED}),
    State.AWAITING_FILE: frozenset({State.PREPARED, State.REJECTED}),
    State.PREPARED: frozenset({State.AWAITING_CALIBRATION, State.READY}),
    State.AWAITING_CALIBRATION: frozenset({State.READY, State.REJECTED}),
    State.READY: frozenset({State.PROCESSED}),
    State.PROCESSED: frozenset({State.PUBLISHED, State.IN_REVIEW}),
    State.IN_REVIEW: frozenset({State.PUBLISHED, State.REJECTED}),
    State.FAILED: frozenset({State.DISCOVERED, State.AWAITING_FILE, State.PREPARED, State.READY}),
    State.REJECTED: frozenset(),
    State.PUBLISHED: frozenset(),
}

SCHEMA = """
CREATE TABLE IF NOT EXISTS videos (
    video_id      TEXT PRIMARY KEY,
    channel_id    TEXT NOT NULL,
    channel_title TEXT NOT NULL,
    title         TEXT NOT NULL,
    description   TEXT NOT NULL,
    published_at  TEXT NOT NULL,
    duration_s    INTEGER NOT NULL,
    state         TEXT NOT NULL,
    reason        TEXT,
    triage_json   TEXT,
    job_json      TEXT,
    attempts      INTEGER NOT NULL DEFAULT 0,
    created_at    TEXT NOT NULL,
    updated_at    TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS videos_state ON videos (state);
"""


class InvalidTransition(ValueError):
    """A mudança de estado pedida não existe na máquina de estados."""


@dataclass(frozen=True)
class VideoMeta:
    """O que a API do YouTube informa sobre um vídeo (só metadados)."""

    video_id: str
    channel_id: str
    channel_title: str
    title: str
    description: str
    published_at: str
    duration_s: int

    @property
    def url(self) -> str:
        return f"https://www.youtube.com/watch?v={self.video_id}"


@dataclass(frozen=True)
class VideoRecord:
    meta: VideoMeta
    state: State
    reason: str | None
    triage: dict[str, Any] | None
    # Artefatos do processamento: caminhos do arquivo, do vídeo limpo, da calibração e do resultado.
    job: dict[str, Any]
    attempts: int
    updated_at: str


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _to_record(row: sqlite3.Row) -> VideoRecord:
    meta = VideoMeta(
        video_id=row["video_id"], channel_id=row["channel_id"], channel_title=row["channel_title"],
        title=row["title"], description=row["description"], published_at=row["published_at"],
        duration_s=row["duration_s"],
    )
    triage = json.loads(row["triage_json"]) if row["triage_json"] else None
    job = json.loads(row["job_json"]) if row["job_json"] else {}
    return VideoRecord(meta=meta, state=State(row["state"]), reason=row["reason"], triage=triage, job=job,
                       attempts=row["attempts"], updated_at=row["updated_at"])


class ScoutStore:
    """Use como gerenciador de contexto: `with ScoutStore(path) as store:`."""

    def __init__(self, path: Path | str) -> None:
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(path))
        self._conn.row_factory = sqlite3.Row
        with self._conn:
            self._conn.executescript(SCHEMA)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type: type[BaseException] | None, exc: BaseException | None,
                 traceback: TracebackType | None) -> None:
        self.close()

    def close(self) -> None:
        self._conn.close()

    def add_discovered(self, meta: VideoMeta) -> bool:
        """Registra um vídeo novo. Devolve False quando ele já era conhecido (idempotente)."""
        now = _now()
        with self._conn:
            cursor = self._conn.execute(
                "INSERT OR IGNORE INTO videos (video_id, channel_id, channel_title, title, description, "
                "published_at, duration_s, state, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (meta.video_id, meta.channel_id, meta.channel_title, meta.title, meta.description,
                 meta.published_at, meta.duration_s, State.DISCOVERED, now, now),
            )
        return cursor.rowcount == 1

    def get(self, video_id: str) -> VideoRecord | None:
        row = self._conn.execute("SELECT * FROM videos WHERE video_id = ?", (video_id,)).fetchone()
        return _to_record(row) if row else None

    def _require(self, video_id: str) -> VideoRecord:
        record = self.get(video_id)
        if record is None:
            raise KeyError(f"Vídeo desconhecido: {video_id}")
        return record

    def list_by_state(self, state: State, limit: int | None = None) -> list[VideoRecord]:
        sql = "SELECT * FROM videos WHERE state = ? ORDER BY published_at DESC, video_id"
        params: tuple[Any, ...] = (state,)
        if limit is not None:
            sql += " LIMIT ?"
            params = (state, limit)
        return [_to_record(row) for row in self._conn.execute(sql, params)]

    def counts(self) -> dict[State, int]:
        rows = self._conn.execute("SELECT state, COUNT(*) AS total FROM videos GROUP BY state")
        return {State(row["state"]): row["total"] for row in rows}

    def transition(self, video_id: str, new_state: State, *, reason: str | None = None,
                   triage: dict[str, Any] | None = None) -> VideoRecord:
        current = self._require(video_id)
        if new_state not in TRANSITIONS[current.state]:
            allowed = ", ".join(sorted(TRANSITIONS[current.state])) or "nenhum (estado final)"
            raise InvalidTransition(
                f"{video_id}: não dá para ir de '{current.state}' para '{new_state}'. Destinos válidos: {allowed}."
            )
        triage_json = json.dumps(triage, ensure_ascii=False) if triage is not None else None
        with self._conn:
            self._conn.execute(
                "UPDATE videos SET state = ?, reason = ?, triage_json = COALESCE(?, triage_json), attempts = 0, "
                "updated_at = ? WHERE video_id = ?",
                (new_state, reason, triage_json, _now(), video_id),
            )
        return self._require(video_id)

    def update_job(self, video_id: str, **artifacts: Any) -> VideoRecord:
        """Acrescenta artefatos ao trabalho do vídeo sem mudar o estado."""
        job = {**self._require(video_id).job, **artifacts}
        with self._conn:
            self._conn.execute("UPDATE videos SET job_json = ?, updated_at = ? WHERE video_id = ?",
                               (json.dumps(job, ensure_ascii=False), _now(), video_id))
        return self._require(video_id)

    def record_failure(self, video_id: str, error: str) -> VideoRecord:
        """Conta uma tentativa que deu errado; depois de MAX_ATTEMPTS o vídeo vai para FAILED."""
        current = self._require(video_id)
        attempts = current.attempts + 1
        state = State.FAILED if attempts >= MAX_ATTEMPTS else current.state
        with self._conn:
            self._conn.execute(
                "UPDATE videos SET state = ?, reason = ?, attempts = ?, updated_at = ? WHERE video_id = ?",
                (state, error, attempts, _now(), video_id),
            )
        return self._require(video_id)
