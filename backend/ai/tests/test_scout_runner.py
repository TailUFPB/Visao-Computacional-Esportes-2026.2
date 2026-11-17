"""Execução completa: busca do arquivo, limite de jogos por execução, trava e aviso."""

import json
from pathlib import Path

import httpx
import pytest

from src.scout.acquire import acquire, find_partner_file
from src.scout.calibration import CalibrationMatch
from src.scout.config import ChannelConfig, ScoutConfig
from src.scout.jobs import Steps
from src.scout.prepare import Prepared, StepError
from src.scout.report import render_jobs
from src.scout.runner import AlreadyRunning, RunLock, notify, run_once
from src.scout.store import ScoutStore, State, VideoMeta
from src.scout.triage import TriageResult

GOOD_RESULTS = {
    "schema_version": 1, "game": {"slug": "j", "title": "j", "duration_s": 600.0},
    "teams": [{"key": "0", "name": "Time claro"}, {"key": "1", "name": "Time escuro"}],
    "players": [{"track_id": i, "max_speed_kmh": 24.0} for i in range(6)],
    "shots": [{"frame": i} for i in range(40)],
}


def make_video(video_id: str) -> VideoMeta:
    return VideoMeta(video_id=video_id, channel_id="UCpartner", channel_title="LPB", title=f"Jogo {video_id}",
                     description="", published_at=f"2026-09-2{video_id[-1]}T10:00:00Z", duration_s=900)


class FakeSource:
    def __init__(self, videos: list[VideoMeta]) -> None:
        self._videos = videos

    def list_uploads(self, channel_id: str, max_results: int = 25) -> list[VideoMeta]:
        return self._videos

    def search(self, query: str, max_results: int = 25) -> list[VideoMeta]:
        return []


class FakeTriager:
    spent_usd = 0.0

    def credits_usd(self) -> float | None:
        return None

    def classify(self, video: VideoMeta, channel: ChannelConfig | None) -> TriageResult:
        return TriageResult(is_basketball_3x3=True, content_type="full_game", confidence="high", reason="jogo")


def make_steps(tmp_path: Path, published: list[str]) -> Steps:
    def run_pipeline(video, calibration, segments, extra_args) -> Path:
        path = tmp_path / f"{video.stem}.json"
        path.write_text(json.dumps(GOOD_RESULTS), encoding="utf-8")
        return path

    def publish(payload: dict) -> str:
        published.append(payload["game"]["slug"])
        return "https://api.exemplo/v1/games/" + payload["game"]["slug"]

    return Steps(
        prepare=lambda source, work: Prepared(clean_video=source, segments=None, kept_fraction=1.0),
        find_calibration=lambda video, candidates: CalibrationMatch(tmp_path / "c.json", 0.2),
        run_pipeline=run_pipeline, publish=publish,
    )


@pytest.fixture
def store():
    with ScoutStore(":memory:") as opened:
        yield opened


def make_config(tmp_path: Path, **changes) -> ScoutConfig:
    channel = ChannelConfig(channel_id="UCpartner", name="LPB", kind="partner", file_source=str(tmp_path / "entregues"))
    return ScoutConfig(channels=(channel,), **changes)


def test_run_publishes_delivered_games_and_leaves_the_rest_waiting(store, tmp_path):
    config = make_config(tmp_path)
    delivered = tmp_path / "entregues" / "IFPB x BSL [jogo1].mp4"
    delivered.parent.mkdir()
    delivered.write_bytes(b"video")
    work = tmp_path / "work"
    (work / "jogo1").mkdir(parents=True)
    published: list[str] = []

    result = run_once(config, store, FakeSource([make_video("jogo1"), make_video("jogo2")]), FakeTriager(),
                      make_steps(tmp_path, published), acquire, work)

    assert [job.meta.video_id for job in result.jobs] == ["jogo1"]
    assert store.get("jogo1").state == State.PUBLISHED and len(published) == 1
    assert store.get("jogo2").state == State.AWAITING_FILE  # o parceiro ainda não entregou
    assert delivered.is_file() and not (work / "jogo1").exists()  # só a cópia de trabalho é apagada
    assert "Publicados" in render_jobs(result.jobs)


def test_run_stops_at_the_job_limit(store, tmp_path):
    config = make_config(tmp_path, max_jobs_per_run=1)
    (tmp_path / "entregues").mkdir()
    for video_id in ("jogo1", "jogo2"):
        (tmp_path / "entregues" / f"{video_id}.mp4").write_bytes(b"video")

    result = run_once(config, store, FakeSource([make_video("jogo1"), make_video("jogo2")]), FakeTriager(),
                      make_steps(tmp_path, []), acquire, tmp_path / "work")

    assert len(result.jobs) == 1
    assert sorted(store.counts().items()) == [(State.AWAITING_FILE, 1), (State.PUBLISHED, 1)]


def test_download_failure_is_recorded_without_stopping_the_run(store, tmp_path):
    config = make_config(tmp_path)

    def broken_acquire(channel, video, download_dir):
        raise StepError("yt-dlp falhou")

    result = run_once(config, store, FakeSource([make_video("jogo1")]), FakeTriager(), make_steps(tmp_path, []),
                      broken_acquire, tmp_path / "work")

    assert result.jobs[0].attempts == 1 and "yt-dlp falhou" in result.jobs[0].reason


def test_partner_file_is_found_by_the_video_id_in_its_name(tmp_path):
    channel = ChannelConfig(channel_id="UCpartner", name="LPB", kind="partner", file_source=str(tmp_path))
    (tmp_path / "LPB1").mkdir()
    (tmp_path / "LPB1" / "final [jogo1].MP4").write_bytes(b"video")
    (tmp_path / "LPB1" / "jogo1.txt").write_text("anotações", encoding="utf-8")

    assert find_partner_file(channel, make_video("jogo1")).name == "final [jogo1].MP4"
    assert find_partner_file(channel, make_video("jogo2")) is None


def test_download_only_happens_for_partners_that_allowed_it(tmp_path):
    commands: list[list[str]] = []
    video = make_video("jogo1")

    def fake_download(command):
        commands.append(list(command))
        (tmp_path / "jogo1.mp4").write_bytes(b"video")

    third_party = ChannelConfig(channel_id="UCthird", name="FPB", kind="third_party")
    partner = ChannelConfig(channel_id="UCpartner", name="LPB", kind="partner")
    allowed = ChannelConfig(channel_id="UCpartner", name="LPB", kind="partner", allow_download=True)

    assert acquire(third_party, video, tmp_path, fake_download) is None
    assert acquire(None, video, tmp_path, fake_download) is None
    assert acquire(partner, video, tmp_path, fake_download) is None
    assert commands == []
    assert acquire(allowed, video, tmp_path, fake_download) == tmp_path / "jogo1.mp4"
    assert commands[0][:2] == ["uvx", "yt-dlp@latest"] and commands[0][-1] == video.url


def test_lock_blocks_a_second_run_and_is_released_at_the_end(tmp_path):
    lock_path = tmp_path / "scout.lock"

    with RunLock(lock_path):
        with pytest.raises(AlreadyRunning, match="em andamento"):
            with RunLock(lock_path):
                pass

    assert not lock_path.exists()


def test_notify_sends_a_short_message_and_survives_a_broken_webhook():
    bodies: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return httpx.Response(204 if len(bodies) == 1 else 500)

    http = httpx.Client(transport=httpx.MockTransport(handler))

    assert notify("x" * 5000, "https://hooks.exemplo/abc", http) is True
    assert len(bodies[0]["content"]) < 2000 and bodies[0]["content"] == bodies[0]["text"]
    assert notify("resumo", "https://hooks.exemplo/abc", http) is False
    assert notify("resumo", None, http) is False
