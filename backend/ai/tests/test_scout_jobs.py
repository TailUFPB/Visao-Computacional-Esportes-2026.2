"""Do arquivo à publicação: limiares, preparo e orquestração, sem GPU, sem ffmpeg e sem rede."""

import json
from pathlib import Path

import httpx
import pytest

from src.export.publish import PublishError, post_results, with_metadata
from src.scout.calibration import CalibrationMatch, find_calibration
from src.scout.config import ChannelConfig, ScoutConfig
from src.scout.jobs import Steps, advance, approve, build_payload, reject
from src.scout.prepare import Prepared, StepError, cut_seconds, prepare
from src.scout.process import results_path, run_pipeline
from src.scout.quality import QualityThresholds, evaluate
from src.scout.store import MAX_ATTEMPTS, ScoutStore, State, VideoMeta

VIDEO_ID = "Ab_1-xyz"
CHANNEL = ChannelConfig(channel_id="UCpartner", name="LPB", kind="partner", league="LPB 3x3",
                        calibrations=("assets/calibration/ginasio.json",))
CONFIG = ScoutConfig(channels=(CHANNEL,), pipeline_args=("--roster-limit",))
TRIAGE = {"team_a": "IFPB", "team_b": "BSL", "league": None, "played_at": "2026-09-20"}


def make_results(players: int = 6, shots: int = 40, duration_s: float = 600.0, max_speed: float = 24.0) -> dict:
    return {
        "schema_version": 1,
        "game": {"slug": "jogo", "title": "jogo", "duration_s": duration_s},
        "teams": [{"key": "0", "name": "Time claro"}, {"key": "1", "name": "Time escuro"}],
        "players": [{"track_id": i, "max_speed_kmh": max_speed} for i in range(players)],
        "shots": [{"frame": i} for i in range(shots)],
    }


def test_good_game_passes_every_threshold():
    report = evaluate(make_results(), reprojection_error_m=0.18, kept_fraction=0.9, thresholds=QualityThresholds())

    assert report.passed and report.failures == ()


@pytest.mark.parametrize("failing, changes", [
    ("calibração", {"reprojection_error_m": 0.45}),
    ("calibração", {"reprojection_error_m": None}),
    ("plano aberto", {"kept_fraction": 0.35}),
    ("jogadores", {"results": make_results(players=180)}),  # IDs fragmentados
    ("arremessos", {"results": make_results(shots=300)}),
    ("arremessos", {"results": make_results(shots=0)}),
    ("velocidade", {"results": make_results(max_speed=32.4)}),  # travada no teto
    ("duração", {"results": make_results(duration_s=18_000.0, shots=400)}),  # transmissão inteira
])
def test_known_pipeline_problems_send_the_game_to_review(failing, changes):
    arguments = {"results": make_results(), "reprojection_error_m": 0.18, "kept_fraction": 0.9, **changes}

    report = evaluate(thresholds=QualityThresholds(), **arguments)

    assert failing in [check.name for check in report.failures]
    assert failing in report.summary()


def test_cut_seconds_sums_only_the_rows_of_the_video(tmp_path):
    cuts = tmp_path / "cortes.csv"
    cuts.write_text("video,inicio,fim,motivo\njogo.mp4,00:00:10.00,00:00:40.00,fora\n"
                    "jogo.mp4,00:01:00.00,00:01:30.50,fora\noutro.mp4,00:00:00.00,00:05:00.00,fora\n", encoding="utf-8")

    assert cut_seconds(cuts, "jogo.mp4") == pytest.approx(60.5)


def test_prepare_without_cuts_keeps_the_original_video(tmp_path):
    raw = tmp_path / "jogo.mp4"
    raw.write_bytes(b"video")
    commands: list[list[str]] = []

    prepared = prepare(raw, tmp_path / "work", run=lambda command: commands.append(list(command)))

    assert prepared.kept_fraction == 1.0 and prepared.segments is None
    assert prepared.clean_video.read_bytes() == b"video"
    assert len(commands) == 1 and commands[0][1].endswith("detectar_plano_aberto.py")


def test_prepare_with_cuts_cleans_the_video_and_lists_the_splices(tmp_path):
    raw = tmp_path / "jogo.mp4"
    raw.write_bytes(b"video")
    work = tmp_path / "work"

    def fake_run(command):
        script = Path(command[1]).name
        if script == "detectar_plano_aberto.py":
            (work / "cortes.csv").write_text("video,inicio,fim,motivo\njogo.mp4,00:00:00.00,00:02:00.00,fora\n",
                                             encoding="utf-8")
        elif script == "remover_trechos.py":
            (work / "clean").mkdir()
            (work / "clean" / "jogo.mp4").write_bytes(b"limpo")

    prepared = prepare(raw, work, run=fake_run, duration_of=lambda video: 600.0)

    assert prepared.kept_fraction == pytest.approx(0.8)
    assert prepared.clean_video == work / "clean" / "jogo.mp4"
    assert prepared.segments == work / "emendas.json"


def test_prepare_reports_a_missing_file(tmp_path):
    with pytest.raises(StepError, match="não encontrado"):
        prepare(tmp_path / "sumiu.mp4", tmp_path / "work", run=lambda command: None)


def test_find_calibration_returns_the_first_candidate_whose_framing_matches(tmp_path):
    other, same = tmp_path / "outro.json", tmp_path / "mesmo.json"
    other.write_text(json.dumps({"video": "outro.mp4", "reprojection_error_m": 0.1}), encoding="utf-8")
    same.write_text(json.dumps({"video": "mesmo.mp4", "reprojection_error_m": 0.2}), encoding="utf-8")

    match = find_calibration(tmp_path / "novo.mp4", [tmp_path / "nao-existe.json", other, same],
                             matcher=lambda calibration, video: calibration["video"] == "mesmo.mp4")

    assert match == CalibrationMatch(path=same, reprojection_error_m=0.2)
    assert find_calibration(tmp_path / "novo.mp4", [other], matcher=lambda calibration, video: False) is None


def test_run_pipeline_builds_the_command_and_requires_the_results_file(tmp_path):
    commands: list[list[str]] = []
    video = tmp_path / "jogo-que-nao-roda.mp4"

    with pytest.raises(StepError, match="sem gerar"):
        run_pipeline(video, tmp_path / "c.json", tmp_path / "e.json", ["--roster-limit"],
                     run=lambda command: commands.append(list(command)))

    assert commands[0][1].endswith("main_3x3.py")
    assert commands[0][2:] == ["--video", str(video), "--calibration", str(tmp_path / "c.json"),
                               "--segments", str(tmp_path / "e.json"), "--roster-limit"]
    assert results_path(video).parts[-4:] == ("outputs", "jogo-que-nao-roda", "stats", "results.json")


def test_with_metadata_does_not_change_the_original_results():
    results = make_results()

    payload = with_metadata(results, title="IFPB x BSL", league="LPB 3x3", team_names={"0": "IFPB"})

    assert payload["game"]["slug"] == "ifpb-x-bsl" and payload["game"]["league"] == "LPB 3x3"
    assert [team["name"] for team in payload["teams"]] == ["IFPB", "Time escuro"]
    assert results["game"]["title"] == "jogo" and results["teams"][0]["name"] == "Time claro"


def test_post_results_sends_the_token_and_reports_refusals():
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(201 if len(seen) == 1 else 422, json={"error": "payload inválido"})

    http = httpx.Client(transport=httpx.MockTransport(handler))
    payload = with_metadata(make_results(), title="IFPB x BSL")

    assert post_results(payload, "https://api.exemplo/", "segredo", http) == "https://api.exemplo/v1/games/ifpb-x-bsl"
    assert seen[0].headers["Authorization"] == "Bearer segredo"
    with pytest.raises(PublishError, match="422"):
        post_results(payload, "https://api.exemplo", "segredo", http)
    with pytest.raises(PublishError, match="SPOTAI_INGEST_TOKEN"):
        post_results(payload, "https://api.exemplo", None, http)


class FakeSteps:
    """Etapas simuladas que registram o que foi chamado e gravam um results.json de verdade."""

    def __init__(self, tmp_path: Path, results: dict | None = None, calibration_matches: bool = True,
                 pipeline_error: str | None = None) -> None:
        self._tmp, self._results = tmp_path, results or make_results()
        self._matches, self._pipeline_error = calibration_matches, pipeline_error
        self.calls: list[str] = []
        self.published: list[dict] = []
        self.pipeline_args: tuple = ()

    def prepare(self, source: Path, work_dir: Path) -> Prepared:
        self.calls.append("prepare")
        return Prepared(clean_video=self._tmp / "limpo.mp4", segments=self._tmp / "emendas.json", kept_fraction=0.9)

    def find_calibration(self, video: Path, candidates) -> CalibrationMatch | None:
        self.calls.append("find_calibration")
        assert [str(c).replace("\\", "/") for c in candidates] == list(CHANNEL.calibrations)
        return CalibrationMatch(self._tmp / "ginasio.json", 0.18) if self._matches else None

    def run_pipeline(self, video: Path, calibration: Path, segments: Path | None, extra_args) -> Path:
        self.calls.append("run_pipeline")
        self.pipeline_args = (video, calibration, segments, tuple(extra_args))
        if self._pipeline_error:
            raise StepError(self._pipeline_error)
        path = self._tmp / "results.json"
        path.write_text(json.dumps(self._results), encoding="utf-8")
        return path

    def publish(self, payload: dict) -> str:
        self.calls.append("publish")
        self.published.append(payload)
        return f"https://api.exemplo/v1/games/{payload['game']['slug']}"

    def as_steps(self) -> Steps:
        return Steps(prepare=self.prepare, find_calibration=self.find_calibration,
                     run_pipeline=self.run_pipeline, publish=self.publish)


@pytest.fixture
def store():
    with ScoutStore(":memory:") as opened:
        opened.add_discovered(VideoMeta(video_id=VIDEO_ID, channel_id="UCpartner", channel_title="LPB",
                                        title="LPB 3x3 - Jogo 8", description="", duration_s=900,
                                        published_at="2026-09-21T10:00:00Z"))
        opened.transition(VIDEO_ID, State.AWAITING_FILE, triage=TRIAGE)
        yield opened


def test_good_game_goes_from_file_to_published_in_one_run(store, tmp_path):
    fake = FakeSteps(tmp_path)

    record = advance(store, VIDEO_ID, CONFIG, fake.as_steps(), tmp_path, file=tmp_path / "bruto.mp4")

    assert record.state == State.PUBLISHED
    assert fake.calls == ["prepare", "find_calibration", "run_pipeline", "publish"]
    assert fake.pipeline_args == (tmp_path / "limpo.mp4", tmp_path / "ginasio.json", tmp_path / "emendas.json",
                                  ("--roster-limit",))
    game = fake.published[0]["game"]
    assert (game["title"], game["league"], game["played_at"]) == ("IFPB x BSL", "LPB 3x3", "2026-09-20")
    assert game["slug"] == "ifpb-x-bsl-ab-1-xyz"
    assert game["video_url"] == f"https://www.youtube.com/watch?v={VIDEO_ID}"


def test_without_a_file_the_video_waits(store, tmp_path):
    fake = FakeSteps(tmp_path)

    record = advance(store, VIDEO_ID, CONFIG, fake.as_steps(), tmp_path)

    assert record.state == State.AWAITING_FILE and fake.calls == []


def test_game_without_matching_calibration_waits_and_resumes_when_one_is_given(store, tmp_path):
    fake = FakeSteps(tmp_path, calibration_matches=False)
    manual = tmp_path / "manual.json"
    manual.write_text(json.dumps({"reprojection_error_m": 0.12}), encoding="utf-8")

    waiting = advance(store, VIDEO_ID, CONFIG, fake.as_steps(), tmp_path, file=tmp_path / "bruto.mp4")
    done = advance(store, VIDEO_ID, CONFIG, fake.as_steps(), tmp_path, calibration=manual)

    assert waiting.state == State.AWAITING_CALIBRATION and "calibrate_3x3_court.py" in waiting.reason
    assert done.state == State.PUBLISHED
    assert fake.calls.count("prepare") == 1  # retomou sem refazer o preparo
    assert fake.pipeline_args[1] == manual


def test_game_that_fails_the_thresholds_is_not_published_until_a_human_approves(store, tmp_path):
    fake = FakeSteps(tmp_path, results=make_results(players=180))

    record = advance(store, VIDEO_ID, CONFIG, fake.as_steps(), tmp_path, file=tmp_path / "bruto.mp4")

    assert record.state == State.IN_REVIEW and "jogadores" in record.reason
    assert fake.published == []

    approved = approve(store, VIDEO_ID, CONFIG, fake.as_steps(), {"0": "IFPB", "1": "BSL"})

    assert approved.state == State.PUBLISHED
    assert [team["name"] for team in fake.published[0]["teams"]] == ["IFPB", "BSL"]


def test_pipeline_failure_is_recorded_and_retried_up_to_the_limit(store, tmp_path):
    fake = FakeSteps(tmp_path, pipeline_error="CUDA out of memory")
    file = tmp_path / "bruto.mp4"

    states = [advance(store, VIDEO_ID, CONFIG, fake.as_steps(), tmp_path, file=file).state for _ in range(MAX_ATTEMPTS)]

    assert states == [State.READY] * (MAX_ATTEMPTS - 1) + [State.FAILED]
    assert "CUDA out of memory" in store.get(VIDEO_ID).reason
    assert fake.calls.count("prepare") == 1


def test_approve_releases_a_suggestion_and_refuses_other_states(store, tmp_path):
    fake = FakeSteps(tmp_path)
    store.add_discovered(VideoMeta(video_id="terceiro", channel_id="UCthird", channel_title="FPB", title="Final",
                                   description="", published_at="2026-09-21T10:00:00Z", duration_s=900))
    store.transition("terceiro", State.SUGGESTED)

    assert approve(store, "terceiro", CONFIG, fake.as_steps()).state == State.AWAITING_FILE
    with pytest.raises(ValueError, match="só dá para aprovar"):
        approve(store, VIDEO_ID, CONFIG, fake.as_steps())
    assert reject(store, "terceiro", "sem autorização").state == State.REJECTED


def test_payload_falls_back_to_the_video_title_when_triage_has_no_teams(store):
    record = store.get(VIDEO_ID)
    record_without_teams = type(record)(**{**record.__dict__, "triage": {}})

    payload = build_payload(record_without_teams, make_results(), CONFIG)

    assert payload["game"]["title"] == "LPB 3x3 - Jogo 8"
    assert payload["game"]["league"] == "LPB 3x3"
