"""Triagem e descoberta de ponta a ponta, com o YouTube e o modelo de linguagem simulados."""

import json
from datetime import datetime
from types import SimpleNamespace

import httpx
import pytest

from src.scout.config import ChannelConfig, ConfigError, ScoutConfig, parse_config
from src.scout.discover import run_discovery
from src.scout.report import render_report
from src.scout.store import ScoutStore, State, VideoMeta
from src.scout.triage import (
    ClaudeTriager,
    FeatherlessTriager,
    TriageError,
    TriageResult,
    build_user_message,
    decide,
    make_triager,
)
from src.scout.youtube import YouTubeError

PARTNER = ChannelConfig(channel_id="UCpartner", name="LPB", kind="partner", league="LPB 3x3")
THIRD_PARTY = ChannelConfig(channel_id="UCthird", name="FPB", kind="third_party")
CONFIG = ScoutConfig(channels=(PARTNER, THIRD_PARTY), search_queries=("basquete 3x3",))


def make_video(video_id: str, channel_id: str = "UCpartner", duration_s: int = 900, title: str = "") -> VideoMeta:
    return VideoMeta(video_id=video_id, channel_id=channel_id, channel_title="Canal", title=title or f"Jogo {video_id}",
                     description="", published_at=f"2026-09-20T18:00:0{len(video_id) % 10}Z", duration_s=duration_s)


def make_result(**changes) -> TriageResult:
    base = {"is_basketball_3x3": True, "content_type": "full_game", "confidence": "high", "reason": "jogo completo"}
    return TriageResult(**{**base, **changes})


class FakeSource:
    def __init__(self, uploads: dict[str, list[VideoMeta]], found: list[VideoMeta] | None = None,
                 broken: str | None = None) -> None:
        self._uploads, self._found, self._broken = uploads, found or [], broken

    def list_uploads(self, channel_id: str, max_results: int = 25) -> list[VideoMeta]:
        if channel_id == self._broken:
            raise YouTubeError("cota esgotada")
        return self._uploads.get(channel_id, [])

    def search(self, query: str, max_results: int = 25) -> list[VideoMeta]:
        return self._found


class FakeTriager:
    def __init__(self, results: dict[str, TriageResult | Exception]) -> None:
        self._results = results
        self.calls: list[str] = []
        self.spent_usd = 0.0
        self.cost_per_call = 0.0
        self.credits: float | None = None

    def credits_usd(self) -> float | None:
        return self.credits

    def classify(self, video: VideoMeta, channel: ChannelConfig | None) -> TriageResult:
        self.calls.append(video.video_id)
        self.spent_usd += self.cost_per_call
        result = self._results.get(video.video_id, make_result())
        if isinstance(result, Exception):
            raise result
        return result


@pytest.fixture
def store():
    with ScoutStore(":memory:") as opened:
        yield opened


@pytest.mark.parametrize("result, channel, expected", [
    (make_result(), PARTNER, State.AWAITING_FILE),
    (make_result(content_type="multi_game_broadcast"), PARTNER, State.AWAITING_FILE),
    (make_result(confidence="medium"), PARTNER, State.SUGGESTED),
    (make_result(), THIRD_PARTY, State.SUGGESTED),
    (make_result(), None, State.SUGGESTED),
    (make_result(is_basketball_3x3=False), PARTNER, State.REJECTED),
    (make_result(content_type="highlights"), PARTNER, State.REJECTED),
])
def test_decide_maps_classification_to_state(result, channel, expected):
    state, reason = decide(result, channel, min_confidence="high")

    assert state == expected
    assert reason


def test_discovery_routes_videos_by_channel_kind_and_classification(store):
    source = FakeSource(
        uploads={"UCpartner": [make_video("jogo"), make_video("short", duration_s=40), make_video("cortes")],
                 "UCthird": [make_video("terceiro", channel_id="UCthird")]},
        found=[make_video("achado", channel_id="UCdesconhecido")],
    )
    triager = FakeTriager({"cortes": make_result(content_type="highlights")})

    summary = run_discovery(CONFIG, store, source, triager)

    states = {decision.video.video_id: decision.state for decision in summary.decisions}
    assert states == {"jogo": State.AWAITING_FILE, "short": State.REJECTED, "cortes": State.REJECTED,
                      "terceiro": State.SUGGESTED, "achado": State.SUGGESTED}
    assert summary.new_videos == 5 and summary.errors == ()
    assert "short" not in triager.calls  # filtro de duração roda antes do modelo
    assert store.get("jogo").triage["content_type"] == "full_game"


def test_running_discovery_twice_does_not_triage_again(store):
    source = FakeSource(uploads={"UCpartner": [make_video("jogo")]})
    triager = FakeTriager({})
    run_discovery(CONFIG, store, source, triager)

    second = run_discovery(CONFIG, store, source, triager)

    assert (second.new_videos, second.decisions) == (0, ())
    assert triager.calls == ["jogo"]


def test_one_failing_channel_or_video_does_not_stop_the_run(store):
    source = FakeSource(uploads={"UCthird": [make_video("ok", channel_id="UCthird"),
                                             make_video("falha", channel_id="UCthird")]}, broken="UCpartner")
    triager = FakeTriager({"falha": TriageError("API fora do ar")})

    summary = run_discovery(CONFIG, store, source, triager)

    assert [decision.video.video_id for decision in summary.decisions] == ["ok"]
    assert len(summary.errors) == 2
    failed = store.get("falha")
    assert (failed.state, failed.attempts) == (State.DISCOVERED, 1)  # fica para a próxima execução


def test_report_lists_what_needs_action_first(store):
    source = FakeSource(uploads={"UCpartner": [make_video("jogo", title="IFPB x BSL")],
                                 "UCthird": [make_video("terceiro", channel_id="UCthird", title="Final Paulista")]})
    summary = run_discovery(CONFIG, store, source, FakeTriager({}))

    text = render_report(summary, store.counts(), datetime(2026, 11, 16, 22, 0))

    assert "2 vídeos novos, 2 triados, 0 erros" in text
    assert text.index("IFPB x BSL") < text.index("Final Paulista")
    assert "https://www.youtube.com/watch?v=jogo" in text


def test_user_message_carries_metadata_and_truncates_long_descriptions():
    video = VideoMeta(video_id="v", channel_id="UCpartner", channel_title="LPB", title="IFPB x BSL",
                      description="x" * 10_000, published_at="2026-09-20T18:00:00Z", duration_s=900)

    message = build_user_message(video, PARTNER)

    assert "<titulo>IFPB x BSL</titulo>" in message and "LPB 3x3" in message
    assert len(message) < 5_000


class FakeMessages:
    def __init__(self, response: SimpleNamespace) -> None:
        self._response = response
        self.kwargs: dict = {}

    def parse(self, **kwargs) -> SimpleNamespace:
        self.kwargs = kwargs
        return self._response


def make_claude_triager(response: SimpleNamespace) -> tuple[ClaudeTriager, FakeMessages]:
    messages = FakeMessages(response)
    client = SimpleNamespace(beta=SimpleNamespace(messages=messages))
    return ClaudeTriager(client=client, model="modelo-de-teste"), messages


def test_claude_triager_returns_the_parsed_classification():
    triager, messages = make_claude_triager(SimpleNamespace(stop_reason="end_turn", parsed_output=make_result()))

    result = triager.classify(make_video("jogo"), PARTNER)

    assert result.content_type == "full_game"
    assert messages.kwargs["model"] == "modelo-de-teste"
    assert messages.kwargs["output_format"] is TriageResult


@pytest.mark.parametrize("response", [
    SimpleNamespace(stop_reason="refusal", parsed_output=None),
    SimpleNamespace(stop_reason="max_tokens", parsed_output=None),
    SimpleNamespace(stop_reason="end_turn", parsed_output=None),
])
def test_claude_triager_raises_when_there_is_no_usable_answer(response):
    triager, _ = make_claude_triager(response)

    with pytest.raises(TriageError):
        triager.classify(make_video("jogo"), PARTNER)


def test_triage_stops_at_the_budget_and_leaves_the_rest_for_the_next_run(store):
    source = FakeSource(uploads={"UCpartner": [make_video("a"), make_video("bb"), make_video("ccc")]})
    triager = FakeTriager({})
    triager.cost_per_call = 0.03
    config = ScoutConfig(channels=(PARTNER,), triage_budget_usd_per_run=0.05)

    summary = run_discovery(config, store, source, triager)

    assert len(triager.calls) == 2 and summary.deferred == 1
    assert summary.spent_usd == pytest.approx(0.06)
    assert store.counts()[State.DISCOVERED] == 1
    assert "1 vídeos ficaram para a próxima execução" in render_report(summary, store.counts(), datetime(2026, 11, 16))


def test_triage_does_not_run_when_the_balance_is_below_the_minimum(store):
    source = FakeSource(uploads={"UCpartner": [make_video("a")]})
    triager = FakeTriager({})
    triager.credits = 0.4

    summary = run_discovery(CONFIG, store, source, triager)

    assert triager.calls == [] and summary.deferred == 1
    assert "abaixo do mínimo" in summary.errors[0]
    assert store.get("a").state == State.DISCOVERED


def featherless_triager(handler) -> FeatherlessTriager:
    return FeatherlessTriager(api_key="chave-de-teste", http=httpx.Client(transport=httpx.MockTransport(handler)))


def completion(content: str, cost: float = 0.00005) -> httpx.Response:
    return httpx.Response(200, json={"choices": [{"message": {"content": content}}], "usage": {"cost": cost}})


def test_featherless_triager_parses_the_answer_and_adds_up_the_cost():
    bodies: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/plan"):
            return httpx.Response(200, json={"credits": "24.965534150"})
        assert request.headers["Authorization"] == "Bearer chave-de-teste"
        bodies.append(json.loads(request.content))
        return completion(make_result(team_a="IFPB", team_b="BSL").model_dump_json())

    triager = featherless_triager(handler)
    first = triager.classify(make_video("jogo"), PARTNER)
    triager.classify(make_video("outro"), PARTNER)

    assert (first.team_a, first.content_type) == ("IFPB", "full_game")
    assert triager.spent_usd == pytest.approx(0.0001)
    assert triager.credits_usd() == pytest.approx(24.9655, abs=1e-4)
    body = bodies[0]
    assert (body["model"], body["temperature"], body["max_tokens"]) == ("microsoft/phi-4", 0, 300)
    assert body["response_format"]["type"] == "json_schema"


def test_featherless_triager_charges_for_an_answer_it_cannot_use():
    triager = featherless_triager(lambda request: completion('{"is_basketball_3x3": tr'))

    with pytest.raises(TriageError, match="formato esperado"):
        triager.classify(make_video("jogo"), PARTNER)

    assert triager.spent_usd == pytest.approx(0.00005)


@pytest.mark.parametrize("status, message", [(401, "FEATHERLESS_API_KEY"), (402, "créditos"), (500, "respondeu 500")])
def test_featherless_triager_explains_api_errors(status, message):
    triager = featherless_triager(lambda request: httpx.Response(status, text="erro"))

    with pytest.raises(TriageError, match=message):
        triager.classify(make_video("jogo"), PARTNER)
    assert triager.credits_usd() is None  # saldo ilegível não derruba a execução


def test_make_triager_picks_the_provider_and_requires_its_key(monkeypatch):
    monkeypatch.setenv("FEATHERLESS_API_KEY", "chave-de-teste")
    assert isinstance(make_triager("featherless", "Qwen/Qwen2.5-14B-Instruct"), FeatherlessTriager)

    monkeypatch.delenv("FEATHERLESS_API_KEY")
    with pytest.raises(TriageError, match="FEATHERLESS_API_KEY"):
        make_triager("featherless")


def test_config_reads_the_triage_provider_and_budget():
    config = parse_config({"settings": {"triage_provider": "anthropic", "triage_budget_usd_per_run": 0.2}})

    assert (config.triage_provider, config.triage_budget_usd_per_run, config.min_credits_usd) == ("anthropic", 0.2, 1.0)
    assert ScoutConfig(channels=()).triage_provider == "featherless"
    with pytest.raises(ConfigError, match="triage_provider"):
        parse_config({"settings": {"triage_provider": "openai"}})
