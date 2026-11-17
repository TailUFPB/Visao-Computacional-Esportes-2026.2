"""A fila do Scout: registro idempotente e máquina de estados."""

import pytest

from src.scout.config import ConfigError, parse_config
from src.scout.store import MAX_ATTEMPTS, InvalidTransition, ScoutStore, State, VideoMeta


def make_video(video_id: str = "abc123", duration_s: int = 900) -> VideoMeta:
    return VideoMeta(video_id=video_id, channel_id="UCpartner", channel_title="LPB", title="IFPB x BSL",
                     description="Jogo 8", published_at="2026-09-20T18:00:00Z", duration_s=duration_s)


@pytest.fixture
def store():
    with ScoutStore(":memory:") as opened:
        yield opened


def test_adding_the_same_video_twice_keeps_one_record(store):
    assert store.add_discovered(make_video()) is True

    assert store.add_discovered(make_video()) is False
    assert store.counts() == {State.DISCOVERED: 1}


def test_transition_stores_state_reason_and_triage(store):
    store.add_discovered(make_video())

    record = store.transition("abc123", State.AWAITING_FILE, reason="jogo completo", triage={"confidence": "high"})

    assert record.state == State.AWAITING_FILE
    assert record.reason == "jogo completo"
    assert record.triage == {"confidence": "high"}
    assert record.meta.url == "https://www.youtube.com/watch?v=abc123"


def test_transition_that_skips_steps_is_rejected(store):
    store.add_discovered(make_video())

    with pytest.raises(InvalidTransition, match="Destinos válidos"):
        store.transition("abc123", State.PUBLISHED)


def test_final_states_cannot_be_left(store):
    store.add_discovered(make_video())
    store.transition("abc123", State.REJECTED)

    with pytest.raises(InvalidTransition):
        store.transition("abc123", State.AWAITING_FILE)


def test_video_goes_to_failed_after_max_attempts(store):
    store.add_discovered(make_video())

    states = [store.record_failure("abc123", "API fora do ar").state for _ in range(MAX_ATTEMPTS)]

    assert states == [State.DISCOVERED] * (MAX_ATTEMPTS - 1) + [State.FAILED]
    assert store.get("abc123").reason == "API fora do ar"


def test_successful_transition_resets_the_attempt_counter(store):
    store.add_discovered(make_video())
    store.record_failure("abc123", "erro passageiro")

    assert store.transition("abc123", State.SUGGESTED).attempts == 0


def test_unknown_video_raises_key_error(store):
    with pytest.raises(KeyError):
        store.transition("nao-existe", State.REJECTED)


def test_config_reads_channels_and_settings():
    config = parse_config({
        "channels": [{"channel_id": "UCpartner", "name": "LPB", "kind": "partner", "league": "LPB 3x3"}],
        "settings": {"min_duration_s": 600, "triage_min_confidence": "medium"},
    })

    assert config.channel("UCpartner").league == "LPB 3x3"
    assert config.channel("UCoutro") is None
    assert (config.min_duration_s, config.triage_min_confidence) == (600, "medium")


@pytest.mark.parametrize("channel, message", [
    ({"channel_id": "@lpb", "kind": "partner"}, "começa com 'UC'"),
    ({"channel_id": "UCx", "kind": "amigo"}, "partner"),
    ({"channel_id": "UCx", "kind": "third_party", "allow_download": True}, "allow_download"),
])
def test_config_rejects_invalid_channels(channel, message):
    with pytest.raises(ConfigError, match=message):
        parse_config({"channels": [channel]})
