"""Cliente do YouTube contra uma API simulada (httpx.MockTransport); nenhuma chamada sai da máquina."""

import httpx
import pytest

from src.scout.youtube import YouTubeClient, YouTubeError, parse_duration, uploads_playlist_id

API_KEY = "chave-de-teste"


def video_item(video_id: str, duration: str = "PT12M30S", live: str = "none") -> dict:
    return {
        "id": video_id,
        "snippet": {"channelId": "UCpartner", "channelTitle": "LPB", "title": f"Jogo {video_id}",
                    "description": "3x3", "publishedAt": "2026-09-20T18:00:00Z", "liveBroadcastContent": live},
        "contentDetails": {"duration": duration},
    }


def make_client(handler) -> YouTubeClient:
    return YouTubeClient(API_KEY, http=httpx.Client(transport=httpx.MockTransport(handler)))


@pytest.mark.parametrize("iso, seconds", [
    ("PT12M30S", 750), ("PT1H2M3S", 3723), ("PT45S", 45), ("P1DT1H", 90000), ("P0D", 0),
])
def test_parse_duration(iso, seconds):
    assert parse_duration(iso) == seconds


def test_parse_duration_rejects_unknown_format():
    with pytest.raises(ValueError):
        parse_duration("12:30")


def test_uploads_playlist_swaps_the_channel_prefix():
    assert uploads_playlist_id("UCabc123") == "UUabc123"


def test_list_uploads_returns_finished_videos_and_sends_the_key_in_a_header():
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if request.url.path.endswith("/playlistItems"):
            return httpx.Response(200, json={"items": [
                {"contentDetails": {"videoId": "v1"}}, {"contentDetails": {"videoId": "v2"}},
            ]})
        return httpx.Response(200, json={"items": [video_item("v2", live="upcoming"), video_item("v1")]})

    videos = make_client(handler).list_uploads("UCpartner", max_results=10)

    assert [(v.video_id, v.duration_s) for v in videos] == [("v1", 750)]
    assert seen[0].url.params["playlistId"] == "UUpartner"
    assert all(request.headers["X-goog-api-key"] == API_KEY for request in seen)
    assert all(API_KEY not in str(request.url) for request in seen)


def test_search_looks_up_details_of_the_ids_it_finds():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/search"):
            assert request.url.params["q"] == "basquete 3x3"
            return httpx.Response(200, json={"items": [{"id": {"videoId": "v9"}}]})
        assert request.url.params["id"] == "v9"
        return httpx.Response(200, json={"items": [video_item("v9", "PT1H")]})

    videos = make_client(handler).search("basquete 3x3")

    assert [(v.video_id, v.duration_s) for v in videos] == [("v9", 3600)]


def test_quota_error_explains_what_happened():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(403, json={"error": {
            "code": 403, "message": "The request cannot be completed because you have exceeded your quota.",
            "errors": [{"reason": "quotaExceeded"}],
        }})

    with pytest.raises(YouTubeError, match="cota diária"):
        make_client(handler).list_uploads("UCpartner")


def test_network_failure_becomes_youtube_error():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("sem rede")

    with pytest.raises(YouTubeError, match="Não foi possível falar"):
        make_client(handler).list_uploads("UCpartner")


def test_missing_api_key_is_reported_before_any_call():
    with pytest.raises(YouTubeError, match="YOUTUBE_API_KEY"):
        YouTubeClient("")
