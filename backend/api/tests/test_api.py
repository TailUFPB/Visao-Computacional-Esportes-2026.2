"""Testes da API com o repositório em memória e com o Supabase simulado (httpx.MockTransport)."""

import json

import httpx
import pytest
from fastapi.testclient import TestClient

from spotai_api.app import create_app
from spotai_api.config import SAMPLE_DATA_DIR, Settings
from spotai_api.repository import MemoryRepository, SupabaseRepository
from spotai_api.schemas import IngestPayload

TOKEN = "segredo-de-teste"


def demo_payload(slug: str = "jogo-teste") -> dict:
    return {
        "schema_version": 1,
        "game": {"slug": slug, "title": "Jogo teste", "court_width_m": 15, "court_length_m": 11},
        "teams": [{"key": "0", "name": "Claros", "color": "#ffffff", "distance_m": 120.5}],
        "players": [
            {"track_id": 3, "team_key": "0", "distance_m": 120.5, "avg_speed_kmh": 6.1, "max_speed_kmh": 21.0,
             "area_m2": 40.0, "active_time_s": 71.0, "frames": 2130,
             "heatmap": {"cell_m": 0.5, "grid": [[0, 1], [2, 3]]}},
            {"track_id": 9, "team_key": None, "distance_m": 10.0, "avg_speed_kmh": 3.0, "max_speed_kmh": 9.0,
             "area_m2": 4.0, "active_time_s": 12.0, "frames": 360},
        ],
        "shots": [{"frame": 100, "track_id": 3, "x_m": 7.5, "y_m": 6.0, "result": "make"}],
        "run": {"pipeline_version": "test"},
    }


@pytest.fixture
def client() -> TestClient:
    settings = Settings(ingest_token=TOKEN)
    return TestClient(create_app(settings, MemoryRepository()))


def test_health_reports_memory_storage(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["storage"] == "memory"


def test_ingest_requires_valid_token(client):
    assert client.post("/v1/ingest", json=demo_payload()).status_code == 401
    wrong = client.post("/v1/ingest", json=demo_payload(), headers={"Authorization": "Bearer errado"})
    assert wrong.status_code == 401
    assert wrong.json()["error"] == "Token de ingestão inválido"


def test_ingest_disabled_without_configured_token():
    client = TestClient(create_app(Settings(), MemoryRepository()))
    response = client.post("/v1/ingest", json=demo_payload(), headers={"Authorization": "Bearer x"})
    assert response.status_code == 503


def test_ingest_then_read_game_and_player(client):
    created = client.post("/v1/ingest", json=demo_payload(), headers={"Authorization": f"Bearer {TOKEN}"})
    assert created.status_code == 201
    assert created.json()["data"] == {"slug": "jogo-teste"}

    games = client.get("/v1/games").json()
    assert games["meta"]["total"] == 1
    summary = games["data"][0]
    assert summary["players_count"] == 2
    assert summary["shots_count"] == 1
    assert summary["total_distance_m"] == 130.5

    detail = client.get("/v1/games/jogo-teste").json()["data"]
    assert [p["track_id"] for p in detail["players"]] == [3, 9]  # ordenado por distância

    player = client.get("/v1/games/jogo-teste/players/3").json()["data"]
    assert player["team"]["name"] == "Claros"
    assert len(player["shots"]) == 1


def test_unknown_game_and_player_return_404_envelope(client):
    response = client.get("/v1/games/nao-existe")
    assert response.status_code == 404
    assert response.json() == {"data": None, "error": "Jogo 'nao-existe' não encontrado", "meta": None}
    client.post("/v1/ingest", json=demo_payload(), headers={"Authorization": f"Bearer {TOKEN}"})
    assert client.get("/v1/games/jogo-teste/players/999").status_code == 404


@pytest.mark.parametrize("mutate", [
    lambda p: p["game"].update(slug="Slug Invalido"),
    lambda p: p.update(schema_version=2),
    lambda p: p["players"][0]["heatmap"].update(grid=[[1, 2], [3]]),
    lambda p: p["shots"][0].update(result="talvez"),
    lambda p: p.update(campo_extra=True),
])
def test_ingest_rejects_invalid_payloads(client, mutate):
    payload = demo_payload()
    mutate(payload)
    response = client.post("/v1/ingest", json=payload, headers={"Authorization": f"Bearer {TOKEN}"})
    assert response.status_code == 422


def test_sample_data_is_valid_and_loads():
    repo = MemoryRepository(SAMPLE_DATA_DIR)
    games = repo.list_games()
    assert games, "sample_data/ precisa ter pelo menos um jogo de demonstração"
    assert all("sintéticos" in g.title for g in games)


def test_supabase_repository_maps_rows_and_calls_rpc():
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        if request.url.path.endswith("/rpc/ingest_game"):
            assert request.headers["apikey"] == "service"
            return httpx.Response(200, json="uuid")
        assert request.headers["apikey"] == "anon"
        row = {
            **demo_payload()["game"], "id": "g1", "league": None, "played_at": None, "video_url": None,
            "court_template": "fiba", "fps": None, "duration_s": None, "heatmap": None,
            "teams": [{"id": "t1", "key": "0", "name": "Claros", "color": None, "distance_m": 5, "heatmap": None}],
            "players": [{"id": "p1", "team_id": "t1", "track_id": 3, "label": None, "distance_m": "5.00",
                         "avg_speed_kmh": 5, "max_speed_kmh": 9, "area_m2": 1, "active_time_s": 3, "frames": 90,
                         "heatmap": None}],
            "shots": [{"id": "s1", "frame": 10, "track_id": 3, "x_m": 1, "y_m": 2, "result": None}],
        }
        return httpx.Response(200, json=[row])

    client = httpx.Client(transport=httpx.MockTransport(handler))
    repo = SupabaseRepository("https://x.supabase.co", "anon", "service", client=client)

    game = repo.get_game("jogo-teste")
    assert game.players[0].team_key == "0"
    assert game.total_distance_m == 5.0
    assert "slug=eq.jogo-teste" in str(calls[0].url)

    repo.ingest(IngestPayload.model_validate(demo_payload()))
    assert json.loads(calls[-1].content)["payload"]["game"]["slug"] == "jogo-teste"
