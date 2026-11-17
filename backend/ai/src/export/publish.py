"""Completa os metadados de um results.json e envia para a API do site (POST /v1/ingest)."""

from collections.abc import Mapping
from typing import Any

import httpx

from .results import slugify

TIMEOUT_S = 60.0


class PublishError(RuntimeError):
    """A API do site não recebeu o jogo."""


def with_metadata(results: dict[str, Any], *, title: str | None = None, slug: str | None = None,
                  league: str | None = None, played_at: str | None = None, video_url: str | None = None,
                  team_names: Mapping[str, str] | None = None) -> dict[str, Any]:
    """Devolve uma cópia do results.json com os metadados que o pipeline não conhece."""
    game = dict(results["game"])
    for field, value in (("title", title), ("league", league), ("played_at", played_at), ("video_url", video_url)):
        if value:
            game[field] = value
    game["slug"] = slugify(slug or game["title"])
    names = team_names or {}
    teams = [{**team, "name": names.get(team["key"], team["name"])} for team in results.get("teams", [])]
    return {**results, "game": game, "teams": teams}


def post_results(payload: dict[str, Any], api_url: str | None, token: str | None,
                 http: httpx.Client | None = None) -> str:
    """Envia o jogo e devolve o endereço dele na API. Reenviar o mesmo slug substitui o jogo."""
    if not api_url or not token:
        raise PublishError("Defina SPOTAI_API_URL e SPOTAI_INGEST_TOKEN (variáveis de ambiente ou .env).")
    base = api_url.rstrip("/")
    try:
        response = (http or httpx).post(f"{base}/v1/ingest", json=payload,
                                        headers={"Authorization": f"Bearer {token}"}, timeout=TIMEOUT_S)
    except httpx.HTTPError as error:
        raise PublishError(f"Não foi possível falar com a API: {error}") from error
    if response.status_code != 201:
        raise PublishError(f"A API recusou o envio ({response.status_code}): {response.text[:500]}")
    return f"{base}/v1/games/{payload['game']['slug']}"
