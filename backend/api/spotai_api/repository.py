"""Acesso aos dados dos jogos.

Duas implementações com a mesma interface:
- SupabaseRepository: produção. Fala com o PostgREST do Supabase via HTTP.
- MemoryRepository: desenvolvimento e testes. Carrega results.json de uma pasta.
"""

import json
from pathlib import Path
from typing import Optional, Protocol

import httpx

from .schemas import GameDetail, GameMeta, GameSummary, Heatmap, IngestPayload, Player, PlayerDetail, Shot, Team, summarize

GAME_FIELDS = tuple(GameMeta.model_fields)
HTTP_TIMEOUT_S = 10.0


class RepositoryError(RuntimeError):
    """Falha ao falar com o armazenamento (rede, credencial, resposta inesperada)."""


class GameRepository(Protocol):
    def list_games(self) -> list[GameSummary]: ...

    def get_game(self, slug: str) -> Optional[GameDetail]: ...

    def ingest(self, payload: IngestPayload) -> str: ...


def get_player(repo: GameRepository, slug: str, track_id: int) -> Optional[PlayerDetail]:
    game = repo.get_game(slug)
    if game is None:
        return None
    player = next((p for p in game.players if p.track_id == track_id), None)
    if player is None:
        return None
    team = next((t for t in game.teams if t.key == player.team_key), None)
    shots = [s for s in game.shots if s.track_id == track_id]
    return PlayerDetail(**player.model_dump(), game_slug=slug, team=team, shots=shots)


def payload_to_detail(payload: IngestPayload) -> GameDetail:
    fields = summarize(payload.game.model_dump(), payload.players, payload.shots)
    return GameDetail(
        **fields,
        teams=payload.teams,
        players=sorted(payload.players, key=lambda p: p.distance_m, reverse=True),
        shots=payload.shots,
        heatmap=payload.heatmap,
    )


class MemoryRepository:
    """Jogos em memória; opcionalmente carregados de uma pasta com results.json."""

    def __init__(self, data_dir: Optional[Path] = None):
        self._games: dict[str, GameDetail] = {}
        if data_dir is not None:
            for path in sorted(Path(data_dir).glob("*.json")):
                payload = IngestPayload.model_validate(json.loads(path.read_text(encoding="utf-8")))
                self.ingest(payload)

    def list_games(self) -> list[GameSummary]:
        # mais recentes primeiro; jogos sem data no fim
        games = sorted(self._games.values(), key=lambda g: (g.played_at is not None, g.played_at or ""), reverse=True)
        return [GameSummary(**g.model_dump(exclude={"teams", "players", "shots", "heatmap"})) for g in games]

    def get_game(self, slug: str) -> Optional[GameDetail]:
        return self._games.get(slug)

    def ingest(self, payload: IngestPayload) -> str:
        self._games[payload.game.slug] = payload_to_detail(payload)
        return payload.game.slug


class SupabaseRepository:
    """Lê via PostgREST com a chave anônima e grava via RPC com a service role."""

    def __init__(self, url: str, anon_key: str, service_key: Optional[str] = None,
                 client: Optional[httpx.Client] = None):
        self._rest = url.rstrip("/") + "/rest/v1"
        self._anon_key = anon_key
        self._service_key = service_key
        self._client = client or httpx.Client(timeout=HTTP_TIMEOUT_S)

    def _headers(self, key: str) -> dict:
        return {"apikey": key, "Authorization": f"Bearer {key}"}

    def _get(self, path: str, params: dict) -> list[dict]:
        try:
            response = self._client.get(f"{self._rest}/{path}", params=params, headers=self._headers(self._anon_key))
            response.raise_for_status()
        except httpx.HTTPError as error:
            raise RepositoryError(f"Falha ao consultar o Supabase ({path}): {error}") from error
        return response.json()

    def list_games(self) -> list[GameSummary]:
        rows = self._get("games", {
            "select": ",".join(GAME_FIELDS) + ",players(distance_m),shots(count)",
            "order": "played_at.desc.nullslast",
        })
        summaries = []
        for row in rows:
            players = row.pop("players", []) or []
            shots = row.pop("shots", []) or [{"count": 0}]
            summaries.append(GameSummary(
                **{k: row.get(k) for k in GAME_FIELDS},
                players_count=len(players),
                shots_count=int(shots[0].get("count", 0)) if shots else 0,
                total_distance_m=round(sum(float(p["distance_m"]) for p in players), 2),
            ))
        return summaries

    def get_game(self, slug: str) -> Optional[GameDetail]:
        rows = self._get("games", {
            "select": "*,teams(*),players(*),shots(*)",
            "slug": f"eq.{slug}",
            "limit": "1",
        })
        if not rows:
            return None
        row = rows[0]
        team_key_by_id = {t["id"]: t["key"] for t in row.get("teams", [])}
        teams = [Team(**_pick(t, Team), heatmap=_heatmap(t.get("heatmap"))) for t in row.get("teams", [])]
        players = [
            Player(**_pick(p, Player), team_key=team_key_by_id.get(p.get("team_id")), heatmap=_heatmap(p.get("heatmap")))
            for p in row.get("players", [])
        ]
        shots = [Shot(**_pick(s, Shot)) for s in sorted(row.get("shots", []), key=lambda s: s["frame"])]
        fields = summarize({k: row.get(k) for k in GAME_FIELDS}, players, shots)
        return GameDetail(
            **fields,
            teams=teams,
            players=sorted(players, key=lambda p: p.distance_m, reverse=True),
            shots=shots,
            heatmap=_heatmap(row.get("heatmap")),
        )

    def ingest(self, payload: IngestPayload) -> str:
        if not self._service_key:
            raise RepositoryError("SUPABASE_SERVICE_ROLE_KEY não configurada: ingestão desabilitada")
        try:
            response = self._client.post(
                f"{self._rest}/rpc/ingest_game",
                json={"payload": payload.model_dump(mode="json")},
                headers=self._headers(self._service_key),
            )
            response.raise_for_status()
        except httpx.HTTPError as error:
            raise RepositoryError(f"Falha ao gravar o jogo no Supabase: {error}") from error
        return payload.game.slug


def _pick(row: dict, model) -> dict:
    """Só os campos simples do modelo (heatmap e relacionamentos são tratados à parte)."""
    skip = {"heatmap", "team_key"}
    return {k: row[k] for k in model.model_fields if k in row and k not in skip}


def _heatmap(value) -> Optional[Heatmap]:
    return Heatmap.model_validate(value) if value else None
