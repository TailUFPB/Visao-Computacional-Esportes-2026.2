"""Cliente da YouTube Data API v3. Lê só metadados; não baixa vídeo.

Custo de cota: playlistItems.list e videos.list gastam 1 unidade por chamada, search.list gasta 100.
Por isso o monitoramento usa a playlist de uploads do canal e a busca fica para poucos usos por dia.
"""

import re
from typing import Any

import httpx

from .store import VideoMeta

API_URL = "https://www.googleapis.com/youtube/v3"
TIMEOUT_S = 30.0
PAGE_SIZE = 50  # máximo aceito pela API em playlistItems.list e em videos.list
DURATION_PATTERN = re.compile(r"^P(?:(\d+)D)?(?:T(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?)?$")
NOT_LIVE = "none"


class YouTubeError(RuntimeError):
    """A API do YouTube recusou a chamada ou não respondeu."""


def parse_duration(iso: str) -> int:
    """Converte a duração ISO 8601 da API ('PT1H2M3S') em segundos."""
    match = DURATION_PATTERN.match(iso or "")
    if not match:
        raise ValueError(f"Duração em formato inesperado: {iso!r}")
    days, hours, minutes, seconds = (int(part or 0) for part in match.groups())
    return ((days * 24 + hours) * 60 + minutes) * 60 + seconds


def uploads_playlist_id(channel_id: str) -> str:
    """A playlist de uploads de um canal 'UC...' é sempre 'UU...' com o mesmo sufixo."""
    if not channel_id.startswith("UC"):
        raise ValueError(f"channel_id precisa começar com 'UC', recebi {channel_id!r}")
    return "UU" + channel_id[2:]


def _to_meta(item: dict[str, Any]) -> VideoMeta | None:
    snippet = item["snippet"]
    # Transmissão ao vivo ou agendada ainda não tem vídeo completo; volta numa próxima execução.
    if snippet.get("liveBroadcastContent", NOT_LIVE) != NOT_LIVE:
        return None
    return VideoMeta(
        video_id=item["id"],
        channel_id=snippet["channelId"],
        channel_title=snippet.get("channelTitle", ""),
        title=snippet.get("title", ""),
        description=snippet.get("description", ""),
        published_at=snippet.get("publishedAt", ""),
        duration_s=parse_duration(item["contentDetails"]["duration"]),
    )


class YouTubeClient:
    def __init__(self, api_key: str, http: httpx.Client | None = None) -> None:
        if not api_key:
            raise YouTubeError("Defina YOUTUBE_API_KEY (variável de ambiente ou .env).")
        self._http = http or httpx.Client(timeout=TIMEOUT_S)
        # A chave vai no cabeçalho para não aparecer em URLs de log.
        self._headers = {"X-goog-api-key": api_key}

    def _get(self, resource: str, params: dict[str, Any]) -> dict[str, Any]:
        try:
            response = self._http.get(f"{API_URL}/{resource}", params=params, headers=self._headers)
        except httpx.HTTPError as error:
            raise YouTubeError(f"Não foi possível falar com a API do YouTube: {error}") from error
        if response.status_code != 200:
            try:
                detail = response.json()["error"]
                reason = (detail.get("errors") or [{}])[0].get("reason", "")
                message = f"{detail.get('message', '')} ({reason})" if reason else detail.get("message", "")
            except (ValueError, KeyError, TypeError):
                message = response.text[:300]
            hint = " A cota diária acabou; ela volta à meia-noite do Pacífico." if "quota" in message.lower() else ""
            raise YouTubeError(f"YouTube {resource} respondeu {response.status_code}: {message}.{hint}")
        return response.json()

    def videos(self, video_ids: list[str]) -> list[VideoMeta]:
        """Detalhes dos vídeos, na ordem pedida. Ao vivo, agendados e removidos ficam de fora."""
        found: dict[str, VideoMeta] = {}
        for start in range(0, len(video_ids), PAGE_SIZE):
            chunk = video_ids[start:start + PAGE_SIZE]
            data = self._get("videos", {"part": "snippet,contentDetails", "id": ",".join(chunk)})
            for item in data.get("items", []):
                meta = _to_meta(item)
                if meta is not None:
                    found[meta.video_id] = meta
        return [found[video_id] for video_id in video_ids if video_id in found]

    def list_uploads(self, channel_id: str, max_results: int = 25) -> list[VideoMeta]:
        """Os uploads mais recentes de um canal, do mais novo para o mais antigo."""
        data = self._get("playlistItems", {
            "part": "contentDetails",
            "playlistId": uploads_playlist_id(channel_id),
            "maxResults": min(max_results, PAGE_SIZE),
        })
        return self.videos([item["contentDetails"]["videoId"] for item in data.get("items", [])])

    def search(self, query: str, max_results: int = 25) -> list[VideoMeta]:
        """Busca por palavra-chave. Custa 100 unidades de cota por chamada; use com parcimônia."""
        data = self._get("search", {
            "part": "id", "type": "video", "q": query, "order": "date",
            "maxResults": min(max_results, PAGE_SIZE),
        })
        return self.videos([item["id"]["videoId"] for item in data.get("items", [])])
