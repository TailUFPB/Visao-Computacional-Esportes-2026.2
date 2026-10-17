"""API do SpotAI: leitura dos jogos processados e ingestão dos resultados da IA."""

import hmac
import logging
from typing import Optional

from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from . import __version__
from .config import Settings, load_settings
from .repository import GameRepository, MemoryRepository, RepositoryError, SupabaseRepository, get_player
from .schemas import Envelope, GameDetail, GameSummary, IngestPayload, Meta, PlayerDetail

logger = logging.getLogger("spotai_api")

# Leituras mudam só quando um jogo é ingerido: a CDN da Vercel pode segurar um pouco
READ_CACHE = "public, s-maxage=60, stale-while-revalidate=600"


def build_repository(settings: Settings) -> GameRepository:
    if settings.uses_supabase:
        return SupabaseRepository(settings.supabase_url, settings.supabase_anon_key, settings.supabase_service_key)
    logger.warning("SUPABASE_URL não configurada: usando dados de exemplo em %s", settings.data_dir)
    return MemoryRepository(settings.data_dir)


def create_app(settings: Optional[Settings] = None, repository: Optional[GameRepository] = None) -> FastAPI:
    settings = settings or load_settings()
    repo = repository or build_repository(settings)

    app = FastAPI(
        title="SpotAI API",
        version=__version__,
        description="Scouting automático de basquete 3x3 — estatísticas extraídas por visão computacional.",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.allowed_origins),
        allow_methods=["GET", "POST"],
        allow_headers=["Authorization", "Content-Type"],
    )

    def get_repo() -> GameRepository:
        return repo

    def require_ingest_token(authorization: str = Header(default="")) -> None:
        expected = settings.ingest_token
        if not expected:
            raise HTTPException(status_code=503, detail="Ingestão desabilitada: INGEST_TOKEN não configurado")
        provided = authorization.removeprefix("Bearer ").strip()
        if not hmac.compare_digest(provided.encode(), expected.encode()):
            raise HTTPException(status_code=401, detail="Token de ingestão inválido")

    @app.exception_handler(HTTPException)
    async def http_error(_: Request, exc: HTTPException) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code, content={"data": None, "error": exc.detail, "meta": None})

    @app.exception_handler(RepositoryError)
    async def repository_error(_: Request, exc: RepositoryError) -> JSONResponse:
        logger.error("Erro no repositório: %s", exc)
        return JSONResponse(status_code=502, content={"data": None, "error": "Falha ao acessar o banco de dados",
                                                      "meta": None})

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "version": __version__, "storage": "supabase" if settings.uses_supabase else "memory"}

    @app.get("/v1/games", response_model=Envelope[list[GameSummary]])
    def list_games(response: Response, repo: GameRepository = Depends(get_repo)):
        games = repo.list_games()
        response.headers["Cache-Control"] = READ_CACHE
        return Envelope(data=games, meta=Meta(total=len(games)))

    @app.get("/v1/games/{slug}", response_model=Envelope[GameDetail])
    def get_game(slug: str, response: Response, repo: GameRepository = Depends(get_repo)):
        game = repo.get_game(slug)
        if game is None:
            raise HTTPException(status_code=404, detail=f"Jogo '{slug}' não encontrado")
        response.headers["Cache-Control"] = READ_CACHE
        return Envelope(data=game)

    @app.get("/v1/games/{slug}/players/{track_id}", response_model=Envelope[PlayerDetail])
    def get_game_player(slug: str, track_id: int, response: Response, repo: GameRepository = Depends(get_repo)):
        player = get_player(repo, slug, track_id)
        if player is None:
            raise HTTPException(status_code=404, detail=f"Jogador {track_id} não encontrado em '{slug}'")
        response.headers["Cache-Control"] = READ_CACHE
        return Envelope(data=player)

    @app.post("/v1/ingest", status_code=201, response_model=Envelope[dict],
              dependencies=[Depends(require_ingest_token)])
    def ingest(payload: IngestPayload, repo: GameRepository = Depends(get_repo)):
        slug = repo.ingest(payload)
        logger.info("Jogo ingerido: %s (%d jogadores, %d arremessos)", slug, len(payload.players), len(payload.shots))
        return Envelope(data={"slug": slug})

    return app
