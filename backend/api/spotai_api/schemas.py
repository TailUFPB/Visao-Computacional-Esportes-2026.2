"""Contrato de dados da API (results.json v1 e respostas).

O pipeline de IA (backend/ai) gera o mesmo formato de IngestPayload em
outputs/<video>/stats/results.json. Coordenadas sempre em metros.
"""

from datetime import date
from typing import Generic, Literal, Optional, TypeVar

from pydantic import BaseModel, ConfigDict, Field, field_validator

MAX_GRID_SIDE = 200  # 0,5 m por célula cobre 100 m: folga para qualquer quadra
SLUG_PATTERN = r"^[a-z0-9][a-z0-9-]{1,80}$"

T = TypeVar("T")


class Heatmap(BaseModel):
    cell_m: float = Field(gt=0, le=5)
    grid: list[list[float]]

    @field_validator("grid")
    @classmethod
    def grid_is_rectangular_and_bounded(cls, grid: list[list[float]]) -> list[list[float]]:
        if not grid or len(grid) > MAX_GRID_SIDE:
            raise ValueError(f"grid precisa ter entre 1 e {MAX_GRID_SIDE} linhas")
        width = len(grid[0])
        if width == 0 or width > MAX_GRID_SIDE or any(len(row) != width for row in grid):
            raise ValueError("grid precisa ser retangular e ter no máximo 200 colunas")
        return grid


class GameMeta(BaseModel):
    slug: str = Field(pattern=SLUG_PATTERN)
    title: str = Field(min_length=1, max_length=200)
    league: Optional[str] = Field(default=None, max_length=120)
    played_at: Optional[date] = None
    video_url: Optional[str] = Field(default=None, max_length=500)
    court_template: str = Field(default="fiba", max_length=40)
    court_width_m: float = Field(gt=0, le=100)
    court_length_m: float = Field(gt=0, le=100)
    fps: Optional[float] = Field(default=None, gt=0, le=240)
    duration_s: Optional[float] = Field(default=None, ge=0)


class Team(BaseModel):
    key: str = Field(min_length=1, max_length=20)
    name: str = Field(min_length=1, max_length=80)
    color: Optional[str] = Field(default=None, pattern=r"^#[0-9a-fA-F]{6}$")
    distance_m: float = Field(default=0, ge=0)
    heatmap: Optional[Heatmap] = None


class Player(BaseModel):
    track_id: int = Field(ge=0)
    team_key: Optional[str] = None
    label: Optional[str] = Field(default=None, max_length=80)
    distance_m: float = Field(ge=0)
    avg_speed_kmh: float = Field(ge=0)
    max_speed_kmh: float = Field(ge=0)
    area_m2: float = Field(ge=0)
    active_time_s: float = Field(ge=0)
    frames: int = Field(ge=0)
    heatmap: Optional[Heatmap] = None


class Shot(BaseModel):
    frame: int = Field(ge=0)
    track_id: Optional[int] = None
    x_m: float
    y_m: float
    result: Optional[Literal["make", "miss"]] = None


class RunInfo(BaseModel):
    pipeline_version: Optional[str] = None
    params: dict = Field(default_factory=dict)


class IngestPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1]
    game: GameMeta
    teams: list[Team] = Field(default_factory=list, max_length=10)
    players: list[Player] = Field(default_factory=list, max_length=1000)
    shots: list[Shot] = Field(default_factory=list, max_length=2000)
    heatmap: Optional[Heatmap] = None
    run: RunInfo = Field(default_factory=RunInfo)


class GameSummary(GameMeta):
    players_count: int = 0
    shots_count: int = 0
    total_distance_m: float = 0


class GameDetail(GameSummary):
    teams: list[Team] = Field(default_factory=list)
    players: list[Player] = Field(default_factory=list)
    shots: list[Shot] = Field(default_factory=list)
    heatmap: Optional[Heatmap] = None


class PlayerDetail(Player):
    game_slug: str
    team: Optional[Team] = None
    shots: list[Shot] = Field(default_factory=list)


class Meta(BaseModel):
    total: Optional[int] = None


class Envelope(BaseModel, Generic[T]):
    """Formato único de resposta: {data, error, meta}."""

    data: Optional[T] = None
    error: Optional[str] = None
    meta: Optional[Meta] = None


def summarize(detail_fields: dict, players: list[Player], shots: list[Shot]) -> dict:
    """Campos agregados de GameSummary a partir das listas do jogo."""
    return {
        **detail_fields,
        "players_count": len(players),
        "shots_count": len(shots),
        "total_distance_m": round(sum(p.distance_m for p in players), 2),
    }
