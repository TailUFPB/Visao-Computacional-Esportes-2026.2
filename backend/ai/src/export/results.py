"""Exporta o resultado do pipeline no contrato results.json v1 (o mesmo que a API recebe).

Contrato completo em docs/contrato-resultados.md. Tudo em metros: as
posições do tracker estão em "pixels táticos" (px_per_m por metro) e são
convertidas aqui.
"""

import json
import re
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

SCHEMA_VERSION = 1
PIPELINE_VERSION = "3x3-0.1"
HEATMAP_CELL_M = 0.5
# Cores de exibição dos times no site (claro x escuro, como o agrupamento por uniforme)
TEAM_COLORS = {0: "#e8f1ff", 1: "#1ec8ff"}


def slugify(text: str) -> str:
    """'Jogo8 IFPB vs BSL' -> 'jogo8-ifpb-vs-bsl' (formato aceito pela API)."""
    ascii_text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    slug = re.sub(r"[^a-z0-9]+", "-", ascii_text.lower()).strip("-")
    return (slug or "jogo")[:80]


def heatmap_grid(points_m: np.ndarray, width_m: float, length_m: float, cell_m: float = HEATMAP_CELL_M) -> dict:
    """Contagem de presenças por célula de `cell_m` metros. Linhas = y (fundo -> fora), colunas = x."""
    nx, ny = max(1, int(np.ceil(width_m / cell_m))), max(1, int(np.ceil(length_m / cell_m)))
    if len(points_m) == 0:
        return {"cell_m": cell_m, "grid": np.zeros((ny, nx), int).tolist()}
    grid, _, _ = np.histogram2d(points_m[:, 1], points_m[:, 0], bins=[ny, nx],
                                range=[[0, ny * cell_m], [0, nx * cell_m]])
    return {"cell_m": cell_m, "grid": grid.astype(int).tolist()}


def _positions_m(positions: Iterable[Tuple[int, float, float]], px_per_m: float) -> np.ndarray:
    pts = np.array([[x, y] for _, x, y in positions], dtype=np.float64).reshape(-1, 2)
    return pts / px_per_m


def build_results(
    stats: pd.DataFrame,
    player_positions: Dict[int, List[Tuple[int, float, float]]],
    player_teams: Dict[int, int],
    shots: List[Tuple[int, int, float, float]],
    team_names: Dict[int, str],
    px_per_m: float,
    court_width_m: float,
    court_length_m: float,
    game: dict,
    fps: Optional[float] = None,
    params: Optional[dict] = None,
    shot_results: Optional[List[Optional[str]]] = None,
) -> dict:
    """Monta o dicionário results.json a partir do que o PlayerHeatmapTracker acumulou.

    `stats` é o DataFrame de get_stats_dataframe(); `shots` são (frame, track_id, x, y) em pixels táticos;
    `game` precisa ter pelo menos "slug" e "title"; `shot_results` ("make"/"miss"/None) vem na ordem de `shots`.
    """
    width, length = float(court_width_m), float(court_length_m)
    players, all_points = [], []
    team_points: Dict[int, list] = {}
    for _, row in stats.iterrows():
        track_id = int(row["track_id"])
        team_id = player_teams.get(track_id, -1)
        points = _positions_m(player_positions.get(track_id, []), px_per_m)
        all_points.append(points)
        if team_id >= 0:
            team_points.setdefault(team_id, []).append(points)
        players.append({
            "track_id": track_id,
            "team_key": str(team_id) if team_id >= 0 else None,
            "label": None,
            "distance_m": round(float(row["total_distance (m)"]), 2),
            "avg_speed_kmh": round(float(row["avg_speed (km/h)"]), 2),
            "max_speed_kmh": round(float(row["max_speed (km/h)"]), 2),
            "area_m2": round(float(row["movement_area (m^2)"]), 2),
            "active_time_s": round(float(row["active_time (s)"]), 2),
            "frames": int(row["num_frames"]),
            "heatmap": heatmap_grid(points, width, length),
        })

    teams = []
    for team_id in sorted(set(team_names) | set(team_points)):
        if team_id < 0:
            continue
        key = str(team_id)
        pts = np.vstack(team_points[team_id]) if team_points.get(team_id) else np.empty((0, 2))
        teams.append({
            "key": key,
            "name": team_names.get(team_id, f"Time {team_id + 1}"),
            "color": TEAM_COLORS.get(team_id),
            "distance_m": round(sum(p["distance_m"] for p in players if p["team_key"] == key), 2),
            "heatmap": heatmap_grid(pts, width, length),
        })

    frames = [frame for positions in player_positions.values() for frame, _, _ in positions]
    duration = (max(frames) - min(frames)) / fps if frames and fps else None
    everyone = np.vstack(all_points) if all_points else np.empty((0, 2))
    return {
        "schema_version": SCHEMA_VERSION,
        "game": {
            "court_template": "fiba",
            **game,
            "slug": slugify(game.get("slug") or game["title"]),
            "court_width_m": width,
            "court_length_m": length,
            "fps": round(float(fps), 2) if fps else None,
            "duration_s": round(duration, 2) if duration is not None else None,
        },
        "teams": teams,
        "players": players,
        "shots": [
            {"frame": int(frame), "track_id": int(track_id), "x_m": round(x / px_per_m, 2),
             "y_m": round(y / px_per_m, 2), "result": result}
            for (frame, track_id, x, y), result in zip(shots, shot_results or [None] * len(shots))
        ],
        "heatmap": heatmap_grid(everyone, width, length),
        "run": {
            "pipeline_version": PIPELINE_VERSION,
            "params": {**(params or {}), "exported_at": datetime.now(timezone.utc).isoformat(timespec="seconds")},
        },
    }


def write_results(results: dict, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(results, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    return path
