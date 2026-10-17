"""Gera sample_data/demo-*.json (e a cópia em frontend/src/data/demo/): jogos SINTÉTICOS no formato results.json v1.

Servem só para o site e a API funcionarem antes do primeiro jogo real ser
processado. Os títulos deixam claro que são dados de demonstração.

    uv run python scripts/make_demo_data.py
"""

import json
from pathlib import Path

import numpy as np

OUT_DIR = Path(__file__).resolve().parents[1] / "sample_data"
# o site usa a mesma cópia quando SPOTAI_API_URL não está configurada
FRONTEND_DIR = Path(__file__).resolve().parents[3] / "frontend" / "src" / "data" / "demo"
COURT_W, COURT_L, CELL = 15.0, 11.0, 0.5
FPS, DURATION_S = 30.0, 600.0
BASKET = (7.5, 1.575)


def heatmap_from_points(points: np.ndarray) -> dict:
    nx, ny = int(COURT_W / CELL), int(COURT_L / CELL)
    grid, _, _ = np.histogram2d(points[:, 1], points[:, 0], bins=[ny, nx], range=[[0, COURT_L], [0, COURT_W]])
    return {"cell_m": CELL, "grid": grid.round(0).astype(int).tolist()}


def random_walk(rng: np.random.Generator, center: tuple, spread: float, n: int) -> np.ndarray:
    steps = rng.normal(0, 0.18, size=(n, 2)).cumsum(axis=0)
    steps -= steps.mean(axis=0)
    points = np.array(center) + steps * (spread / max(steps.std(), 1e-6))
    return np.clip(points, [0.2, 0.2], [COURT_W - 0.2, COURT_L - 0.2])


def make_game(seed: int, slug: str, title: str, played_at: str, teams: list[tuple[str, str]]) -> dict:
    rng = np.random.default_rng(seed)
    centers = [(3.0, 3.0), (7.5, 7.5), (12.0, 3.5), (4.5, 8.0), (7.5, 2.5), (11.0, 8.5)]
    players, all_points, shots = [], [], []
    team_points = {"0": [], "1": []}
    for i, center in enumerate(centers):
        team_key = str(i % 2)
        points = random_walk(rng, center, spread=2.2, n=600)
        active = float(rng.uniform(380, 560))
        distance = float(active * rng.uniform(1.6, 2.2))
        players.append({
            "track_id": i + 1,
            "team_key": team_key,
            "label": None,
            "distance_m": round(distance, 1),
            "avg_speed_kmh": round(distance / active * 3.6, 1),
            "max_speed_kmh": round(float(rng.uniform(18, 26)), 1),
            "area_m2": round(float(rng.uniform(35, 90)), 1),
            "active_time_s": round(active, 1),
            "frames": int(active * FPS),
            "heatmap": heatmap_from_points(points),
        })
        all_points.append(points)
        team_points[team_key].append(points)
        for _ in range(int(rng.integers(3, 9))):
            angle, radius = rng.uniform(0.15, np.pi - 0.15), rng.uniform(1.0, 7.8)
            x, y = BASKET[0] + radius * np.cos(angle), BASKET[1] + radius * np.sin(angle)
            shots.append({
                "frame": int(rng.uniform(0, DURATION_S * FPS)),
                "track_id": i + 1,
                "x_m": round(float(np.clip(x, 0.3, COURT_W - 0.3)), 2),
                "y_m": round(float(np.clip(y, 0.3, COURT_L - 0.3)), 2),
                "result": "make" if rng.random() < 0.45 else "miss",
            })
    team_list = []
    for key, (name, color) in zip(("0", "1"), teams):
        team_list.append({
            "key": key, "name": name, "color": color,
            "distance_m": round(sum(p["distance_m"] for p in players if p["team_key"] == key), 1),
            "heatmap": heatmap_from_points(np.vstack(team_points[key])),
        })
    return {
        "schema_version": 1,
        "game": {
            "slug": slug, "title": title, "league": "Demonstração", "played_at": played_at,
            "video_url": None, "court_template": "fiba", "court_width_m": COURT_W, "court_length_m": COURT_L,
            "fps": FPS, "duration_s": DURATION_S,
        },
        "teams": team_list,
        "players": players,
        "shots": sorted(shots, key=lambda s: s["frame"]),
        "heatmap": heatmap_from_points(np.vstack(all_points)),
        "run": {"pipeline_version": "demo", "params": {"synthetic": True}},
    }


def main() -> None:
    for directory in (OUT_DIR, FRONTEND_DIR):
        directory.mkdir(parents=True, exist_ok=True)
    games = [
        make_game(7, "demo-claros-vs-escuros", "Demonstração · Claros x Escuros (dados sintéticos)", "2026-10-10",
                  [("Claros", "#e8f1ff"), ("Escuros", "#1ec8ff")]),
        make_game(21, "demo-azul-vs-branco", "Demonstração · Azul x Branco (dados sintéticos)", "2026-10-03",
                  [("Azul", "#2563eb"), ("Branco", "#f5f5f5")]),
    ]
    for game in games:
        for directory in (OUT_DIR, FRONTEND_DIR):
            path = directory / f"{game['game']['slug']}.json"
            path.write_text(json.dumps(game, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
            print(f"salvo: {path}")


if __name__ == "__main__":
    main()
