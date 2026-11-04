"""results.json precisa sair no contrato v1 que a API valida (backend/api/spotai_api/schemas.py)."""

import re

import numpy as np
import pandas as pd

from src.export import build_results, heatmap_grid, slugify

PX_PER_M = 20.0
SLUG_PATTERN = r"^[a-z0-9][a-z0-9-]{1,80}$"  # o mesmo da API


def make_inputs():
    stats = pd.DataFrame([{
        "track_id": 4, "total_distance (m)": 52.346, "avg_speed (km/h)": 6.2, "max_speed (km/h)": 19.9,
        "movement_area (m^2)": 30.0, "active_time (s)": 40.0, "num_frames": 1200,
    }, {
        "track_id": 7, "total_distance (m)": 10.0, "avg_speed (km/h)": 3.0, "max_speed (km/h)": 8.0,
        "movement_area (m^2)": 2.0, "active_time (s)": 5.0, "num_frames": 150,
    }])
    positions = {
        4: [(0, 1.0 * PX_PER_M, 1.0 * PX_PER_M), (30, 14.9 * PX_PER_M, 10.9 * PX_PER_M)],
        7: [(10, 7.5 * PX_PER_M, 5.0 * PX_PER_M)],
    }
    shots = [(30, 4, 7.5 * PX_PER_M, 6.0 * PX_PER_M)]
    return stats, positions, {4: 0, 7: -1}, shots


def test_slugify_produces_api_compatible_slugs():
    assert slugify("Jogo8 IFPB vs BSL") == "jogo8-ifpb-vs-bsl"
    assert slugify("Final — Branco × Azul!") == "final-branco-azul"
    assert re.match(SLUG_PATTERN, slugify("IMG_0105_1080p"))


def test_heatmap_grid_counts_points_in_meter_cells():
    hm = heatmap_grid(np.array([[0.1, 0.1], [0.2, 0.3], [14.9, 10.9]]), 15.0, 11.0, cell_m=0.5)
    grid = np.array(hm["grid"])
    assert grid.shape == (22, 30)
    assert grid[0, 0] == 2 and grid[21, 29] == 1 and grid.sum() == 3


def test_build_results_converts_to_meters_and_teams():
    stats, positions, teams, shots = make_inputs()

    results = build_results(stats, positions, teams, shots, {0: "Claros", 1: "Escuros"}, PX_PER_M,
                            15.0, 11.0, game={"title": "IMG 0105"}, fps=30.0)

    assert results["schema_version"] == 1
    assert results["game"]["slug"] == "img-0105"
    assert results["game"]["duration_s"] == 1.0
    assert [t["key"] for t in results["teams"]] == ["0", "1"]
    assert results["teams"][0]["distance_m"] == 52.35
    players = {p["track_id"]: p for p in results["players"]}
    assert players[4]["team_key"] == "0" and players[7]["team_key"] is None
    assert results["shots"] == [{"frame": 30, "track_id": 4, "x_m": 7.5, "y_m": 6.0, "result": None}]
    assert np.array(results["heatmap"]["grid"]).sum() == 3


def test_build_results_fills_shot_results_in_order():
    stats, positions, teams, shots = make_inputs()
    shots = shots + [(60, 7, 1.0, 1.0)]
    results = build_results(stats, positions, teams, shots, {0: "Claros", 1: "Escuros"}, PX_PER_M,
                            15.0, 11.0, {"title": "x"}, fps=30.0, shot_results=["make", "miss"])
    assert [s["result"] for s in results["shots"]] == ["make", "miss"]
    assert [s["result"] for s in build_results(stats, positions, teams, shots, {}, PX_PER_M, 15.0, 11.0,
                                               {"title": "x"})["shots"]] == [None, None]
