"""O acerto/erro é opcional: se ele falhar no fim do vídeo, o resto do jogo ainda precisa ser salvo."""

import json

from src.stats.player_heatmap_stats import PlayerHeatmapTracker
from src.stats.stats_step import StatsStep

PX_PER_M = 20.0


def test_finish_saves_results_when_shot_outcomes_fails(tmp_path):
    tracker = PlayerHeatmapTracker(fps=30)
    tracker.set_court_dimensions(15 * PX_PER_M, 11 * PX_PER_M)
    tracker.set_world_scale(PX_PER_M)
    tracker.player_positions[4] = [(0, 20.0, 20.0), (30, 100.0, 60.0), (60, 150.0, 120.0)]
    tracker.recorded_shots = [(30, 4, 100.0, 60.0)]

    def failing_outcomes(shots, fps):
        raise RuntimeError("CUDA out of memory")

    stats = StatsStep(tracker, output_dir=str(tmp_path), pixels_per_meter=PX_PER_M,
                      results_meta={"slug": "jogo-teste", "title": "Jogo teste"},
                      shot_outcomes=failing_outcomes)
    stats.finish()

    results = json.loads((tmp_path / "results.json").read_text())
    assert [shot["result"] for shot in results["shots"]] == [None]
