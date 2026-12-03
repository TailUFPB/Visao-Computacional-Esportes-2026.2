import json

from scripts.publish_results import main

RESULTS = {
    "schema_version": 1,
    "game": {"court_template": "fiba", "title": "Jogo8", "slug": "jogo8", "court_width_m": 15.0,
             "court_length_m": 11.0, "fps": 30, "duration_s": 60.0},
    "teams": [{"key": "0", "name": "Time 0", "color": "#fff", "distance_m": 10.0}],
    "players": [{"track_id": 1, "team_key": "0", "distance_m": 10.0}],
    "shots": [],
    "heatmap": None,
    "run": {},
}


def _publish(tmp_path, *extra):
    results = tmp_path / "results.json"
    results.write_text(json.dumps(RESULTS), encoding="utf-8")
    site = tmp_path / "games"
    code = main([str(results), "--title", "IFPB x BSL", "--team", "0=IFPB",
                 "--to-site", "--site-dir", str(site), *extra])
    return code, site


def test_to_site_writes_game_with_metadata(tmp_path):
    code, site = _publish(tmp_path, "--league", "LPB 3x3")

    assert code == 0
    game = json.loads((site / "ifpb-x-bsl.json").read_text(encoding="utf-8"))
    assert game["game"]["title"] == "IFPB x BSL"
    assert game["game"]["league"] == "LPB 3x3"
    assert game["teams"][0]["name"] == "IFPB"


def test_to_site_index_imports_each_game_once(tmp_path):
    _publish(tmp_path)
    _, site = _publish(tmp_path)

    index = (site / "index.ts").read_text(encoding="utf-8")
    assert index.count('from "./ifpb-x-bsl.json"') == 1
    assert "export const GAMES: unknown[] = [game0];" in index


def test_dry_run_does_not_write(tmp_path):
    _, site = _publish(tmp_path, "--dry-run")

    assert not site.exists()
