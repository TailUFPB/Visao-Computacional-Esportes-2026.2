"""Progresso espelhado em arquivo: o que scripts/acompanhar.py lê."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from acompanhar import render  # noqa: E402

from src.core import progress_file  # noqa: E402
from src.core.console import step  # noqa: E402
from src.core.progress import game_progress  # noqa: E402


def test_steps_and_bars_are_written_when_enabled(tmp_path, monkeypatch):
    target = tmp_path / "progresso.json"
    monkeypatch.setenv(progress_file.ENV_VAR, str(target))
    monkeypatch.setattr(progress_file, "_state", {"steps_done": [], "step": None, "bars": {}})

    with step("Primeira etapa", spinner=False):
        pass
    with step("Reprocessando", spinner=False), game_progress("jogos") as on_progress:
        on_progress("G1", 50, 100)
        on_progress("G1", 100, 100)
        data = json.loads(target.read_text(encoding="utf-8"))
        assert data["step"]["name"] == "Reprocessando"
        assert data["bars"]["jogos G1"]["done"] == 100

    data = json.loads(target.read_text(encoding="utf-8"))
    assert [s["name"] for s in data["steps_done"]] == ["Primeira etapa", "Reprocessando"]
    assert render(target, data) is not None


def test_nothing_is_written_without_the_variable(tmp_path, monkeypatch):
    monkeypatch.delenv(progress_file.ENV_VAR, raising=False)
    monkeypatch.chdir(tmp_path)
    with step("Etapa", spinner=False):
        pass
    assert list(tmp_path.iterdir()) == []
    assert render(tmp_path / "nada.json", None) is not None
