"""Roda o pipeline 3x3 (main_3x3.py) como subprocesso, para isolar a GPU e reaproveitar a CLI."""

import sys
from collections.abc import Sequence
from pathlib import Path

from .prepare import AI_ROOT, Runner, StepError, run_command


def results_path(video: Path) -> Path:
    """Onde o main_3x3.py grava o resultado quando roda a partir de backend/ai."""
    return AI_ROOT / "outputs" / video.stem / "stats" / "results.json"


def run_pipeline(video: Path, calibration: Path, segments: Path | None, extra_args: Sequence[str] = (),
                 run: Runner = run_command) -> Path:
    command = [sys.executable, str(AI_ROOT / "main_3x3.py"), "--video", str(video), "--calibration", str(calibration)]
    if segments is not None:
        command += ["--segments", str(segments)]
    run([*command, *extra_args])
    results = results_path(video)
    if not results.is_file():
        raise StepError(f"O pipeline terminou sem gerar {results}")
    return results
