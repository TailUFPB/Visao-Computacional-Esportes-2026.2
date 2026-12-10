"""Barras de progresso rich para scripts que reprocessam jogos do cache."""

from contextlib import contextmanager

from rich.progress import (
    BarColumn, MofNCompleteColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn, TimeRemainingColumn,
)

from . import progress_file
from .console import console


class _MirroredProgress(Progress):
    """Progress que também grava as barras no arquivo de progresso (SPOTAI_PROGRESS_FILE)."""

    def __init__(self, label: str, *columns, **kwargs):
        super().__init__(*columns, **kwargs)
        self._label = label

    def add_task(self, *args, **kwargs):
        task_id = super().add_task(*args, **kwargs)
        self._mirror(task_id)
        return task_id

    def update(self, task_id, *args, **kwargs):
        super().update(task_id, *args, **kwargs)
        self._mirror(task_id)

    def _mirror(self, task_id) -> None:
        if not progress_file.enabled():
            return
        task = self._tasks[task_id]
        progress_file.bar(self._label, task.description, task.completed, task.total, task.elapsed)


def progress_bar(label: str) -> Progress:
    return _MirroredProgress(
        label,
        SpinnerColumn(),
        TextColumn(f"[bold cyan]{label}[/] {{task.description}}"),
        BarColumn(bar_width=None),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        TextColumn("[dim]restam[/]"),
        TimeRemainingColumn(),
        console=console,
    )


@contextmanager
def game_progress(label: str):
    """Uma barra por jogo (frames do replay); devolve o callback (jogo, feitos, total)."""
    tasks = {}
    with progress_bar(label) as progress:
        def update(game_id: str, done: int, total: int) -> None:
            if game_id not in tasks:
                tasks[game_id] = progress.add_task(game_id, total=total)
            if done == total or done % 50 == 0:
                progress.update(tasks[game_id], completed=done)
        yield update
