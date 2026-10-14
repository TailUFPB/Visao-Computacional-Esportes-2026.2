"""Barras de progresso rich para scripts que reprocessam jogos do cache."""

from contextlib import contextmanager

from rich.progress import (
    BarColumn, MofNCompleteColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn, TimeRemainingColumn,
)

from .console import console


def progress_bar(label: str) -> Progress:
    return Progress(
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
