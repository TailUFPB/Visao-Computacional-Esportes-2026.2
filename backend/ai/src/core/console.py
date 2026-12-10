"""Saída de terminal do pipeline: um console `rich` compartilhado e helpers.

Uso típico (antes de importar os modelos):

    from src.core.console import silence_library_noise
    silence_library_noise()

    from src.core.console import console, step
    with step("Carregando detector"):
        detector = ...
"""

import logging
import os
import sys
import time
import warnings
from contextlib import contextmanager

from rich.console import Console

from . import progress_file

# No Windows, com saída redirecionada (arquivo, pipe), o Python usa cp1252 e
# quebra em símbolos como ✔ e →. UTF-8 com "replace" nunca derruba o programa.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

console = Console(highlight=False)


def silence_library_noise() -> None:
    """Esconde avisos de bibliotecas que não interessam a quem roda o pipeline.

    Deve ser chamada antes de importar src.* (alguns avisos saem no import).
    """
    os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
    os.environ.setdefault("YOLO_VERBOSE", "False")
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", category=UserWarning)
    warnings.filterwarnings("ignore", category=DeprecationWarning)
    for name in ("rf-detr", "rfdetr", "transformers", "ultralytics", "timm"):
        logging.getLogger(name).setLevel(logging.ERROR)


@contextmanager
def step(message: str, spinner: bool = True):
    """Spinner enquanto a etapa roda; ao terminar, imprime ✔ com o tempo gasto.

    Use spinner=False quando a etapa já mostra a própria barra de progresso:
    duas animações ao mesmo tempo se atropelam no terminal.
    """
    start = time.perf_counter()
    progress_file.step_started(message)
    try:
        if spinner:
            with console.status(f"[cyan]{message}…[/]", spinner="dots"):
                yield
        else:
            yield
    except Exception:
        progress_file.step_finished(message, time.perf_counter() - start, ok=False)
        console.print(f"[bold red]✘[/] {message}")
        raise
    progress_file.step_finished(message, time.perf_counter() - start)
    console.print(f"[bold green]✔[/] {message} [dim]({time.perf_counter() - start:.1f} s)[/]")


def info(label: str, value: str, style: str = "white") -> None:
    """Linha 'rótulo  valor' alinhada, indentada sob a última etapa."""
    console.print(f"   [dim]{label:<14}[/] [{style}]{value}[/]")
