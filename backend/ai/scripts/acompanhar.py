"""Mostra, ao vivo, o progresso de um treino ou avaliação que roda em outra janela.

O script acompanhado precisa ter sido iniciado com a variável
SPOTAI_PROGRESS_FILE apontando para um .json (ver src/core/progress_file.py);
este visualizador lê esse arquivo a cada segundo e desenha as etapas e as barras.

Uso:
    uv run python scripts/acompanhar.py outputs/checkpoint_2026-11-18/progresso.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Optional

from rich.console import Group
from rich.live import Live
from rich.progress_bar import ProgressBar
from rich.table import Table
from rich.text import Text

try:
    import psutil
except ImportError:      # sem psutil, só não dá para saber se o processo ainda vive
    psutil = None

STALE_S = 120


def _clock(seconds: Optional[float]) -> str:
    if seconds is None or seconds != seconds:
        return "--:--"
    seconds = int(seconds)
    return f"{seconds // 3600}:{seconds // 60 % 60:02d}:{seconds % 60:02d}"


def _alive(pid: Optional[int]) -> Optional[bool]:
    if psutil is None or pid is None:
        return None
    return psutil.pid_exists(pid)


def _read(path: Path) -> Optional[dict]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None      # ainda não existe ou está sendo regravado: tenta no próximo segundo


def render(path: Path, data: Optional[dict]):
    if data is None:
        return Text(f"Esperando o arquivo de progresso {path} ...", style="yellow")

    lines = []
    for done in data.get("steps_done", []):
        mark = "[green]✔[/]" if done["ok"] else "[red]✘[/]"
        lines.append(Text.from_markup(f"{mark} {done['name']} [dim]({_clock(done['seconds'])})[/]"))

    current = data.get("step")
    if current:
        lines.append(Text.from_markup(
            f"[cyan]▶ {current['name']}[/] [dim]há {_clock(time.time() - current['started'])}[/]"))

    bars = Table.grid(padding=(0, 1))
    for name, bar in data.get("bars", {}).items():
        done, total, elapsed = bar["done"], bar["total"], bar["elapsed"]
        if total:
            eta = elapsed * (total - done) / done if done and elapsed else None
            bars.add_row(Text(f"   {name}", style="bold"), ProgressBar(total=total, completed=done, width=40),
                         Text(f"{done:.0f}/{total:.0f} ({100 * done / total:.0f}%)"),
                         Text(f"restam {_clock(eta)}", style="dim"))
        else:
            bars.add_row(Text(f"   {name}", style="bold"), Text("..."), Text(f"{done:.0f}"), Text(""))

    age = time.time() - data.get("updated", 0)
    alive = _alive(data.get("pid"))
    if alive is False:
        status = Text("O processo terminou (veja o log para o resultado). Ctrl+C para sair.", style="bold")
    elif age > STALE_S:
        status = Text(f"Sem atualização há {_clock(age)}: a etapa atual pode não ter barra.", style="yellow")
    else:
        status = Text(f"atualizado há {age:.0f} s", style="dim")
    return Group(*lines, bars, status)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("file", type=Path, help="Arquivo .json de SPOTAI_PROGRESS_FILE.")
    args = parser.parse_args()
    try:
        with Live(render(args.file, _read(args.file)), refresh_per_second=2) as live:
            while True:
                time.sleep(1)
                live.update(render(args.file, _read(args.file)))
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    sys.exit(main())
