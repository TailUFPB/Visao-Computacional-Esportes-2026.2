"""Espelho do progresso num arquivo JSON, para acompanhar um script que roda sem terminal.

Ativado pela variável SPOTAI_PROGRESS_FILE (caminho do .json). As barras de
progress.py e as etapas de console.step gravam ali o que estão fazendo;
scripts/acompanhar.py lê o arquivo e desenha as barras em outra janela.
Sem a variável, nada é gravado.
"""

import json
import os
import time

from pathlib import Path
from typing import Dict, Optional

ENV_VAR = "SPOTAI_PROGRESS_FILE"
MIN_INTERVAL_S = 1.0       # no máximo uma gravação por segundo (as barras atualizam a cada frame)

_state: Dict = {"steps_done": [], "step": None, "bars": {}}
_last_write = 0.0


def enabled() -> bool:
    return bool(os.environ.get(ENV_VAR))


def step_started(message: str) -> None:
    _state["step"] = {"name": message, "started": time.time()}
    _state["bars"] = {}
    _write(force=True)


def step_finished(message: str, seconds: float, ok: bool = True) -> None:
    _state["steps_done"].append({"name": message, "seconds": round(seconds, 1), "ok": ok})
    _state["step"] = None
    _state["bars"] = {}
    _write(force=True)


def bar(label: str, description: str, done: float, total: Optional[float], elapsed: Optional[float]) -> None:
    key = f"{label} {description}".strip()
    _state["bars"][key] = {"done": done, "total": total, "elapsed": elapsed}
    _write(force=total is not None and done >= total)


def _write(force: bool = False) -> None:
    global _last_write
    path = os.environ.get(ENV_VAR)
    now = time.time()
    if not path or (not force and now - _last_write < MIN_INTERVAL_S):
        return
    _last_write = now
    target = Path(path)
    tmp = target.with_name(target.name + ".tmp")
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_text(json.dumps({**_state, "updated": now, "pid": os.getpid()}, ensure_ascii=False),
                       encoding="utf-8")
        os.replace(tmp, target)
    except OSError:
        pass      # arquivo aberto pelo visualizador neste instante: grava na próxima atualização
