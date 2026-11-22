"""Varredura do jogo inteiro: cada arremesso/rebote visto no vídeo vira (ou corrige) um clipe.

Os candidatos (regra, prior, aleatórios) só cobrem o que alguma fonte achou.
Na varredura, quem anota assiste ao jogo todo e marca cada lance no frame
certo, no jogador certo. Esta parte decide o que a marcação faz em clips.csv:

- já existe um clipe do mesmo jogador cobrindo aquele frame: ele passa a ter o
  rótulo e o instante marcados (um candidato pendente é rotulado; um `no_shot`
  vira arremesso, porque quem viu o jogo inteiro tem a palavra final);
- não existe: nasce um clipe `source=manual` centrado no frame marcado.

O progresso de cada jogo (último frame visto, jogo varrido até o fim) fica em
sweeps.json, que vai junto com o dataset.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Union

from .clips import (
    LABEL_PENDING,
    LABEL_SHOT,
    MOMENT_LABELS,
    SOURCE_MANUAL,
    Clip,
    clip_key,
    load_clips,
    save_clips,
)

CLIP_HALF_S = 1.0   # mesma janela dos candidatos (MiningConfig.clip_before_s / clip_after_s)

STATUS_CREATED = "created"       # clipe novo (nenhum candidato cobria o lance)
STATUS_LABELED = "labeled"       # candidato pendente recebeu o rótulo
STATUS_CORRECTED = "corrected"   # candidato já rotulado com outro rótulo foi corrigido
STATUS_UPDATED = "updated"       # mesmo rótulo: instante e/ou tipo atualizados


@dataclass
class SweepMark:
    clip: Clip
    status: str
    previous_label: str
    before: Optional[Dict[str, object]]   # campos do clipe antes da marcação (None se foi criado)


def _covering_clip(clips: Sequence[Clip], game_id: str, track_id: int, frame: int) -> Optional[Clip]:
    """Clipe do jogador cuja janela contém o frame; o de centro mais próximo, se vários."""
    covering = [c for c in clips if c.game_id == game_id and c.track_id == track_id
                and c.start_frame <= frame <= c.end_frame]
    return min(covering, key=lambda c: abs(c.center_frame - frame), default=None)


def apply_sweep_mark(
    clips: List[Clip],
    game_id: str,
    track_id: int,
    frame: int,
    label: str,
    shot_type: str,
    annotator: str,
    fps: float,
) -> SweepMark:
    """Grava em `clips` (em memória) um lance marcado na varredura e diz o que mudou."""
    if label not in MOMENT_LABELS:
        raise ValueError(f"A varredura só marca lances com instante ({sorted(MOMENT_LABELS)}), não {label!r}")
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    clip = _covering_clip(clips, game_id, track_id, frame)
    if clip is None:
        half = int(round(CLIP_HALF_S * fps))
        clip = Clip(game_id=game_id, track_id=track_id, center_frame=frame, start_frame=max(0, frame - half),
                    end_frame=frame + half, source=SOURCE_MANUAL)
        clips.append(clip)
        status, previous, before = STATUS_CREATED, LABEL_PENDING, None
    else:
        previous, before = clip.label, {f.name: getattr(clip, f.name) for f in fields(Clip)}
        if previous == label:
            status = STATUS_UPDATED
        else:
            status = STATUS_LABELED if previous == LABEL_PENDING else STATUS_CORRECTED

    if label != LABEL_SHOT:
        clip.clear_outcome()       # deixou de ser arremesso (ou nunca foi): resultado e tipo não valem
    elif shot_type:
        clip.shot_type = shot_type
    clip.label = label
    clip.center_frame = frame
    clip.moment_marked = True
    clip.annotator = annotator
    clip.labeled_at = now
    return SweepMark(clip=clip, status=status, previous_label=previous, before=before)


def undo_sweep_mark(clips: List[Clip], mark: SweepMark) -> None:
    """Desfaz em memória: apaga o clipe criado ou restaura os campos anteriores."""
    if mark.before is None:
        clips.remove(mark.clip)
        return
    for name, value in mark.before.items():
        setattr(mark.clip, name, value)


def remove_clip(path: Union[str, Path], clip: Clip) -> None:
    """Tira um clipe do CSV (relendo o arquivo, como update_clips)."""
    key = clip_key(clip)
    save_clips(path, [c for c in load_clips(path) if clip_key(c) != key])


@dataclass
class SweepProgress:
    last_frame: int = 0
    finished: bool = False       # o vídeo foi assistido até o fim ao menos uma vez
    annotator: str = ""
    updated_at: str = ""


def load_sweeps(path: Union[str, Path]) -> Dict[str, SweepProgress]:
    path = Path(path)
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return {game: SweepProgress(**entry) for game, entry in data.items()}


def save_sweep(path: Union[str, Path], game_id: str, progress: SweepProgress) -> None:
    """Grava o progresso de um jogo sem mexer nos outros."""
    path = Path(path)
    sweeps = load_sweeps(path)
    sweeps[game_id] = progress
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps({g: asdict(p) for g, p in sorted(sweeps.items())}, indent=2, ensure_ascii=False) + "\n",
                   encoding="utf-8")
    tmp.replace(path)
