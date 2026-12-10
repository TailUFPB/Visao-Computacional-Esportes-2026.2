"""Tela do resultado dos arremessos (annotate_shot_outcomes.py --outcome / --type-review).

Passos guiados: 1 · tipo do arremesso → 2 · acertou ou errou → frame em que
a bola chega ao aro. O painel da direita tem o aro ampliado e os botões de
tipo e resultado (também clicáveis); a linha do tempo marca o release e o
aro. A lógica das teclas fica em `OutcomeChoice.press`, sem OpenCV, para
poder ser testada.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

from annotation_ui import (
    BG, BORDER, MUTED, PANEL, PANEL_HI, PRESENT, ABSENT, RELEASE, TARGET, TEXT, WARN,
    ClipTarget, TextPainter, _bgr, _blend_rect, _corners, _draw_skeleton, _rect,
)
from src.actions.shot_dataset import (
    NO_RIM_FRAME, OUTCOME_MAKE, OUTCOME_MISS, OUTCOME_UNSURE,
    SHOT_TYPE_DUNK, SHOT_TYPE_FREE_THROW, SHOT_TYPE_JUMP_SHOT, SHOT_TYPE_LAYUP, SHOT_TYPE_NAMES, Clip,
)

RGB = Tuple[int, int, int]

# ----- teclas e lógica -----

KEY_TYPES = {"1": SHOT_TYPE_JUMP_SHOT, "2": SHOT_TYPE_LAYUP, "3": SHOT_TYPE_DUNK, "l": SHOT_TYPE_FREE_THROW}
KEY_RESULTS = {"m": OUTCOME_MAKE, "e": OUTCOME_MISS}
NO_RIM = "no_rim"     # resultado escolhido com "n": a bola não chegou ao aro (air ball, toco)

MSG_ADJUST = "Ajuste com ← → até a bola chegar ao aro antes de confirmar"
MSG_BEFORE_RELEASE = "Esse frame é antes do release (marca vermelha): avance com →"
MSG_NEED_TYPE = "Falta o tipo: aperte 1, 2, 3 ou L para gravar"


@dataclass
class Save:
    """O que gravar no clipe. outcome None = manter o resultado (só o tipo muda, --type-review)."""
    outcome: Optional[str]
    rim_frame: int
    shot_type: str


@dataclass
class OutcomeChoice:
    """Escolhas em andamento no clipe atual."""
    shot_type: str = ""
    marking: str = ""                                  # OUTCOME_MAKE/MISS enquanto procura o frame do aro
    stepped: bool = False                              # andou com ← → desde que começou a marcar
    pending: Optional[Tuple[str, int]] = None          # resultado escolhido antes do tipo
    warn: str = ""

    def press(self, key: str, frame_id: int, release_frame: int, type_review: bool) -> Optional[Save]:
        """Aplica uma tecla de tipo/resultado; devolve o que gravar quando o clipe fica completo."""
        if key in KEY_TYPES:
            chosen = KEY_TYPES[key]
            self.shot_type = "" if self.shot_type == chosen else chosen
            self.warn = ""
            if not self.shot_type:
                return None
            if type_review:
                return Save(None, NO_RIM_FRAME, self.shot_type)
            if self.pending is not None:
                outcome, rim = self.pending
                return Save(outcome, rim, self.shot_type)
            return None
        if type_review:
            return None                                     # o resultado não muda no --type-review

        if key in ("left", "right") and self.marking:
            self.stepped, self.warn = True, ""
            return None
        if key == "esc" and self.marking:
            self.marking, self.stepped, self.warn = "", False, ""
            return None
        if key in KEY_RESULTS and not self.marking:
            self.marking, self.stepped, self.warn = KEY_RESULTS[key], False, ""
            return None
        if key in KEY_RESULTS:
            if not self.stepped:
                self.warn = MSG_ADJUST
                return None
            if frame_id <= release_frame:
                self.warn = MSG_BEFORE_RELEASE
                return None
            return self._decide(KEY_RESULTS[key], frame_id)
        if key == "n" and self.marking:
            return self._decide(self.marking, NO_RIM_FRAME)
        if key == "u":
            return self._decide(OUTCOME_UNSURE, NO_RIM_FRAME)
        return None

    def _decide(self, outcome: str, rim_frame: int) -> Optional[Save]:
        self.marking, self.stepped = "", False
        if not self.shot_type:
            self.pending, self.warn = (outcome, rim_frame), MSG_NEED_TYPE
            return None
        return Save(outcome, rim_frame, self.shot_type)


# ----- tela -----

TYPE_BUTTONS: List[Tuple[str, str, str, RGB]] = [
    ("1", SHOT_TYPE_JUMP_SHOT, "Arremesso", (52, 152, 219)),
    ("2", SHOT_TYPE_LAYUP, "Bandeja", (241, 196, 15)),
    ("3", SHOT_TYPE_DUNK, "Enterrada", (231, 76, 60)),
    ("L", SHOT_TYPE_FREE_THROW, "Lance livre", (155, 89, 182)),
]
RESULT_BUTTONS: List[Tuple[str, str, str, RGB]] = [
    ("M", OUTCOME_MAKE, "Acertou", (46, 204, 113)),
    ("E", OUTCOME_MISS, "Errou", (231, 76, 60)),
    ("U", OUTCOME_UNSURE, "Incerto", (155, 89, 182)),
    ("N", NO_RIM, "Não chegou ao aro", (150, 152, 166)),
]
RESULT_NAMES = {OUTCOME_MAKE: "acertou", OUTCOME_MISS: "errou", OUTCOME_UNSURE: "incerto"}
RIM_GREEN: RGB = (46, 204, 113)
RELEASE_RED: RGB = (231, 76, 60)


@dataclass
class OutcomeView:
    pos: int
    total: int
    clip: Clip
    index: int                       # frame atual dentro da janela
    frame_ids: List[int]
    playing: bool
    speed: float
    choice: OutcomeChoice
    type_review: bool
    twins: List[str]
    last: str = ""
    rebound_hint: str = ""           # "rebote do #7 1,2 s depois": o resultado já abre em "errou"


class OutcomeUI:
    """Barra de passos em cima, vídeo à esquerda, aro e botões à direita, linha do tempo embaixo."""

    def __init__(self, width: int = 1600, sidebar: int = 400,
                 rim_zoom: Optional[Callable[[np.ndarray, int], np.ndarray]] = None):
        self.width, self.sidebar = width, sidebar
        self.topbar, self.bottom, self.pad = 80, 108, 14
        self.paint = TextPainter()
        self.rim_zoom = rim_zoom
        self.buttons: Dict[str, Tuple[int, int, int, int]] = {}   # tecla -> retângulo clicável
        self._timeline: Optional[Tuple[int, int, int, int, int]] = None
        self._toast: Optional[Tuple[str, RGB, float]] = None
        self._vw = width - sidebar
        self._vy = self.topbar
        self._vh = 0

    # ----- interação -----

    def toast(self, text: str, color: RGB, seconds: float = 1.4) -> None:
        self._toast = (text, color, time.monotonic() + seconds)

    def button_at(self, x: int, y: int) -> Optional[str]:
        for key, (x1, y1, x2, y2) in self.buttons.items():
            if x1 <= x <= x2 and y1 <= y <= y2:
                return key
        return None

    def timeline_index(self, x: int, y: int) -> Optional[int]:
        if self._timeline is None:
            return None
        x1, y1, x2, y2, n = self._timeline
        if not (x1 - 6 <= x <= x2 + 6 and y1 - 14 <= y <= y2 + 14):
            return None
        return int(np.clip((x - x1) / max(1, x2 - x1) * n, 0, n - 1))

    # ----- desenho -----

    def render(self, frame: np.ndarray, target: ClipTarget, v: OutcomeView) -> np.ndarray:
        self._vh = int(round(frame.shape[0] * self._vw / frame.shape[1]))
        zsize = self.sidebar - 2 * self.pad
        side_h = 30 + zsize + 16 + 2 * (28 + 2 * 52) + 12
        body = max(self._vh, side_h)
        height = self.topbar + body + self.bottom
        self._vy = self.topbar + (body - self._vh) // 2
        canvas = np.full((height, self.width, 3), _bgr(BG), dtype=np.uint8)

        self._video(canvas, frame, target, v)
        self._topbar(canvas, v)
        self._sidebar(canvas, frame, v, zsize)
        self._bottom(canvas, target, v, self.topbar + body)
        self._toast_box(canvas)
        return self.paint.flush(canvas)

    def _video(self, canvas: np.ndarray, frame: np.ndarray, target: ClipTarget, v: OutcomeView) -> None:
        vw, vh, vy = self._vw, self._vh, self._vy
        scale = vw / frame.shape[1]
        video = cv2.resize(frame, (vw, vh), interpolation=cv2.INTER_LINEAR)
        box = target.box(v.index)
        if box is not None:
            x1, y1, x2, y2 = (box * scale).astype(int)
            _draw_skeleton(video, target.keypoints(v.index)[:, :2] * scale, 1)
            _corners(video, x1, y1, x2, y2, TARGET, 3)
        canvas[vy:vy + vh, 0:vw] = video
        frame_id = v.frame_ids[v.index]
        if abs(frame_id - v.clip.center_frame) <= 1:
            _rect(canvas, 0, vy, vw - 1, vy + vh - 1, RELEASE_RED, 5)
        elif v.choice.marking:
            _rect(canvas, 0, vy, vw - 1, vy + vh - 1, RELEASE, 4)
        elif v.clip.rim_frame != NO_RIM_FRAME and abs(frame_id - v.clip.rim_frame) <= 1:
            _rect(canvas, 0, vy, vw - 1, vy + vh - 1, RIM_GREEN, 5)
        if box is not None:
            x1, y1 = int(box[0] * scale), int(box[1] * scale) + vy
            tag = f"ARREMESSADOR #{v.clip.track_id}"
            tw = self.paint.width(tag, 14, True) + 12
            ty = max(vy, y1 - 26)
            _rect(canvas, x1, ty, x1 + tw, ty + 22, TARGET)
            self.paint.text((x1 + 6, ty + 11), tag, 14, BG, True, "lm")
        else:
            _blend_rect(canvas, 0, vy, vw, vy + 32, ABSENT, 0.85)
            self.paint.text((vw // 2, vy + 16), "Arremessador não detectado neste frame", 15, TEXT, True, "mm")

    def _step(self, v: OutcomeView) -> Tuple[str, str]:
        c = v.choice
        if v.type_review:
            return "QUAL É O TIPO DESTE ARREMESSO?", "1 arremesso · 2 bandeja · 3 enterrada · L lance livre  (grava e avança)"
        if c.marking:
            name = RESULT_NAMES[c.marking].upper()
            key = "M" if c.marking == OUTCOME_MAKE else "E"
            if v.rebound_hint and c.marking == OUTCOME_MISS:
                name = f"ERROU ({v.rebound_hint})"
            return (f"{name}: MARQUE O FRAME EM QUE A BOLA CHEGA AO ARO",
                    f"← → até a bola chegar ao aro e aperte {key} de novo  ·  N não chegou ao aro  ·  Esc cancela")
        if not c.shot_type:
            return "PASSO 1 · QUAL É O TIPO?", "1 arremesso · 2 bandeja · 3 enterrada · L lance livre  (ou clique no botão)"
        return ("PASSO 2 · ACERTOU OU ERROU?",
                f"{SHOT_TYPE_NAMES[c.shot_type].capitalize()} escolhido  ·  M acertou · E errou · U incerto")

    def _topbar(self, canvas: np.ndarray, v: OutcomeView) -> None:
        p, pad = self.paint, self.pad
        marking = bool(v.choice.marking)
        _rect(canvas, 0, 0, self.width, self.topbar, (70, 44, 10) if marking else PANEL)
        label = "Tipo" if v.type_review else "Arremesso"
        p.text((pad, 12), f"{label} {v.pos + 1} de {v.total}", 20, TEXT, True)
        p.text((pad, 44), f"{v.clip.game_id}  ·  jogador #{v.clip.track_id}", 14, MUTED)
        title, sub = self._step(v)
        cx = self._vw // 2 + 120
        p.text((cx, 24), title, 22, RELEASE if marking else TEXT, True, "mm")
        if v.choice.warn:
            p.text((cx, 56), v.choice.warn, 15, WARN, True, "mm")
        else:
            p.text((cx, 56), sub, 14, MUTED, False, "mm")
        state = "Reproduzindo" if v.playing else "Pausado"
        p.text((self.width - pad, 14), f"{state}  ·  {v.speed:g}x", 15, TEXT, True, "ra")
        if v.twins:
            p.text((self.width - pad, 44), f"DUPLICATA? {', '.join(v.twins)}", 13, WARN, True, "ra")
        frac = v.pos / max(1, v.total)
        _rect(canvas, 0, self.topbar - 4, self.width, self.topbar, BORDER)
        _rect(canvas, 0, self.topbar - 4, int(self.width * frac), self.topbar, TARGET)

    def _sidebar(self, canvas: np.ndarray, frame: np.ndarray, v: OutcomeView, zsize: int) -> None:
        p, x = self.paint, self._vw + self.pad
        _rect(canvas, self._vw, self.topbar, self.width, canvas.shape[0] - self.bottom, PANEL)
        y = self.topbar + 10
        p.text((x, y), "ARO AMPLIADO", 13, MUTED, True)
        p.text((x + zsize, y), "a bola passou pela cesta?", 13, MUTED, False, "ra")
        y += 20
        if self.rim_zoom is not None:
            canvas[y:y + zsize, x:x + zsize] = self.rim_zoom(frame, zsize)
        _rect(canvas, x - 1, y - 1, x + zsize, y + zsize, BORDER, 1)
        y += zsize + 16
        self.buttons = {}
        c = v.choice
        y = self._button_grid(canvas, x, y, zsize, "TIPO", TYPE_BUTTONS,
                              lambda value: c.shot_type == value, lambda value: False, enabled=True)
        armed = (lambda value: c.marking == value or (value == NO_RIM and bool(c.marking)))
        current = (lambda value: c.pending is not None and c.pending[0] == value) if c.pending else \
            (lambda value: v.clip.outcome == value)
        self._button_grid(canvas, x, y + 12, zsize, "RESULTADO", RESULT_BUTTONS, current, armed,
                          enabled=not v.type_review)

    def _button_grid(self, canvas: np.ndarray, x: int, y: int, width: int, title: str,
                     buttons: List[Tuple[str, str, str, RGB]], selected: Callable[[str], bool],
                     armed: Callable[[str], bool], enabled: bool) -> int:
        p = self.paint
        p.text((x, y), title, 13, MUTED, True)
        if not enabled:
            p.text((x + width, y), "já marcado", 13, MUTED, False, "ra")
        y += 24
        bw, bh, gap = (width - 8) // 2, 46, 8
        for i, (key, value, name, color) in enumerate(buttons):
            bx, by = x + (i % 2) * (bw + gap), y + (i // 2) * (bh + 6)
            sel, arm = selected(value), armed(value)
            fill = PANEL_HI if (sel or arm) else BG
            _rect(canvas, bx, by, bx + bw, by + bh, fill)
            _rect(canvas, bx, by, bx + 5, by + bh, color if enabled else BORDER)
            if sel or arm:
                _rect(canvas, bx, by, bx + bw, by + bh, RELEASE if arm else color, 2)
            _rect(canvas, bx + 12, by + 9, bx + 40, by + bh - 9, PANEL_HI)
            p.text((bx + 26, by + bh // 2), key, 16, TEXT if enabled else MUTED, True, "mm")
            label = "Confirmar aqui" if arm and value != NO_RIM else name
            p.text((bx + 50, by + bh // 2), label, 15, (color if enabled else MUTED) if (sel or arm) else
                   (TEXT if enabled else MUTED), sel or arm, "lm")
            if enabled:
                self.buttons[key.lower()] = (bx, by, bx + bw, by + bh)
        return y + 2 * (bh + 6)

    def _bottom(self, canvas: np.ndarray, target: ClipTarget, v: OutcomeView, y0: int) -> None:
        p, pad = self.paint, self.pad
        _rect(canvas, 0, y0, self.width, canvas.shape[0], PANEL)
        _rect(canvas, 0, y0, self.width, y0 + 1, BORDER)
        n = len(v.frame_ids)
        x1, x2 = pad, self.width - pad
        p.text((x1, y0 + 10), "LINHA DO TEMPO", 13, MUTED, True)
        p.text((x1 + 130, y0 + 10), "clique ou arraste para ir ao frame  ·  ← → frame a frame  ·  espaço play/pausa"
               "  ·  − + velocidade  ·  P pula  ·  B volta  ·  Z desfaz  ·  K remarca o aro  ·  Q sai", 13, MUTED)
        ty1, ty2 = y0 + 36, y0 + 58
        self._timeline = (x1, ty1, x2, ty2, n)
        cell = (x2 - x1) / n
        for i in range(n):
            color = PRESENT if target.present[i] else ABSENT
            _rect(canvas, x1 + i * cell, ty1, x1 + (i + 1) * cell - (1 if cell > 4 else 0), ty2, color)
        for frame, color, name in ((v.clip.center_frame, RELEASE_RED, "release"),
                                   (v.clip.rim_frame, RIM_GREEN, "aro")):
            if frame in v.frame_ids:
                cx = int(x1 + (v.frame_ids.index(frame) + 0.5) * cell)
                cv2.line(canvas, (cx, ty1 - 4), (cx, ty2 + 4), _bgr(color), 2)
                p.text((cx, ty2 + 6), name, 12, color, True, "ma")
        cx = int(x1 + (v.index + 0.5) * cell)
        head = RELEASE if v.choice.marking else TARGET
        cv2.line(canvas, (cx, ty1 - 8), (cx, ty2 + 2), _bgr(head), 3)
        fps_text = f"frame {v.index + 1}/{n}"
        p.text((x2, y0 + 10), fps_text, 13, TEXT, False, "ra")
        if v.last:
            p.text((x1, ty2 + 22), f"Último: {v.last}", 13, TEXT)

    def _toast_box(self, canvas: np.ndarray) -> None:
        if self._toast is None or time.monotonic() >= self._toast[2]:
            return
        text, color, _ = self._toast
        p = self.paint
        tw = p.width(text, 22, True) + 48
        x1, y1 = (self._vw - tw) // 2, self._vy + 44
        _blend_rect(canvas, x1, y1, x1 + tw, y1 + 48, BG, 0.85)
        _rect(canvas, x1, y1, x1 + 6, y1 + 48, color)
        p.text((self._vw // 2 + 3, y1 + 24), text, 22, color, True, "mm")
