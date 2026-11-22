"""Interface da ferramenta de anotação de arremessos (OpenCV desenha, Pillow escreve).

Princípios de IHC aplicados (heurísticas de Nielsen):
- visibilidade do estado: progresso da fila, reprodução/pausa e velocidade,
  modo "marcar release" com cor própria, linha do tempo com o cursor e um
  aviso a cada rótulo salvo;
- reconhecer em vez de lembrar: a pergunta e as teclas ficam sempre na tela,
  e só aparecem as teclas que valem no modo atual;
- controle do usuário: T troca o jogador (clique em outro box cria um clipe
  dele), quando o pré-anotador escolheu o jogador errado;
- prevenir e desfazer erros: Esc cancela o release, Z desfaz, o rótulo atual
  do clipe aparece destacado, e a linha do tempo mostra onde o alvo some
  (sinal de troca de ID, caso de "incerto");
- foco: o resto da quadra fica escurecido, o alvo aparece ampliado e o zoom é
  estabilizado (não treme junto com o box);
- fadiga: o rodapé conta o tempo de sessão e sugere uma pausa depois de 50 min.
"""

from __future__ import annotations

import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.actions.shot_dataset import (
    LABEL_NO_SHOT,
    LABEL_REBOUND,
    LABEL_SHOT,
    LABEL_UNSURE,
    SHOT_TYPE_NAMES,
    Clip,
    GameTracks,
)
from src.core.coco_skeleton import COCO_SKELETON_EDGES

RGB = Tuple[int, int, int]

# Tema escuro: o vídeo é o que tem mais contraste na tela.
BG: RGB = (18, 18, 22)
PANEL: RGB = (30, 31, 37)
PANEL_HI: RGB = (46, 48, 58)
BORDER: RGB = (62, 64, 76)
TEXT: RGB = (236, 236, 240)
MUTED: RGB = (150, 152, 166)
TARGET: RGB = (255, 214, 0)
RELEASE: RGB = (255, 159, 26)
WARN: RGB = (255, 120, 90)
ABSENT: RGB = (110, 42, 42)
PRESENT: RGB = (74, 78, 92)


@dataclass(frozen=True)
class LabelStyle:
    key: str
    name: str
    hint: str
    color: RGB


# A cor nunca é a única pista: cada rótulo tem também tecla e nome.
LABEL_STYLES: Dict[str, LabelStyle] = {
    LABEL_SHOT: LabelStyle("A", "Arremesso", "tenta arremessar (marca o release)", (46, 204, 113)),
    LABEL_NO_SHOT: LabelStyle("N", "Não arremesso", "passe, toco, finta, corrida", (231, 76, 60)),
    LABEL_REBOUND: LabelStyle("E", "Rebote", "pega a bola após arremesso que errou (marca a posse)", (52, 152, 219)),
    LABEL_UNSURE: LabelStyle("U", "Incerto", "troca de ID ou jogador escondido", (155, 89, 182)),
}

# Rótulos que pedem um instante: (nome do instante, quando ele acontece)
MOMENTS: Dict[str, Tuple[str, str]] = {
    LABEL_SHOT: ("release", "a bola sai da mão"),
    LABEL_REBOUND: ("posse", "o jogador pega a bola"),
}

# Marcando o release, estas teclas gravam o arremesso já com o tipo (annotate_shot_clips.KEY_SHOT_TYPES).
TYPE_KEYS_TEXT = "1 arremesso · 2 bandeja · 3 enterrada · L lance livre"

SPEEDS = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0)
FATIGUE_S = 50 * 60

_FONTS = {
    False: ["C:/Windows/Fonts/segoeui.ttf", "/System/Library/Fonts/Supplemental/Arial.ttf",
            "/Library/Fonts/Arial.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"],
    True: ["C:/Windows/Fonts/segoeuib.ttf", "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
           "/Library/Fonts/Arial Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"],
}


def _bgr(c: RGB) -> Tuple[int, int, int]:
    return c[2], c[1], c[0]


def _rect(img: np.ndarray, x1: int, y1: int, x2: int, y2: int, color: RGB, thickness: int = -1) -> None:
    cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), _bgr(color), thickness)


def _blend_rect(img: np.ndarray, x1: int, y1: int, x2: int, y2: int, color: RGB, alpha: float) -> None:
    x1, y1 = max(0, int(x1)), max(0, int(y1))
    x2, y2 = min(img.shape[1], int(x2)), min(img.shape[0], int(y2))
    if x2 <= x1 or y2 <= y1:
        return
    roi = img[y1:y2, x1:x2]
    roi[:] = (roi * (1 - alpha) + np.array(_bgr(color)) * alpha).astype(np.uint8)


class TextPainter:
    """Junta os textos do frame e escreve todos numa passada do Pillow (com acentos)."""

    def __init__(self):
        self._fonts: Dict[Tuple[int, bool], ImageFont.FreeTypeFont] = {}
        self._ops: List[Tuple] = []

    def font(self, size: int, bold: bool = False):
        key = (size, bold)
        if key not in self._fonts:
            self._fonts[key] = _load_font(size, bold)
        return self._fonts[key]

    def width(self, text: str, size: int, bold: bool = False) -> int:
        return int(self.font(size, bold).getlength(text))

    def text(self, xy: Tuple[float, float], text: str, size: int = 16, color: RGB = TEXT,
             bold: bool = False, anchor: str = "la") -> None:
        self._ops.append((xy, text, size, color, bold, anchor))

    def flush(self, canvas: np.ndarray, regions: bool = False) -> np.ndarray:
        """Escreve os textos pendentes. `regions` converte só a área de cada texto
        (rápido para poucos textos espalhados); sem ele, converte a tela inteira."""
        if regions:
            for xy, text, size, color, bold, anchor in self._ops:
                font = self.font(size, bold)
                l, t, r, b = font.getbbox(text, anchor=anchor)
                x1, y1 = max(0, int(xy[0] + l) - 2), max(0, int(xy[1] + t) - 2)
                x2, y2 = min(canvas.shape[1], int(xy[0] + r) + 2), min(canvas.shape[0], int(xy[1] + b) + 2)
                if x2 <= x1 or y2 <= y1:
                    continue
                image = Image.fromarray(cv2.cvtColor(canvas[y1:y2, x1:x2], cv2.COLOR_BGR2RGB))
                ImageDraw.Draw(image).text((xy[0] - x1, xy[1] - y1), text, font=font, fill=color, anchor=anchor)
                canvas[y1:y2, x1:x2] = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
            self._ops.clear()
            return canvas
        image = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(image)
        for xy, text, size, color, bold, anchor in self._ops:
            draw.text(xy, text, font=self.font(size, bold), fill=color, anchor=anchor)
        self._ops.clear()
        return cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)


def _load_font(size: int, bold: bool):
    candidates = list(_FONTS[bold])
    try:
        import matplotlib
        ttf = Path(matplotlib.__file__).parent / "mpl-data" / "fonts" / "ttf"
        candidates.append(str(ttf / ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")))
    except ImportError:
        pass
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default(size)


def box_at(boxes: np.ndarray, x: float, y: float) -> Optional[int]:
    """Índice do box (x1, y1, x2, y2) que contém o ponto; o menor, se vários se sobrepõem."""
    boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
    inside = (boxes[:, 0] <= x) & (x <= boxes[:, 2]) & (boxes[:, 1] <= y) & (y <= boxes[:, 3])
    if not inside.any():
        return None
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    idx = np.flatnonzero(inside)
    return int(idx[np.argmin(area[idx])])


class GameIndex:
    """Índices de um jogo para achar o alvo e os outros jogadores por frame."""

    def __init__(self, tracks: GameTracks):
        self.tracks = tracks
        self.rows: Dict[Tuple[int, int], int] = {
            (int(f), int(t)): i for i, (f, t) in enumerate(zip(tracks.frame_ids, tracks.track_ids))
        }
        self.by_frame = tracks.indices_by_frame()


class ClipTarget:
    """Box do alvo em cada frame do clipe e a janela do zoom, estabilizada.

    O zoom usa um tamanho fixo por clipe e um centro suavizado: seguir o box
    frame a frame faz a imagem tremer e cansa a vista. Nos frames em que o
    alvo some, o centro é interpolado entre os frames vizinhos.
    """

    def __init__(self, game: "GameIndex", clip: Clip, frame_ids: Sequence[int], frame_shape: Tuple[int, int]):
        self.tracks = game.tracks
        self.frame_ids = list(frame_ids)
        self.rows: List[Optional[int]] = [game.rows.get((f, clip.track_id)) for f in self.frame_ids]
        self.others: List[List[int]] = [
            [j for j in game.by_frame.get(f, []) if j != r] for f, r in zip(self.frame_ids, self.rows)
        ]
        self.present = np.array([r is not None for r in self.rows])
        self.frame_shape = frame_shape
        self.crop_side, self.crop_xy = self._stable_crops()

    def box(self, i: int) -> Optional[np.ndarray]:
        row = self.rows[i]
        return None if row is None else self.tracks.boxes[row]

    def keypoints(self, i: int) -> Optional[np.ndarray]:
        row = self.rows[i]
        return None if row is None else self.tracks.keypoints[row]

    def track_at(self, i: int, x: float, y: float) -> Optional[int]:
        """track_id do outro jogador sob o ponto (coordenadas do frame original)."""
        rows = self.others[i]
        if not rows:
            return None
        j = box_at(self.tracks.boxes[rows], x, y)
        return None if j is None else int(self.tracks.track_ids[rows[j]])

    def _stable_crops(self) -> Tuple[int, Optional[np.ndarray]]:
        """Lado do recorte (fixo no clipe) e o canto superior esquerdo de cada frame."""
        idx = np.flatnonzero(self.present)
        if idx.size == 0:
            return 0, None
        boxes = np.array([self.tracks.boxes[self.rows[i]] for i in idx], dtype=float)
        cx = (boxes[:, 0] + boxes[:, 2]) / 2
        cy = (boxes[:, 1] + boxes[:, 3]) / 2
        size = np.maximum(boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1])
        side = int(round(max(48.0, 1.4 * float(np.percentile(size, 90)))))
        n = len(self.frame_ids)
        all_i = np.arange(n)
        cx, cy = np.interp(all_i, idx, cx), np.interp(all_i, idx, cy)
        k = min(7, n)
        kernel = np.ones(k) / k
        cx = np.convolve(np.pad(cx, (k // 2, k - 1 - k // 2), mode="edge"), kernel, mode="valid")
        cy = np.convolve(np.pad(cy, (k // 2, k - 1 - k // 2), mode="edge"), kernel, mode="valid")
        return side, np.round(np.stack([cx - side / 2, cy - side / 2], axis=1)).astype(int)

    def zoom(self, frame: np.ndarray, i: int, out_size: int, skeleton: bool) -> Tuple[np.ndarray, float]:
        """Recorte quadrado em volta do alvo, ampliado; devolve também o fator de ampliação."""
        if self.crop_xy is None:
            return np.zeros((out_size, out_size, 3), dtype=np.uint8), 0.0
        side = self.crop_side
        x1, y1 = (int(v) for v in self.crop_xy[i])
        x2, y2 = x1 + side, y1 + side
        crop = np.zeros((side, side, 3), dtype=np.uint8)
        fx1, fy1 = max(0, x1), max(0, y1)
        fx2, fy2 = min(frame.shape[1], x2), min(frame.shape[0], y2)
        if fx2 > fx1 and fy2 > fy1:
            crop[fy1 - y1:fy2 - y1, fx1 - x1:fx2 - x1] = frame[fy1:fy2, fx1:fx2]
        scale = out_size / side
        out = cv2.resize(crop, (out_size, out_size), interpolation=cv2.INTER_CUBIC)
        box = self.box(i)
        if box is not None:
            bx1, by1, bx2, by2 = ((box - [x1, y1, x1, y1]) * scale).astype(int)
            _corners(out, bx1, by1, bx2, by2, TARGET, 2)
            if skeleton:
                _draw_skeleton(out, (self.keypoints(i)[:, :2] - [x1, y1]) * scale, 2)
        return out, scale


def _corners(img: np.ndarray, x1: int, y1: int, x2: int, y2: int, color: RGB, t: int) -> None:
    """Box só com os cantos: marca o alvo sem esconder braço e bola."""
    L = max(8, int(0.25 * min(x2 - x1, y2 - y1)))
    c = _bgr(color)
    for (px, py, dx, dy) in ((x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)):
        cv2.line(img, (px, py), (px + dx * L, py), c, t, cv2.LINE_AA)
        cv2.line(img, (px, py), (px, py + dy * L), c, t, cv2.LINE_AA)


def _draw_skeleton(img: np.ndarray, pts: np.ndarray, t: int) -> None:
    for a, b in COCO_SKELETON_EDGES:
        pa, pb = pts[a], pts[b]
        if np.isfinite(pa).all() and np.isfinite(pb).all():
            cv2.line(img, tuple(pa.astype(int)), tuple(pb.astype(int)), _bgr(TARGET), t, cv2.LINE_AA)


@dataclass
class Session:
    """Contagem da sessão, para o rodapé (ritmo e aviso de pausa)."""
    started: float = field(default_factory=time.monotonic)
    counts: Counter = field(default_factory=Counter)

    @property
    def elapsed(self) -> float:
        return time.monotonic() - self.started


@dataclass
class ViewState:
    pos: int
    total: int
    clip: Clip
    index: int                 # frame atual dentro do clipe
    playing: bool
    speed: float
    marking: str               # rótulo cujo instante está sendo marcado ("" = nenhum)
    last: str                  # "clipe → rótulo" do último rótulo salvo
    session: Session
    show_score: bool = False
    picking: bool = False      # esperando o clique no outro jogador
    banner: Optional[Tuple[str, str, RGB]] = None  # (título, subtítulo, cor): troca a pergunta do topo


@dataclass(frozen=True)
class Geometry:
    """Posições da tela para um tamanho de frame (fixas dentro de um jogo)."""
    width: int
    height: int
    vw: int            # vídeo: largura, altura e topo
    vh: int
    vy: int
    zx: int            # zoom: canto e lado
    zy: int
    zsize: int
    bottom_y: int      # início da faixa de baixo


class AnnotatorUI:
    """Monta a tela: barra de topo, vídeo, painel lateral e linha do tempo.

    Tudo o que não muda a cada frame (textos, painel, linha do tempo) vira uma
    "moldura" guardada em cache; por frame só entram vídeo, zoom, cursor e
    poucos textos. Escrever ~50 textos com o Pillow a cada frame passava do
    orçamento de 33 ms de um vídeo a 30 fps.
    """

    def __init__(self, width: int = 1600, sidebar: int = 380):
        self.width = width
        self.sidebar = sidebar
        self.topbar = 76
        self.bottom = 104
        self.pad = 14
        self.focus = True        # F: escurece a quadra fora do alvo
        self.others = False      # O: boxes dos outros jogadores
        self.skeleton = False    # K: esqueleto do alvo
        self.show_help = False
        self.paint = TextPainter()
        self._toast: Optional[Tuple[str, RGB, float]] = None
        self._timeline: Optional[Tuple[int, int, int, int, int]] = None  # x1, y1, x2, y2, n
        self._chrome: Optional[np.ndarray] = None
        self._chrome_key: Optional[Tuple] = None
        self._geom: Optional[Geometry] = None

    # ----- interação -----

    def toast(self, text: str, color: RGB, seconds: float = 1.2) -> None:
        self._toast = (text, color, time.monotonic() + seconds)

    @property
    def toast_active(self) -> bool:
        return self._toast is not None and time.monotonic() < self._toast[2]

    def toast_expired(self) -> bool:
        """True uma vez quando o aviso acaba de vencer (a tela precisa ser redesenhada sem ele)."""
        if self._toast is not None and not self.toast_active:
            self._toast = None
            return True
        return False

    def timeline_index(self, x: int, y: int) -> Optional[int]:
        """Frame do clipe sob o mouse, se o clique cair na linha do tempo."""
        if self._timeline is None:
            return None
        x1, y1, x2, y2, n = self._timeline
        if not (x1 - 6 <= x <= x2 + 6 and y1 - 14 <= y <= y2 + 14):
            return None
        return int(np.clip((x - x1) / max(1, x2 - x1) * n, 0, n - 1))

    def video_point(self, x: int, y: int, frame_shape: Tuple[int, ...]) -> Optional[Tuple[float, float]]:
        """Ponto da tela convertido para o frame original; None fora do vídeo."""
        g = self._geom
        if g is None or not (0 <= x < g.vw and g.vy <= y < g.vy + g.vh):
            return None
        scale = g.vw / frame_shape[1]
        return x / scale, (y - g.vy) / scale

    # ----- desenho -----

    def geometry(self, frame_shape: Tuple[int, ...]) -> Geometry:
        vw = self.width - self.sidebar
        vh = int(round(frame_shape[0] * vw / frame_shape[1]))
        zsize = self.sidebar - 2 * self.pad
        sidebar_h = 34 + zsize + 14 + 24 + 4 * 48 + 10 + 24 + 4 * 24 + 6 + 20 + 12
        body = max(vh, sidebar_h)
        return Geometry(width=self.width, height=self.topbar + body + self.bottom,
                        vw=vw, vh=vh, vy=self.topbar + (body - vh) // 2,
                        zx=vw + self.pad, zy=self.topbar + 34, zsize=zsize,
                        bottom_y=self.topbar + body)

    def render(self, frame: np.ndarray, target: ClipTarget, s: ViewState) -> np.ndarray:
        g = self._geom = self.geometry(frame.shape)
        sess = s.session
        key = (g, s.pos, s.total, s.clip.clip_id, s.clip.label, s.clip.center_frame, s.marking, s.picking,
               s.playing,
               s.speed, s.last, s.show_score, s.banner, self.focus, self.others, self.skeleton,
               int(sess.elapsed // 60), sum(sess.counts.values()))
        if key != self._chrome_key:
            self._chrome = self._draw_chrome(g, target, s)
            self._chrome_key = key
        canvas = self._chrome.copy()

        canvas[g.vy:g.vy + g.vh, 0:g.vw] = self._video(frame, target, s, g)
        zoom, _ = target.zoom(frame, s.index, g.zsize, self.skeleton)
        canvas[g.zy:g.zy + g.zsize, g.zx:g.zx + g.zsize] = zoom
        self._dynamic(canvas, target, s, g)
        canvas = self.paint.flush(canvas, regions=True)
        if self.show_help:
            self._help(canvas)
            canvas = self.paint.flush(canvas)
        return canvas

    def _draw_chrome(self, g: Geometry, target: ClipTarget, s: ViewState) -> np.ndarray:
        canvas = np.empty((g.height, g.width, 3), dtype=np.uint8)
        canvas[:] = _bgr(BG)
        self._topbar(canvas, s, g)
        self._sidebar(canvas, target, s, g)
        self._bottom(canvas, target, s, g)
        return self.paint.flush(canvas)

    def _video(self, frame: np.ndarray, target: ClipTarget, s: ViewState, g: Geometry) -> np.ndarray:
        scale = g.vw / frame.shape[1]
        video = cv2.resize(frame, (g.vw, g.vh), interpolation=cv2.INTER_LINEAR)
        box = target.box(s.index)
        if box is not None:
            x1, y1, x2, y2 = (box * scale).astype(int)
            if self.focus and not s.picking:
                # Foco: escurece tudo e devolve uma área folgada em volta do alvo.
                bw, bh = x2 - x1, y2 - y1
                fx1, fy1 = max(0, x1 - bw), max(0, y1 - bh // 2)
                fx2, fy2 = min(g.vw, x2 + bw), min(g.vh, y2 + bh // 3)
                keep = video[fy1:fy2, fx1:fx2].copy()
                video = cv2.convertScaleAbs(video, alpha=0.42)
                video[fy1:fy2, fx1:fx2] = keep
            if self.others or s.picking:
                for j in target.others[s.index]:
                    ox1, oy1, ox2, oy2 = (target.tracks.boxes[j] * scale).astype(int)
                    _rect(video, ox1, oy1, ox2, oy2, RELEASE if s.picking else MUTED, 2 if s.picking else 1)
            if self.skeleton:
                _draw_skeleton(video, target.keypoints(s.index)[:, :2] * scale, 1)
            _corners(video, x1, y1, x2, y2, TARGET, 3)
        elif s.picking:
            for j in target.others[s.index]:
                ox1, oy1, ox2, oy2 = (target.tracks.boxes[j] * scale).astype(int)
                _rect(video, ox1, oy1, ox2, oy2, RELEASE, 2)
        return video

    def _dynamic(self, canvas: np.ndarray, target: ClipTarget, s: ViewState, g: Geometry) -> None:
        """O que muda a cada frame: marcas sobre o vídeo e o zoom, cursor e tempo."""
        p = self.paint
        if s.marking or s.picking:
            _rect(canvas, 0, g.vy, g.vw - 1, g.vy + g.vh - 1, RELEASE, 4)
        if s.picking:
            scale = g.vw / target.frame_shape[1]
            for j in target.others[s.index]:
                ox1, oy1 = int(target.tracks.boxes[j][0] * scale), int(target.tracks.boxes[j][1] * scale) + g.vy
                tag = f"#{int(target.tracks.track_ids[j])}"
                tw = p.width(tag, 12, True) + 8
                ty = max(g.vy, oy1 - 18)
                _rect(canvas, ox1, ty, ox1 + tw, ty + 16, RELEASE)
                p.text((ox1 + 4, ty + 8), tag, 12, BG, True, "lm")

        box = target.box(s.index)
        if box is not None:
            scale = g.vw / target.frame_shape[1]
            x1, y1 = int(box[0] * scale), int(box[1] * scale) + g.vy
            tag = f"ALVO #{s.clip.track_id}"
            tw = p.width(tag, 14, True) + 12
            ty = max(g.vy, y1 - 26)
            _rect(canvas, x1, ty, x1 + tw, ty + 22, TARGET)
            p.text((x1 + 6, ty + 11), tag, 14, BG, True, "lm")
        else:
            _blend_rect(canvas, 0, g.vy, g.vw, g.vy + 34, ABSENT, 0.85)
            p.text((g.vw // 2, g.vy + 17), "Alvo não detectado neste frame", 16, TEXT, True, "mm")
            zx, zy, zs = g.zx, g.zy, g.zsize
            _blend_rect(canvas, zx, zy + zs - 30, zx + zs, zy + zs, ABSENT, 0.85)
            p.text((zx + zs // 2, zy + zs - 15), "alvo ausente neste frame", 14, TEXT, True, "mm")

        if self.toast_active:
            text, color, _ = self._toast
            tw = p.width(text, 22, True) + 48
            x1, y1 = (g.vw - tw) // 2, g.vy + 48
            _blend_rect(canvas, x1, y1, x1 + tw, y1 + 48, BG, 0.85)
            _rect(canvas, x1, y1, x1 + 6, y1 + 48, color)
            p.text((g.vw // 2 + 3, y1 + 24), text, 22, color, True, "mm")

        # Cursor da linha do tempo e o tempo atual.
        x1, ty1, x2, ty2, n = self._timeline
        cell = (x2 - x1) / n
        cx = int(x1 + (s.index + 0.5) * cell)
        head = RELEASE if s.marking else TARGET
        cv2.line(canvas, (cx, ty1 - 8), (cx, ty2 + 2), _bgr(head), 3)
        cv2.fillPoly(canvas, [np.array([[cx - 7, ty1 - 14], [cx + 7, ty1 - 14], [cx, ty1 - 5]], np.int32)],
                     _bgr(head))
        fps = target.tracks.fps
        p.text((x2, g.bottom_y + 12), f"{s.index / fps:.2f} s de {(n - 1) / fps:.2f} s   ·   frame {s.index + 1}/{n}",
               13, TEXT, False, "ra")

    def _topbar(self, canvas: np.ndarray, s: ViewState, g: Geometry) -> None:
        p, pad, vw = self.paint, self.pad, g.vw
        _rect(canvas, 0, 0, self.width, self.topbar, (70, 44, 10) if s.marking or s.picking else PANEL)

        p.text((pad, 14), f"Clipe {s.pos + 1} de {s.total}", 20, TEXT, True)
        p.text((pad, 44), f"{s.clip.game_id}  ·  jogador #{s.clip.track_id}", 14, MUTED)

        if s.picking:
            p.text((vw // 2 + 60, 24), "CLIQUE NO OUTRO JOGADOR", 22, RELEASE, True, "mm")
            p.text((vw // 2 + 60, 52), "Cria um clipe dele, logo depois deste (este continua aberto)   ·   "
                   "← → muda o frame   ·   Esc cancela", 15, TEXT, False, "mm")
        elif s.marking:
            moment, when = MOMENTS[s.marking]
            key = LABEL_STYLES[s.marking].key
            p.text((vw // 2 + 60, 24), f"MARQUE O {moment.upper()}", 22, RELEASE, True, "mm")
            confirm = TYPE_KEYS_TEXT + f"  (ou {key} sem tipo)" if s.marking == LABEL_SHOT else key
            p.text((vw // 2 + 60, 52), f"← → até o frame em que {when}, depois {confirm}   ·   Esc cancela",
                   15, TEXT, False, "mm")
        elif s.banner is not None:
            title, sub, color = s.banner
            _rect(canvas, 0, 0, 8, self.topbar - 4, color)
            p.text((vw // 2 + 60, 26), title, 22, color, True, "mm")
            p.text((vw // 2 + 60, 54), sub, 14, TEXT, False, "mm")
        else:
            p.text((vw // 2 + 60, 26), "Este jogador (amarelo) tenta um arremesso?", 22, TEXT, True, "mm")
            sub = "Rebote, passe, toco e finta não são arremesso   ·   H mostra a ajuda"
            if s.show_score:
                sub = f"regra {s.clip.rule_score:.2f} ({s.clip.source})   ·   " + sub
            p.text((vw // 2 + 60, 54), sub, 14, MUTED, False, "mm")

        # Estado da reprodução, com ícone desenhado (não depende da fonte).
        x = self.width - pad - 150
        if s.playing:
            cv2.fillPoly(canvas, [np.array([[x, 22], [x, 46], [x + 20, 34]], np.int32)], _bgr(TEXT))
            state = "Reproduzindo"
        else:
            _rect(canvas, x, 22, x + 6, 46, TEXT)
            _rect(canvas, x + 12, 22, x + 18, 46, TEXT)
            state = "Pausado"
        p.text((x + 32, 20), state, 16, TEXT, True)
        p.text((x + 32, 42), f"velocidade {s.speed:g}x  (− +)", 13, MUTED)

        # Progresso da fila numa faixa fina no pé da barra.
        frac = s.pos / max(1, s.total)
        _rect(canvas, 0, self.topbar - 4, self.width, self.topbar, BORDER)
        _rect(canvas, 0, self.topbar - 4, int(self.width * frac), self.topbar, TARGET)

    def _sidebar(self, canvas: np.ndarray, target: ClipTarget, s: ViewState, g: Geometry) -> None:
        p = self.paint
        x0 = g.vw
        _rect(canvas, x0, self.topbar, self.width, g.bottom_y, PANEL)
        _rect(canvas, x0, self.topbar, x0 + 1, g.bottom_y, BORDER)
        x, size = g.zx, g.zsize

        p.text((x, self.topbar + 12), "JOGADOR ALVO", 13, MUTED, True)
        if target.crop_side:
            mag = size / target.crop_side
            p.text((x + size, self.topbar + 12), f"ampliado {mag:.1f}x · estabilizado", 13, MUTED, False, "ra")
        _rect(canvas, x - 1, g.zy - 1, x + size, g.zy + size, BORDER, 1)
        y = g.zy + size + 14

        p.text((x, y), "RÓTULO", 13, MUTED, True)
        if s.clip.label:
            cur = LABEL_STYLES.get(s.clip.label)
            kind = f" ({SHOT_TYPE_NAMES[s.clip.shot_type]})" if s.clip.shot_type in SHOT_TYPE_NAMES else ""
            p.text((x + size, y), f"atual: {cur.name if cur else s.clip.label}{kind}", 13, TEXT, True, "ra")
        y += 24
        for label, st in LABEL_STYLES.items():
            current = s.clip.label == label
            armed = s.marking == label
            _rect(canvas, x, y, x + size, y + 42, PANEL_HI if current or armed else BG)
            _rect(canvas, x, y, x + 5, y + 42, st.color)
            if current or armed:
                _rect(canvas, x, y, x + size, y + 42, RELEASE if armed else st.color, 1)
            _rect(canvas, x + 14, y + 7, x + 42, y + 35, PANEL_HI)
            _rect(canvas, x + 14, y + 7, x + 42, y + 35, BORDER, 1)
            p.text((x + 28, y + 21), st.key, 16, TEXT, True, "mm")
            p.text((x + 54, y + 4), f"Confirmar {MOMENTS[label][0]}" if armed else st.name, 16,
                   RELEASE if armed else st.color, True)
            p.text((x + 54, y + 24), "neste frame" if armed else st.hint, 12, MUTED)
            if current:
                p.text((x + size - 10, y + 21), "atual", 12, st.color, True, "rm")
            y += 48
        y += 10

        p.text((x, y), "CONTROLES", 13, MUTED, True)
        y += 24
        if s.picking:
            keys = [("clique", "escolher jogador"), ("← →", "mudar frame"), ("Esc", "cancelar")]
        elif s.marking == LABEL_SHOT:
            keys = [("1", "arremesso"), ("2", "bandeja"), ("3", "enterrada"), ("L", "lance livre"),
                    ("A Enter", "sem tipo"), ("← →", "ajustar frame"), ("Esc", "cancelar"), ("clique", "ir ao frame")]
        elif s.marking:
            others = " ".join(st.key for lb, st in LABEL_STYLES.items() if lb != s.marking)
            keys = [("← →", "ajustar frame"), (f"{LABEL_STYLES[s.marking].key} Enter", "confirmar"),
                    ("Esc", "cancelar"), (others, "trocar rótulo"), ("clique", "ir ao frame")]
        else:
            keys = [("Espaço", "play / pausa"), ("← →", "frame a frame"), ("− +", "velocidade"),
                    ("R", "recomeçar"), ("P  B", "pular / voltar"), ("Z", "desfazer"),
                    ("T", "outro jogador"), ("H  Q", "ajuda / sair")]
        col_w = size // 2
        for i, (k, desc) in enumerate(keys):
            kx, ky = x + (i % 2) * col_w, y + (i // 2) * 24
            p.text((kx, ky), k, 14, TEXT, True)
            p.text((kx + 62, ky), desc, 14, MUTED)
        y += 4 * 24 + 6
        tx = x
        for k, name, on in (("F", "foco", self.focus), ("O", "outros", self.others),
                            ("K", "esqueleto", self.skeleton)):
            cv2.circle(canvas, (tx + 6, y + 9), 5, _bgr(TARGET if on else BORDER), -1 if on else 1, cv2.LINE_AA)
            label = f"{k} {name}"
            p.text((tx + 16, y), label, 13, TEXT if on else MUTED)
            tx += 22 + p.width(label, 13) + 14

    def _bottom(self, canvas: np.ndarray, target: ClipTarget, s: ViewState, g: Geometry) -> None:
        p, pad, y0 = self.paint, self.pad, g.bottom_y
        _rect(canvas, 0, y0, self.width, canvas.shape[0], PANEL)
        _rect(canvas, 0, y0, self.width, y0 + 1, BORDER)
        n = len(target.frame_ids)
        x1, x2 = pad, self.width - pad
        y = y0 + 12
        p.text((x1, y), "LINHA DO TEMPO DO CLIPE", 13, MUTED, True)
        p.text((x1 + 200, y), "clique ou arraste para ir ao frame", 13, MUTED)

        ty1, ty2 = y + 24, y + 46
        self._timeline = (x1, ty1, x2, ty2, n)
        cell = (x2 - x1) / n
        for i in range(n):
            color = PRESENT if target.present[i] else ABSENT
            _rect(canvas, x1 + i * cell, ty1, x1 + (i + 1) * cell - (1 if cell > 4 else 0), ty2, color)

        if s.clip.center_frame in target.frame_ids:
            c = target.frame_ids.index(s.clip.center_frame)
            # Arremessos antigos não têm moment_marked, mas sempre tiveram o release marcado
            marked = s.clip.label == LABEL_SHOT or (s.clip.label == LABEL_REBOUND and s.clip.moment_marked)
            color = LABEL_STYLES[s.clip.label].color if marked else MUTED
            cx = int(x1 + (c + 0.5) * cell)
            cv2.line(canvas, (cx, ty1 - 4), (cx, ty2 + 4), _bgr(color), 2)
            p.text((cx, ty2 + 5), MOMENTS[s.clip.label][0] if marked else "centro", 12, color, True, "ma")

        # Rodapé: legenda, último rótulo e sessão.
        y = ty2 + 22
        _rect(canvas, x1, y + 3, x1 + 12, y + 15, PRESENT)
        p.text((x1 + 18, y), "alvo detectado", 13, MUTED)
        lx = x1 + 18 + p.width("alvo detectado", 13) + 16
        _rect(canvas, lx, y + 3, lx + 12, y + 15, ABSENT)
        p.text((lx + 18, y), "alvo ausente (troca de ID? considere U)", 13, MUTED)

        if s.last:
            p.text((self.width // 2 - 80, y), f"Último: {s.last}   (Z desfaz)", 13, TEXT)
        sess = s.session
        minutes = sess.elapsed / 60
        n_lab = sum(sess.counts.values())
        tired = sess.elapsed >= FATIGUE_S
        if tired:
            msg, color = f"{minutes:.0f} min de sessão: que tal uma pausa curta?", WARN
        else:
            rate = n_lab / minutes if minutes >= 1 else 0
            msg, color = f"Sessão {minutes:.0f} min   ·   {n_lab} rótulos   ·   {rate:.1f}/min", MUTED
        p.text((x2, y), msg, 13, color, tired, "ra")

    def _help(self, canvas: np.ndarray) -> None:
        p = self.paint
        _blend_rect(canvas, 0, 0, canvas.shape[1], canvas.shape[0], BG, 0.88)
        w, h = 900, 500
        x, y = (canvas.shape[1] - w) // 2, (canvas.shape[0] - h) // 2
        _rect(canvas, x, y, x + w, y + h, PANEL)
        _rect(canvas, x, y, x + w, y + h, BORDER, 1)
        p.text((x + 28, y + 22), "Como anotar", 24, TEXT, True)
        p.text((x + w - 28, y + 28), "H ou Esc fecha", 14, MUTED, False, "ra")
        col = y + 72
        p.text((x + 28, col), "A pergunta é sempre: ESTE jogador (cantos amarelos) tenta um arremesso?", 16, TEXT)
        col += 36
        for st in LABEL_STYLES.values():
            _rect(canvas, x + 28, col + 2, x + 34, col + 22, st.color)
            p.text((x + 46, col), f"{st.key}   {st.name}", 16, st.color, True)
            p.text((x + 260, col), st.hint, 15, MUTED)
            col += 32
        col += 10
        tips = [
            "Arremesso pede o release: o primeiro A pausa; ajuste com ← → até a bola sair da mão e confirme o tipo:",
            "     1 arremesso · 2 bandeja · 3 enterrada · L lance livre (ou A de novo para gravar sem tipo).",
            "Rebote (bola pega depois de arremesso que ERROU, air ball incluso) é E; pede o frame da posse (E 2x).",
            "Depois de uma CESTA não há rebote: pegar a bola embaixo da cesta para sair jogando é N.",
            "Se o alvo some na linha do tempo (faixa vermelha) no instante do lance, é U.",
            "Use − para câmera lenta nos lances rápidos e F para tirar o escurecimento da quadra.",
            "Jogador errado em destaque? T e clique no certo: ele ganha um clipe próprio, logo depois deste.",
            "Tudo é salvo a cada rótulo; Z desfaz quantas vezes precisar, mesmo depois do fim da fila.",
        ]
        p.text((x + 28, col), "Dicas", 16, TEXT, True)
        col += 30
        for tip in tips:
            p.text((x + 28, col), "•  " + tip, 14, MUTED)
            col += 26

    def end_screen(self, n: int, s: ViewState) -> np.ndarray:
        p = self.paint
        canvas = np.full((420, 900, 3), _bgr(BG), dtype=np.uint8)
        p.text((450, 70), "Fim da fila", 30, TEXT, True, "mm")
        p.text((450, 112), f"{n} clipes nesta fila  ·  {sum(s.session.counts.values())} rótulos nesta sessão",
               16, MUTED, False, "mm")
        x = 450 - 2 * 150 + 20
        for label, st in LABEL_STYLES.items():
            p.text((x + 55, 170), str(s.session.counts.get(label, 0)), 34, st.color, True, "mm")
            p.text((x + 55, 205), st.name, 14, MUTED, False, "mm")
            x += 150
        if s.last:
            p.text((450, 262), f"Último: {s.last}", 15, TEXT, False, "mm")
        p.text((450, 330), "Z desfaz o último   ·   B volta ao último clipe   ·   Q sai (tudo já está salvo)",
               16, TEXT, True, "mm")
        return p.flush(canvas)


# ----- teclado -----

_ARROWS = {2424832: "left", 2555904: "right", 65361: "left", 65363: "right", 63234: "left", 63235: "right"}
_ALIASES = {",": "left", ".": "right", "<": "left", ">": "right", "=": "+", "_": "-", "?": "h"}


def read_key(delay_ms: int) -> str:
    """Tecla normalizada ('a', 'left', 'space', 'esc', ...); '' se nada foi apertado."""
    k = cv2.waitKeyEx(delay_ms)
    if k == -1:
        return ""
    if k in _ARROWS:
        return _ARROWS[k]
    k &= 0xFF
    if k == 27:
        return "esc"
    if k == 32:
        return "space"
    if k in (10, 13):
        return "enter"
    ch = chr(k).lower()
    return _ALIASES.get(ch, ch)
