"""Painel da homografia automática: linhas sobre o vídeo, estado, nota e motivo da última troca."""

from collections import deque

import cv2
import numpy as np
from court_homography.auto import court
from PIL import Image, ImageDraw, ImageFont

from ..core.frame_data import FrameData
from ..core.pipeline_step import PipelineStep

COLORS = {"TRAVADA": (94, 197, 34), "AJUSTANDO": (21, 204, 250), "PROCURANDO": (250, 165, 96),
          "SUSPEITA": (22, 115, 249), "INDISPONIVEL": (68, 68, 239)}  # BGR
NAMES = {"INDISPONIVEL": "INDISPONÍVEL"}
INK, MUTED, PANEL = (245, 245, 245), (175, 182, 190), (24, 20, 16)
FONTS = ("/System/Library/Fonts/Supplemental/Arial.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
         "C:/Windows/Fonts/arial.ttf", "DejaVuSans.ttf")


def _font(size: int):
    for path in FONTS:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default()


class HomographyPanelStep(PipelineStep):
    """Desenha depois do DrawStep. A cor é a do estado; o nome do estado vem escrito junto.

    O canto é escolhido para não cobrir o aro (o minimapa já ocupa o superior esquerdo).
    """

    def __init__(self, draw_lines: bool = True, position: str = "auto"):
        self.draw_lines, self.position = draw_lines, position
        self.corner, self.corner_segment = "top-right", -1
        self.history: deque = deque(maxlen=90)  # uma amostra a cada 0,5 s = 45 s
        self.next_sample = -1.0
        self.last_change = ""
        self._fonts: dict[int, object] = {}

    def process(self, data: FrameData) -> FrameData:
        info = getattr(data, "homography_info", None)
        if info is None:
            return data
        if info.event:
            self.last_change = info.event
        t = getattr(data, "timestamp", None)
        t = t if t is not None else getattr(data, "frame_id", 0) / (getattr(data, "fps", 0) or 30.0)
        if t >= self.next_sample:
            self.history.append(info.score if info.score is not None and info.camera is not None else None)
            self.next_sample = t + 0.5
        self._choose_corner(data.image, info)
        color = COLORS.get(info.state, MUTED)
        if self.draw_lines and info.camera is not None:
            self._lines(data.image, info.camera, color)
        self._panel(data.image, info, color)
        return data

    def _box(self, image, corner):
        u = max(0.6, image.shape[1] / 1280)
        w, h, m = int(330 * u), int(118 * u), int(14 * u)
        return (image.shape[1] - w - m if "right" in corner else m, m if "top" in corner else image.shape[0] - h - m, w, h, u)

    def _choose_corner(self, image, info) -> None:
        if self.position != "auto":
            self.corner = self.position
            return
        if info.camera is None or info.segment == self.corner_segment:
            return  # o painel não muda de lugar no meio de um plano
        self.corner_segment = info.segment
        uv, px = info.camera.rim()
        s, keep = image.shape[1] / info.camera.size[0], 1.2 * px * image.shape[1] / info.camera.size[0]
        for corner in ("top-right", "bottom-right", "bottom-left"):
            x0, y0, w, h, _ = self._box(image, corner)
            dx = max(x0 - uv[0] * s, 0, uv[0] * s - x0 - w)
            dy = max(y0 - uv[1] * s, 0, uv[1] * s - y0 - h)
            if not np.isfinite(uv).all() or np.hypot(dx, dy) > keep:
                self.corner = corner
                return

    @staticmethod
    def _lines(image, camera, color):
        s = image.shape[1] / camera.size[0]
        thick = max(1, int(round(image.shape[1] / 900)))
        for pts, _, _ in court.ELEMENTS.values():
            uv = camera.project(np.c_[pts, np.zeros(len(pts))]) * s
            ok = np.isfinite(uv).all(1) & (np.abs(uv) < 1e4).all(1)
            run = []
            for p, good in zip(uv, ok):
                if good:
                    run.append(p)
                elif len(run) > 1:
                    cv2.polylines(image, [np.int32(run)], False, color, thick, cv2.LINE_AA)
                    run = []
            if len(run) > 1:
                cv2.polylines(image, [np.int32(run)], False, color, thick, cv2.LINE_AA)
        uv, px = camera.rim()
        if np.isfinite(uv).all() and 0 < px < 2000:
            c = tuple(int(v) for v in np.clip(uv * s, -2000, 10000))
            cv2.ellipse(image, c, (max(4, int(.225 * px * s)), max(2, int(.08 * px * s))), 0, 0, 360, color, thick, cv2.LINE_AA)

    def _text(self, draw, xy, text, size, fill):
        font = self._fonts.setdefault(size, _font(size))
        draw.text(xy, text, font=font, fill=tuple(reversed(fill)))
        return draw.textlength(text, font=font)

    def _fit(self, draw, text, size, width):
        font = self._fonts.setdefault(size, _font(size))
        while text and draw.textlength(text, font=font) > width:
            text = text[:-2].rstrip() + "…" if len(text) > 2 else ""
        return text

    def _panel(self, image, info, color):
        x0, y0, w, h, u = self._box(image, self.corner)
        if x0 < 0 or y0 + h > image.shape[0]:
            return
        roi = image[y0:y0 + h, x0:x0 + w]
        roi[:] = (roi * 0.12 + np.array(PANEL) * 0.88).astype(np.uint8)
        cv2.rectangle(image, (x0, y0), (x0 + w - 1, y0 + h - 1), color, max(1, int(1.5 * u)))
        pad = int(12 * u)
        pil = Image.fromarray(cv2.cvtColor(image[y0:y0 + h, x0:x0 + w], cv2.COLOR_BGR2RGB))
        d = ImageDraw.Draw(pil)
        cv_y = int(9 * u)
        self._text(d, (pad, cv_y), NAMES.get(info.state, info.state), int(17 * u), color)
        right = f"v{info.version}" if info.version else "sem homografia"
        font = self._fonts.setdefault(int(13 * u), _font(int(13 * u)))
        d.text((w - pad - d.textlength(right, font=font), cv_y + int(3 * u)), right, font=font, fill=tuple(reversed(MUTED)))
        in_use = info.camera is not None
        nota = f"nota {info.score:.2f}" if info.score is not None and in_use else "não emite metros"
        rim = f"   aro a {info.rim_error_m:.2f} m" if info.rim_error_m is not None and in_use else ""
        age = f"   conferida há {info.age_s:.0f} s" if in_use and np.isfinite(info.age_s) else ""
        self._text(d, (pad, int(36 * u)), self._fit(d, nota + rim + age, int(13 * u), w - 2 * pad), int(13 * u), INK)
        self._text(d, (pad, int(58 * u)), self._fit(d, info.reason, int(13 * u), w - 2 * pad), int(13 * u), MUTED)
        # histórico da nota: buraco = sem homografia
        gx, gy, gw, gh = pad, int(82 * u), w - 2 * pad, int(26 * u)
        step = gw / max(1, self.history.maxlen - 1)
        prev = None
        for i, v in enumerate(self.history):
            if v is None:
                prev = None
                continue
            p = (gx + i * step, gy + gh - gh * float(np.clip(v / 1.2, 0, 1)))
            if prev is not None:
                d.line([prev, p], fill=tuple(reversed(color)), width=max(1, int(1.6 * u)))
            prev = p
        d.line([(gx, gy + gh), (gx + gw, gy + gh)], fill=(70, 74, 80), width=1)
        image[y0:y0 + h, x0:x0 + w] = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
