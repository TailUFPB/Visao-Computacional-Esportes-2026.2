"""Vídeo em ritmo real: câmera, URL ou arquivo lido na velocidade do relógio.

Uma thread lê sem parar e guarda só o frame mais recente. Se o processamento
atrasa, os frames velhos são descartados: o mapa tático fica sempre no presente.
"""

import shutil
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

import cv2
import numpy as np


@dataclass
class LiveFrame:
    image: np.ndarray
    frame_id: int      # índice na fonte (pula quando há descarte)
    timestamp: float   # segundos desde o início da leitura


def resolve_source(source: str) -> Union[str, int]:
    """Índice de câmera, arquivo ou URL. Páginas (YouTube etc.) são resolvidas pelo yt-dlp."""
    if source.isdigit():
        return int(source)
    if not source.startswith(("http://", "https://")) or source.split("?")[0].endswith((".m3u8", ".mp4", ".mpd")):
        return source
    tool = shutil.which("yt-dlp")
    cmd = [tool] if tool else ([shutil.which("uvx"), "yt-dlp@latest"] if shutil.which("uvx") else None)
    if cmd is None:
        raise RuntimeError("yt-dlp não encontrado: instale-o ou passe a URL direta do vídeo (.m3u8)")
    out = subprocess.run([*cmd, "-q", "--no-warnings", "-f", "b[height<=720]/bv*[height<=720]/b", "-g", "--", source],
                         capture_output=True, text=True, timeout=90)
    url = out.stdout.strip().splitlines()
    if out.returncode or not url:
        raise RuntimeError(f"não foi possível abrir {source}: {out.stderr.strip()[-200:]}")
    return url[0]


class LiveSource:
    def __init__(self, source: str, realtime_file: bool = True, start_s: float = 0.0):
        resolved = resolve_source(source)
        self.is_file = isinstance(resolved, str) and Path(resolved).is_file()
        self.cap = cv2.VideoCapture(resolved)
        if not self.cap.isOpened():
            raise ValueError(f"não foi possível abrir a fonte de vídeo: {source}")
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        if not 1.0 <= self.fps <= 240.0:
            self.fps = 30.0
        if start_s and self.is_file:
            self.cap.set(cv2.CAP_PROP_POS_MSEC, start_s * 1000)
        self.size = (int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        self.pace = self.is_file and realtime_file
        self.read_count = self.dropped = 0
        self._latest: Optional[LiveFrame] = None
        self._cond, self._stop, self._ended = threading.Condition(), False, False
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def start(self) -> "LiveSource":
        self._t0 = time.monotonic()
        self._thread.start()
        return self

    def _loop(self) -> None:
        i = 0
        while not self._stop:
            ok, image = self.cap.read()
            if not ok:
                break
            if self.pace:
                wait = self._t0 + i / self.fps - time.monotonic()
                if wait > 0:
                    time.sleep(wait)
            frame = LiveFrame(image, i, time.monotonic() - self._t0)
            with self._cond:
                if self._latest is not None:
                    self.dropped += 1
                self._latest = frame
                self.read_count += 1
                self._cond.notify()
            i += 1
        with self._cond:
            self._ended = True
            self._cond.notify()

    def read(self, timeout: float = 10.0) -> Optional[LiveFrame]:
        """O frame mais novo ainda não entregue; None no fim da fonte."""
        with self._cond:
            end = time.monotonic() + timeout
            while self._latest is None and not self._ended:
                left = end - time.monotonic()
                if left <= 0:
                    return None
                self._cond.wait(left)
            frame, self._latest = self._latest, None
            return frame

    def age(self, frame: LiveFrame) -> float:
        """Atraso, em segundos, entre a captura do frame e agora."""
        return time.monotonic() - self._t0 - frame.timestamp

    def close(self) -> None:
        self._stop = True
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self.cap.release()
