"""Cache de bola e aro com limiar baixo, só nas janelas depois do release (ball/<game_id>.npz).

O cache de tracks (tracks.py) roda o RF-DETR com conf 0.5: a bola aparece
em ~9% dos frames no 360p, e ball-in-basket e rim quase nunca. Para o
resultado do arremesso basta a janela release → release + 3 s, então este
cache roda o detector de novo só nesses frames, com limiar baixo, e guarda
só ball, ball-in-basket e rim. É separado do cache de tracks para não
invalidar os caches de jogador. Gerado por scripts/extract_ball_windows.py.
"""

import json
import numpy as np

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Set, Union

from ...detectors.players.classes import BALL, BALL_IN_BASKET, RIM
from .clips import LABEL_SHOT, Clip

BALL_CLASS_IDS = (BALL, BALL_IN_BASKET, RIM)
WINDOW_PRE_S = 0.3      # contexto antes do release
WINDOW_POST_S = 3.0     # a bola chega ao aro ~1 s depois do release (p90 1,4 s)


@dataclass
class BallDetections:
    """Detecções de bola/aro de um jogo, uma linha por detecção, nos frames cobertos."""
    game_id: str
    conf_threshold: float
    weights: str
    covered_frames: np.ndarray   # (F,) int32: frames já processados (com ou sem detecção)
    frame_ids: np.ndarray        # (N,) int32
    boxes: np.ndarray            # (N, 4) float32 xyxy px
    confidences: np.ndarray      # (N,) float32
    class_ids: np.ndarray        # (N,) int16

    @classmethod
    def empty(cls, game_id: str, conf_threshold: float, weights: str) -> "BallDetections":
        return cls(game_id, conf_threshold, weights, np.zeros(0, np.int32), np.zeros(0, np.int32),
                   np.zeros((0, 4), np.float32), np.zeros(0, np.float32), np.zeros(0, np.int16))

    def extend(self, frame_ids: Iterable[int], detections: List[list]) -> None:
        """Acrescenta frames processados e as detecções [x1,y1,x2,y2,conf,cls,frame] deles."""
        dets = [d for d in detections if int(d[5]) in BALL_CLASS_IDS]
        self.covered_frames = np.union1d(self.covered_frames, np.asarray(list(frame_ids), np.int32))
        if dets:
            arr = np.asarray(dets, np.float64)
            self.frame_ids = np.concatenate([self.frame_ids, arr[:, 6].astype(np.int32)])
            self.boxes = np.concatenate([self.boxes, arr[:, :4].astype(np.float32)])
            self.confidences = np.concatenate([self.confidences, arr[:, 4].astype(np.float32)])
            self.class_ids = np.concatenate([self.class_ids, arr[:, 5].astype(np.int16)])

    def in_window(self, start: int, end: int) -> np.ndarray:
        """Índices das detecções com start <= frame <= end."""
        return np.flatnonzero((self.frame_ids >= start) & (self.frame_ids <= end))

    def save(self, path: Union[str, Path]) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        meta = {"game_id": self.game_id, "conf_threshold": self.conf_threshold, "weights": self.weights}
        np.savez_compressed(
            path, meta=np.array(json.dumps(meta)), covered_frames=self.covered_frames,
            frame_ids=self.frame_ids, boxes=self.boxes, confidences=self.confidences, class_ids=self.class_ids,
        )

    @classmethod
    def load(cls, path: Union[str, Path]) -> "BallDetections":
        with np.load(Path(path), allow_pickle=False) as data:
            meta = json.loads(str(data["meta"]))
            return cls(meta["game_id"], float(meta["conf_threshold"]), meta["weights"],
                       data["covered_frames"], data["frame_ids"], data["boxes"],
                       data["confidences"], data["class_ids"])


def shot_window(clip: Clip, fps: float) -> range:
    """Frames da janela de resultado de um arremesso: release - 0,3 s até release + 3 s."""
    return range(max(0, clip.center_frame - int(round(WINDOW_PRE_S * fps))),
                 clip.center_frame + int(round(WINDOW_POST_S * fps)) + 1)


def frames_to_cover(clips: Iterable[Clip], game_id: str, fps: float) -> Set[int]:
    """Frames das janelas de todos os arremessos (label=shot) do jogo."""
    frames: Set[int] = set()
    for clip in clips:
        if clip.game_id == game_id and clip.label == LABEL_SHOT:
            frames.update(shot_window(clip, fps))
    return frames


def detect_frames(detector, video_path: Union[str, Path], frames: Iterable[int], cache: BallDetections) -> int:
    """Roda o detector nos frames pedidos (ainda não cobertos) e acrescenta ao cache. Devolve quantos rodou.

    Frames além do fim do vídeo são ignorados. Trechos contínuos são lidos
    com um seek só.
    """
    import cv2

    todo = sorted(set(frames) - set(cache.covered_frames.tolist()))
    if not todo:
        return 0
    cap = cv2.VideoCapture(str(video_path))
    n_video = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    done: List[int] = []
    dets: List[list] = []
    expected = None
    for frame_id in (f for f in todo if f < n_video):
        if frame_id != expected:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_id)
        ok, image = cap.read()
        if not ok:
            expected = None
            continue
        dets.extend(d + [frame_id] for d in detector.detect(image))
        done.append(frame_id)
        expected = frame_id + 1
    cap.release()
    cache.extend(done, dets)
    return len(done)
