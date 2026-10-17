"""Cache em disco das observações de um jogo: box + classe + track + pose.

Detectar, trackear e estimar pose é a etapa cara. O cache é gerado uma vez
por vídeo (scripts/extract_shot_tracks.py); mineração de candidatos, treino
e avaliação só fazem replay dele (ver replay.py).
"""

import json
import numpy as np

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

from ...core.frame_data import FrameData
from ...core.pipeline_step import PipelineStep

NUM_KEYPOINTS = 17


@dataclass
class GameTracks:
    """Observações de um jogo, uma linha por detecção (todas as classes)."""
    game_id: str
    video_path: str
    fps: float
    frame_size: Tuple[int, int]   # (altura, largura) em px
    frame_ids: np.ndarray         # (N,) int32
    track_ids: np.ndarray         # (N,) int32, -1 sem track
    boxes: np.ndarray             # (N, 4) float32, xyxy em px
    confidences: np.ndarray       # (N,) float32
    class_ids: np.ndarray         # (N,) int16
    keypoints: np.ndarray         # (N, 17, 3) float32 [x, y, conf]; NaN sem pose

    def __len__(self) -> int:
        return len(self.frame_ids)

    def save(self, path: Union[str, Path]) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        meta = {
            "game_id": self.game_id,
            "video_path": self.video_path,
            "fps": self.fps,
            "frame_size": list(self.frame_size),
        }
        np.savez_compressed(
            path,
            meta=np.array(json.dumps(meta)),
            frame_ids=self.frame_ids,
            track_ids=self.track_ids,
            boxes=self.boxes,
            confidences=self.confidences,
            class_ids=self.class_ids,
            keypoints=self.keypoints,
        )

    @classmethod
    def load(cls, path: Union[str, Path]) -> "GameTracks":
        with np.load(Path(path), allow_pickle=False) as data:
            meta = json.loads(str(data["meta"]))
            return cls(
                game_id=meta["game_id"],
                video_path=meta["video_path"].replace("\\", "/"),   # caches gravados no Windows
                fps=float(meta["fps"]),
                frame_size=tuple(meta["frame_size"]),
                frame_ids=data["frame_ids"],
                track_ids=data["track_ids"],
                boxes=data["boxes"],
                confidences=data["confidences"],
                class_ids=data["class_ids"],
                keypoints=data["keypoints"],
            )

    def indices_by_frame(self) -> Dict[int, np.ndarray]:
        """frame_id -> índices das detecções daquele frame (ordem original)."""
        order = np.argsort(self.frame_ids, kind="stable")
        frames, starts = np.unique(self.frame_ids[order], return_index=True)
        groups = np.split(order, starts[1:])
        return {int(frame): group for frame, group in zip(frames, groups)}


class TrackRecorderStep(PipelineStep):
    """Grava detecções trackeadas e poses de cada frame para montar o GameTracks.

    Deve rodar depois do ShootingDetectionStep (que preenche data.poses).
    Para o cache servir a qualquer limiar de altura mínima no replay, rode o
    ShootingDetectionStep com min_crop_height_px=0 na extração.
    """

    def __init__(self, game_id: str, video_path: str, fps: float):
        self.game_id = game_id
        self.video_path = video_path
        self.fps = fps
        self.frame_size: Optional[Tuple[int, int]] = None
        self._rows: List[Tuple[int, List[float], Optional[np.ndarray]]] = []

    def process(self, data: FrameData) -> FrameData:
        self.frame_size = tuple(data.image.shape[:2])
        for idx, det in enumerate(data.detections):
            pose = data.poses[idx] if idx < len(data.poses) else None
            self._rows.append((data.frame_id, list(det), pose))
        return data

    def build(self) -> GameTracks:
        n = len(self._rows)
        keypoints = np.full((n, NUM_KEYPOINTS, 3), np.nan, dtype=np.float32)
        for i, (_, _, pose) in enumerate(self._rows):
            if pose is not None:
                keypoints[i] = pose
        dets = [det for _, det, _ in self._rows]
        return GameTracks(
            game_id=self.game_id,
            video_path=self.video_path,
            fps=self.fps,
            frame_size=self.frame_size or (0, 0),
            frame_ids=np.array([frame for frame, _, _ in self._rows], dtype=np.int32),
            track_ids=np.array([int(d[6]) if len(d) > 6 else -1 for d in dets], dtype=np.int32),
            boxes=np.array([d[:4] for d in dets], dtype=np.float32).reshape(n, 4),
            confidences=np.array([d[4] for d in dets], dtype=np.float32),
            class_ids=np.array([int(d[5]) for d in dets], dtype=np.int16),
            keypoints=keypoints,
        )


class CachedPoseEstimator:
    """Substitui o PoseEstimator no replay: devolve a pose gravada de cada box.

    Mesma interface de estimate_on_crops; o replay chama set_frame antes de
    cada frame. O box original (inner_boxes) identifica o jogador.
    """

    def __init__(self):
        self._pose_by_box: Dict[Tuple[float, ...], Optional[np.ndarray]] = {}

    def set_frame(self, boxes: np.ndarray, keypoints: np.ndarray) -> None:
        self._pose_by_box = {
            self._key(box): (None if np.isnan(kpts[:, :2]).all() else kpts)
            for box, kpts in zip(boxes, keypoints)
        }

    def estimate_on_crops(self, crops, origins, inner_boxes=None) -> List[Optional[np.ndarray]]:
        if inner_boxes is None:
            raise ValueError("CachedPoseEstimator precisa dos inner_boxes para achar a pose.")
        return [self._pose_by_box.get(self._key(box)) for box in inner_boxes]

    @staticmethod
    def _key(box) -> Tuple[float, ...]:
        return tuple(np.round(np.asarray(box, dtype=np.float32), 2).tolist())
