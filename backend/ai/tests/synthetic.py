"""Poses COCO-17 sintéticas para testar o pipeline de arremesso sem vídeo."""

import numpy as np

from typing import List, Sequence, Tuple

from src.actions.shot_dataset.tracks import GameTracks
from src.core.coco_skeleton import (
    NOSE, L_SHOULDER, R_SHOULDER, L_ELBOW, R_ELBOW, L_WRIST, R_WRIST,
    L_HIP, R_HIP, L_KNEE, R_KNEE, L_ANKLE, R_ANKLE,
)
from src.detectors.players.classes import PLAYER, PLAYER_JUMP_SHOT

# Braço de arremesso (direito), relativo ao ombro: (cotovelo, punho)
ARM_LOW = ((5.0, 30.0), (10.0, 60.0))         # braço abaixado (drible)
ARM_SET = ((15.0, 0.0), (15.0, -30.0))        # set point: cotovelo ~90°
ARM_RELEASE = ((0.0, -30.0), (0.0, -60.0))    # release: cotovelo estendido acima da cabeça
ARM_CONTEST = ((3.0, -30.0), (6.0, -58.0))    # defensor com braço esticado para cima, parado


def make_pose(cx: float, arm, knee_flex: float = 0.0, lift: float = 0.0,
              base_y: float = 100.0, scale: float = 1.0) -> np.ndarray:
    """Pose (17, 3) [x, y, conf] com o braço direito na configuração `arm`."""
    kpts = np.zeros((17, 3), dtype=np.float32)
    y0 = base_y - lift

    def put(idx, x, y):
        kpts[idx] = (cx + x * scale, y0 + y * scale, 0.9)

    put(NOSE, 0, -20)
    put(L_SHOULDER, -10, 0)
    put(R_SHOULDER, 10, 0)
    (ex, ey), (wx, wy) = arm
    put(R_ELBOW, 10 + ex, ey)
    put(R_WRIST, 10 + wx, wy)
    put(L_ELBOW, -15, 30)
    put(L_WRIST, -20, 60)
    put(L_HIP, -8, 60)
    put(R_HIP, 8, 60)
    put(L_KNEE, -8 + knee_flex, 100)
    put(R_KNEE, 8 + knee_flex, 100)
    put(L_ANKLE, -8, 140)
    put(R_ANKLE, 8, 140)
    return kpts


def _lerp_arm(a, b, t: float):
    return tuple(tuple(pa + (pb - pa) * t for pa, pb in zip(ja, jb)) for ja, jb in zip(a, b))


def idle_sequence(n: int, cx: float = 300.0, rng=None, **kw) -> List[np.ndarray]:
    rng = rng or np.random.default_rng(0)
    return [make_pose(cx + rng.normal(0, 1), ARM_LOW, **kw) for _ in range(n)]


def shot_sequence(cx: float = 300.0, **kw) -> List[np.ndarray]:
    """~1 s: braço baixo -> set point (joelho flexiona) -> release com salto."""
    poses = []
    for i in range(10):
        poses.append(make_pose(cx, _lerp_arm(ARM_LOW, ARM_SET, i / 9), knee_flex=2.0 * i, **kw))
    for i in range(12):
        t = i / 11
        poses.append(make_pose(cx, _lerp_arm(ARM_SET, ARM_RELEASE, t),
                               knee_flex=18.0 * (1 - t), lift=12.0 * np.sin(np.pi * t), **kw))
    for _ in range(8):
        poses.append(make_pose(cx, ARM_RELEASE, **kw))
    return poses


def contest_sequence(n: int = 30, cx: float = 300.0, **kw) -> List[np.ndarray]:
    """Braço esticado para cima o tempo todo, sem set point nem salto."""
    return [make_pose(cx, ARM_CONTEST, **kw) for _ in range(n)]


def box_from_pose(kpts: np.ndarray, pad: float = 10.0) -> np.ndarray:
    xs, ys = kpts[:, 0], kpts[:, 1]
    return np.array([xs.min() - pad, ys.min() - pad, xs.max() + pad, ys.max() + pad], dtype=np.float32)


def make_game_tracks(
    game_id: str,
    track_poses: Sequence[Tuple[int, int, Sequence[np.ndarray]]],
    prior_frames: Sequence[Tuple[int, int]] = (),
    fps: float = 30.0,
) -> GameTracks:
    """GameTracks a partir de [(track_id, primeiro_frame, poses)].

    prior_frames: (track_id, frame) marcados com a classe player-jump-shot.
    """
    prior = set(prior_frames)
    rows = []
    for track_id, start, poses in track_poses:
        for offset, kpts in enumerate(poses):
            frame = start + offset
            cls = PLAYER_JUMP_SHOT if (track_id, frame) in prior else PLAYER
            rows.append((frame, track_id, box_from_pose(kpts), cls, kpts))
    rows.sort(key=lambda r: (r[0], r[1]))
    return GameTracks(
        game_id=game_id,
        video_path=f"{game_id}.mp4",
        fps=fps,
        frame_size=(720, 1280),
        frame_ids=np.array([r[0] for r in rows], dtype=np.int32),
        track_ids=np.array([r[1] for r in rows], dtype=np.int32),
        boxes=np.stack([r[2] for r in rows]).astype(np.float32),
        confidences=np.full(len(rows), 0.9, dtype=np.float32),
        class_ids=np.array([r[3] for r in rows], dtype=np.int16),
        keypoints=np.stack([r[4] for r in rows]).astype(np.float32),
    )
