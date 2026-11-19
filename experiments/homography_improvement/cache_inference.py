"""Cache CPU inference once so geometry/tracking variants see identical detections."""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).parent))
import weights  # noqa: E402
OUT = ROOT / "outputs/issue-20/improved"
SCENES = {
    "indoor": ("videos/jogos_lpb/Jogo11_teste_5m30_1min.mp4", (640, 360)),
    "outdoor": ("videos/outdoor/top/IMG_0115.MOV", (1280, 720)),
}


def frames(scene, limit=300):
    path, size = SCENES[scene]
    cap = cv2.VideoCapture(str(ROOT / path))
    if not cap.isOpened():
        raise RuntimeError(path)
    try:
        for i in range(limit):
            ok, frame = cap.read()
            if not ok:
                break
            yield i, cv2.resize(frame, size)
    finally:
        cap.release()


def prepare(scene):
    dest = OUT / scene
    for folder in ["images", "cache", "videos", "metrics", "config", "logs"]:
        (dest / folder).mkdir(parents=True, exist_ok=True)
    samples = []
    for i, frame in frames(scene):
        if i in [0, 30, 90, 180, 270]:
            cv2.imwrite(str(dest / f"images/frame_{i:03d}.png"), frame)
        if i % 15 == 0:
            samples.append(frame)
    cv2.imwrite(str(dest / "images/median.png"), np.median(samples, axis=0).astype(np.uint8))


def detect(scene):
    import torch
    torch.set_num_threads(2)
    from src.detectors.players.rfdetr_detector import RFDETRDetector
    detector = RFDETRDetector(
        weights_path=str(weights.detector_path()),
        confidence=0.25,
        optimize_inference=False,
    )
    names = detector.class_names
    entries = names.items() if isinstance(names, dict) else enumerate(names)
    player_ids = {int(k) for k, v in entries if str(v).lower() == "player"}
    dest = OUT / scene / "cache/detections.jsonl"
    if dest.exists():
        raise FileExistsError(f"Preserving cache: {dest}")
    with dest.open("x") as fh:
        for i, frame in frames(scene):
            detections = [d for d in detector.detect(frame) if int(d[5]) in player_ids]
            fh.write(json.dumps({"frame": i, "detections": detections}) + "\n")
            fh.flush()
            if (i + 1) % 30 == 0:
                print(scene, i + 1, "detections", len(detections), flush=True)


def pose(scene):
    import torch
    torch.set_num_threads(2)
    from src.pose.pose_estimator import PoseEstimator
    from devices import torch_device
    estimator = PoseEstimator(weights_path=str(weights.pose_path()),
                              image_size=256, keypoint_conf_threshold=0.4, device=torch_device("pose"))
    rows = [json.loads(line) for line in (OUT / scene / "cache/detections.jsonl").read_text().splitlines()]
    dest = OUT / scene / "cache/pose.jsonl"
    if dest.exists():
        raise FileExistsError(f"Preserving cache: {dest}")
    with dest.open("x") as fh:
        for (i, frame), row in zip(frames(scene), rows):
            crops, origins, boxes, indexes = [], [], [], []
            for j, det in enumerate(row["detections"]):
                x1, y1, x2, y2 = det[:4]
                w, h = x2 - x1, y2 - y1
                a, b = max(0, int(x1 - w * .12)), max(0, int(y1 - h * .08))
                c, d = min(frame.shape[1], int(x2 + w * .12)), min(frame.shape[0], int(y2 + h * .08))
                if c <= a or d <= b:
                    continue
                crops.append(frame[b:d, a:c]); origins.append((a, b)); boxes.append(np.array(det[:4])); indexes.append(j)
            poses = estimator.estimate_on_crops(crops, origins, boxes)
            items = [None] * len(row["detections"])
            for j, p in zip(indexes, poses):
                if p is not None:
                    items[j] = [[float(v) if np.isfinite(v) else None for v in k] for k in p]
            fh.write(json.dumps({"frame": i, "poses": items}) + "\n"); fh.flush()
            if (i + 1) % 30 == 0:
                print(scene, i + 1, "pose", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["prepare", "detect", "pose"])
    parser.add_argument("scene", choices=list(SCENES))
    args = parser.parse_args()
    globals()[args.stage](args.scene)
