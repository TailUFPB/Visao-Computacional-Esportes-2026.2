"""Valida uma homografia fixa marcada no prepare_homography_points.py,
projetando os jogadores detectados na meia quadra tática."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from src.detectors.players.classes import PLAYER_CLASS_IDS
from src.detectors.players.rfdetr_detector import RFDETRDetector


def load_homography(points_path: str, ransac_thresh: float = 5.0) -> np.ndarray:
    with open(points_path, encoding="utf-8") as f:
        data = json.load(f)
    src = np.float32([[p["x"], p["y"]] for p in data["pontos_original"]])
    dst = np.float32([[p["x"], p["y"]] for p in data["pontos_target"]])
    H, mask = cv2.findHomography(src, dst, cv2.RANSAC, ransac_thresh)
    projected = cv2.perspectiveTransform(src[:, None], H)[:, 0]
    error = np.linalg.norm(projected - dst, axis=1)
    print(f"Inliers: {int(mask.sum())}/{len(src)} | erro medio: {error.mean():.2f}px | pior: {error.max():.2f}px")
    for point_id, (err, inlier) in enumerate(zip(error, mask.ravel()), start=1):
        print(f"  ponto {point_id:2d}: erro {err:6.2f}px{'' if inlier else '  <-- descartado pelo RANSAC'}")

    # Determinante negativo = reflexão: os lados da quadra foram trocados na marcação
    determinant = float(np.linalg.det(H[:2, :2]))
    if determinant < 0:
        print(f"[AVISO] Homografia ESPELHADA (det={determinant:.3f}). Esquerda e direita da quadra"
              " estao trocadas — confira se a ordem dos pontos no template bate com a do video.")
    else:
        print(f"Determinante da parte afim: {determinant:.3f} (positivo, sem espelhamento)")
    return H


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--video", required=True)
    p.add_argument("--points", required=True)
    p.add_argument("--court", default="assets/court_3x3_template.png")
    p.add_argument("--weights", default="models/detector/rfdetr-m-basketball.pth")
    p.add_argument("--max-frames", type=int, default=60)
    p.add_argument("--ransac-thresh", type=float, default=5.0,
                   help="Limiar do RANSAC em px do template (30px = 1m). Videos 640x360 pedem mais folga.")
    p.add_argument("--output", default="outputs/homografia/validacao.mp4")
    args = p.parse_args()

    H = load_homography(args.points, args.ransac_thresh)
    court = cv2.imread(args.court)
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise SystemExit(f"[ERRO] Nao foi possivel abrir o video: {args.video}\n"
                         "       --video espera o video (.mp4), nao o frame de referencia (.png).")
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or not np.isfinite(fps) or fps <= 0:
        print(f"[AVISO] FPS invalido lido do video ({fps}); usando 30.")
        fps = 30.0
    detector = RFDETRDetector(weights_path=args.weights, confidence=0.4, frame_rate=int(fps))
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    writer = None

    for _ in range(args.max_frames):
        ok, frame = cap.read()
        if not ok:
            break
        h, w = frame.shape[:2]
        detections = detector.detect(frame)  # antes de desenhar, para não atrapalhar o detector

        # Linhas do template projetadas de volta no frame (devem cair sobre as linhas pintadas)
        court_on_frame = cv2.warpPerspective(court, np.linalg.inv(H), (w, h))
        lines = court_on_frame.max(axis=2) > 128
        frame[lines] = (0, 255, 255)

        tactical = court.copy()
        for det in detections:
            x1, y1, x2, y2, _, class_id = det[:6]
            if int(class_id) not in PLAYER_CLASS_IDS:
                continue
            foot = np.float32([[[(x1 + x2) / 2, y2]]])  # ponto de contato com o chão
            cx, cy = cv2.perspectiveTransform(foot, H)[0, 0]
            cv2.circle(frame, (int((x1 + x2) / 2), int(y2)), 5, (0, 0, 255), -1)
            cv2.circle(tactical, (int(cx), int(cy)), 6, (0, 0, 255), -1)

        scale = h / tactical.shape[0]
        tactical = cv2.resize(tactical, (int(tactical.shape[1] * scale), h))
        panel = np.hstack([frame, tactical])
        if writer is None:
            writer = cv2.VideoWriter(args.output, cv2.VideoWriter_fourcc(*"mp4v"), fps, panel.shape[1::-1])
        writer.write(panel)

    cap.release()
    if writer is not None:
        writer.release()
    print(f"Video salvo em {args.output}")


if __name__ == "__main__":
    main()
