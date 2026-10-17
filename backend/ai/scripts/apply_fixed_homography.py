"""Projeta os jogadores na quadra tática usando uma homografia fixa.

Alternativa ao HomographyStep para o 3x3: o modelo de keypoints de quadra
(treinado no 5x5) não detecta pontos na meia quadra, então a homografia é
calculada uma vez a partir dos pontos marcados manualmente com
scripts/prepare_homography_points.py. Funciona para câmera fixa.

Saída (em outputs/homography/ por padrão):
  - <video>_fixed.mp4: frame com as linhas do template reprojetadas (magenta)
    e as bboxes, lado a lado com a quadra tática e os jogadores projetados
    (verde = dentro da área marcada, vermelho = fora)
  - <video>_overlay.png: primeiro frame com a reprojeção das linhas, para
    conferir a calibração e colar no relatório

Uso:
    uv run python scripts/apply_fixed_homography.py \\
        --points assets/homography_points/joao/lpb.json \\
        --video videos/Jogo5_DREHER_TEAM_vs_ARENA_CASTELO.mp4 --max-frames 300

    # template salvo em outro caminho / outra máquina:
    uv run python scripts/apply_fixed_homography.py --points pts.json \\
        --video videos/IMG_0115.MOV --court-image assets/half_court_3x3.png
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Optional

# scripts/ esta fora do PYTHONPATH default — adiciona a raiz do projeto.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np

from src.detectors.players.classes import PLAYER_CLASS_IDS
from src.homography.fixed_homography import (
    FixedHomography,
    PointPairs,
    compute_fixed_homography,
    court_region,
    foot_points,
    load_point_pairs,
    points_inside_region,
    project_points,
)

COLOR_INSIDE = (0, 200, 0)
COLOR_OUTSIDE = (0, 0, 220)
COLOR_COURT_LINES = (255, 0, 255)
COLOR_MARKED_POINTS = (0, 255, 255)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--points", type=Path, required=True, help="JSON salvo por prepare_homography_points.py")
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument(
        "--court-image",
        type=Path,
        default=None,
        help="Template da quadra usado na marcação. Default: 'imagem_target' do JSON.",
    )
    parser.add_argument("--output", type=Path, default=None, help="Default: outputs/homography/<video>_fixed.mp4")
    parser.add_argument("--detector-weights", default="models/detector/rfdetr-m-basketball.pth")
    parser.add_argument("--confidence", type=float, default=0.4)
    parser.add_argument("--start-frame", type=int, default=0, help="Frame inicial do trecho")
    parser.add_argument("--max-frames", type=int, default=300, help="0 = até o fim do vídeo")
    parser.add_argument("--ransac-thresh", type=float, default=5.0)
    parser.add_argument("--no-display", action="store_true", help="Não abre a janela de preview")
    return parser.parse_args()


def resolve_court_image(arg: Optional[Path], pairs: PointPairs) -> Path:
    candidate = arg or (Path(pairs.target_image) if pairs.target_image else None)
    if candidate is None or not candidate.exists():
        sys.exit(
            f"[ERROR] Template da quadra não encontrado ({candidate}). "
            "Passe --court-image com a mesma imagem usada na marcação dos pontos."
        )
    return candidate


def warn_if_frame_size_differs(pairs: PointPairs, frame: np.ndarray) -> None:
    """Os pontos só valem para frames da mesma resolução do frame marcado."""
    if not pairs.original_image or not Path(pairs.original_image).exists():
        return
    marked = cv2.imread(pairs.original_image)
    if marked is not None and marked.shape[:2] != frame.shape[:2]:
        print(
            f"[WARN] Frame marcado tem {marked.shape[1]}x{marked.shape[0]}, "
            f"vídeo tem {frame.shape[1]}x{frame.shape[0]}. A projeção vai sair errada."
        )


def court_line_points(court: np.ndarray) -> np.ndarray:
    """Pixels das linhas do template (Canny serve para linha branca em fundo preto e o inverso)."""
    ys, xs = np.nonzero(cv2.Canny(cv2.cvtColor(court, cv2.COLOR_BGR2GRAY), 50, 150))
    return np.column_stack([xs, ys]).astype(np.float32)


def project_to_frame(
    H_inv: np.ndarray, court_points: np.ndarray, frame_shape: tuple, reference_points: np.ndarray
) -> np.ndarray:
    """Leva pontos do template para o frame, descartando os que caem atrás da câmera ou fora da imagem.

    O sinal de w só tem significado relativo: os pontos marcados (reference_points)
    estão com certeza na frente da câmera, então definem qual sinal é "na frente".
    """
    to_homogeneous = lambda pts: np.column_stack([pts, np.ones(len(pts))]) @ H_inv.T
    front_sign = np.sign(np.median(to_homogeneous(reference_points)[:, 2]))
    homogeneous = to_homogeneous(court_points)
    in_front = homogeneous[:, 2] * front_sign > 1e-9
    points = homogeneous[in_front, :2] / homogeneous[in_front, 2:]
    h, w = frame_shape[:2]
    visible = (points[:, 0] >= 0) & (points[:, 0] < w) & (points[:, 1] >= 0) & (points[:, 1] < h)
    return points[visible].astype(int)


def draw_calibration(frame: np.ndarray, line_points: np.ndarray, pairs: PointPairs) -> np.ndarray:
    """Linhas do template reprojetadas no frame: se a calibração estiver certa, caem sobre as da quadra."""
    vis = frame.copy()
    mask = np.zeros(frame.shape[:2], dtype=np.uint8)
    mask[line_points[:, 1], line_points[:, 0]] = 255
    vis[cv2.dilate(mask, np.ones((3, 3), np.uint8)) > 0] = COLOR_COURT_LINES
    for i, (x, y) in zip(pairs.ids, pairs.src):
        cv2.circle(vis, (int(x), int(y)), 5, COLOR_MARKED_POINTS, -1)
        cv2.putText(vis, str(i), (int(x) + 6, int(y) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_MARKED_POINTS, 1)
    return vis


def draw_players_on_frame(vis: np.ndarray, detections: list, inside: np.ndarray) -> None:
    for det, is_inside in zip(detections, inside):
        x1, y1, x2, y2 = (int(v) for v in det[:4])
        color = COLOR_INSIDE if is_inside else COLOR_OUTSIDE
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
        if len(det) >= 7:
            cv2.putText(vis, f"#{int(det[6])}", (x1, y1 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)


def draw_minimap(court: np.ndarray, projected: np.ndarray, inside: np.ndarray, height: int) -> np.ndarray:
    scale = height / court.shape[0]
    minimap = cv2.resize(court, (int(court.shape[1] * scale), height))
    for (x, y), is_inside in zip(projected, inside):
        cv2.circle(minimap, (int(x * scale), int(y * scale)), 7, COLOR_INSIDE if is_inside else COLOR_OUTSIDE, -1)
    return minimap


def print_calibration_report(pairs: PointPairs, homography: FixedHomography) -> None:
    print(f"[*] Pares de pontos : {len(pairs.src)}")
    print(f"[*] Inliers RANSAC  : {homography.inliers}/{len(pairs.src)}")
    outliers = [i for i, ok in zip(pairs.ids, homography.inlier_mask) if not ok]
    if outliers:
        print(f"[WARN] Pontos descartados pelo RANSAC (confira se não foram trocados): {outliers}")
    print(f"[*] Erro de reprojeção médio: {homography.reprojection_error:.2f} px (no template)")
    det = np.linalg.det(homography.matrix)
    print(f"[*] det(H) = {det:.4f}")
    if det < 0:
        print("[WARN] det(H) < 0: projeção espelhada (flip). Confira a ordem/correspondência dos pontos.")


def main() -> None:
    args = parse_args()

    pairs = load_point_pairs(args.points)
    court = cv2.imread(str(resolve_court_image(args.court_image, pairs)))
    homography = compute_fixed_homography(pairs.src, pairs.dst, args.ransac_thresh)
    # Quem está "dentro" é quem cai na quadra do template, não no fecho dos pontos marcados:
    # no frame da LPB só o garrafão está visível, então o fecho deixaria todos fora.
    region = court_region(court)
    H_inv = np.linalg.inv(homography.matrix)
    print_calibration_report(pairs, homography)

    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        sys.exit(f"[ERROR] Não foi possível abrir o vídeo: {args.video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.set(cv2.CAP_PROP_POS_FRAMES, args.start_frame)
    max_frames = args.max_frames if args.max_frames > 0 else total_frames - args.start_frame

    output = args.output or Path("outputs/homography") / f"{args.video.stem}_fixed.mp4"
    output.parent.mkdir(parents=True, exist_ok=True)

    from src.detectors.players.rfdetr_detector import RFDETRDetector  # import pesado (torch)

    print("[*] Carregando detector …")
    detector = RFDETRDetector(weights_path=args.detector_weights, confidence=args.confidence, frame_rate=int(fps))

    writer = None
    n_frames = n_players = n_inside = 0
    t_start = time.perf_counter()

    while n_frames < max_frames:
        ret, frame = cap.read()
        if not ret:
            break

        if writer is None:
            warn_if_frame_size_differs(pairs, frame)
            line_points = project_to_frame(H_inv, court_line_points(court), frame.shape, pairs.dst)
            overlay_path = output.with_name(f"{args.video.stem}_overlay.png")
            cv2.imwrite(str(overlay_path), draw_calibration(frame, line_points, pairs))
            print(f"[*] Overlay da calibração salvo em {overlay_path}")

        feet, players = foot_points(detector.track(frame), PLAYER_CLASS_IDS)
        projected = project_points(homography.matrix, feet)
        inside = points_inside_region(projected, region)
        n_players += len(players)
        n_inside += int(inside.sum())

        vis = draw_calibration(frame, line_points, pairs)
        draw_players_on_frame(vis, players, inside)
        panel = np.hstack([vis, draw_minimap(court, projected, inside, frame.shape[0])])

        if writer is None:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(output), fourcc, fps, (panel.shape[1], panel.shape[0]))
        writer.write(panel)

        if not args.no_display:
            cv2.imshow("Homografia fixa — Q para sair", panel)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        n_frames += 1
        if n_frames % 30 == 0:
            print(f"  frame {n_frames:>5d} / {max_frames}  |  jogadores={len(players)}  dentro={int(inside.sum())}")

    cap.release()
    if writer is not None:
        writer.release()
    if not args.no_display:
        cv2.destroyAllWindows()

    elapsed = time.perf_counter() - t_start
    print("\n" + "=" * 60)
    print("  HOMOGRAFIA FIXA — RELATÓRIO")
    print("=" * 60)
    print(f"  Frames processados        : {n_frames}  ({n_frames / max(elapsed, 1e-9):.1f} fps)")
    print(f"  Jogadores detectados/frame: {n_players / max(n_frames, 1):.1f}")
    print(f"  Dentro da quadra          : {100 * n_inside / max(n_players, 1):.1f}%  (região {region[0].tolist()}–{region[2].tolist()} do template)")
    print(f"  Vídeo salvo em            : {output}")


if __name__ == "__main__":
    main()
