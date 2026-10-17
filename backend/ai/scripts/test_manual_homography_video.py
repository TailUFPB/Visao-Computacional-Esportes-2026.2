"""Valida uma homografia manual fixa em um vídeo de câmera estática.

Os pontos de origem e destino são os JSONs salvos por
``scripts/prepare_homography_points.py``. A matriz é calculada uma vez e
reutilizada para projetar os pés dos jogadores detectados no minimapa.
"""

import argparse
import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import cv2
import numpy as np

from src.core.draw_step import DrawStep
from src.core.frame_data import FrameData
from src.detectors.players.rfdetr_detector import RFDETRDetector


DEFAULT_PLAYER_WEIGHTS = (
    "models/pesos-modelos/rotacao-passada/players-detection/"
    "rfdetr-m-basketball.pth"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Aplica uma homografia fixa, calculada de pontos manuais, "
            "a um vídeo de câmera estática."
        )
    )
    parser.add_argument("--video", required=True, help="Vídeo da câmera fixa.")
    parser.add_argument(
        "--points-json",
        required=True,
        help="JSON salvo por scripts/prepare_homography_points.py.",
    )
    parser.add_argument(
        "--background",
        required=True,
        help="Imagem tática usada como destino dos pontos manuais.",
    )
    parser.add_argument(
        "--output-video",
        required=True,
        help="MP4 anotado a ser criado.",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="Máximo de frames (0 processa o vídeo inteiro).",
    )
    parser.add_argument(
        "--detector-weights",
        default=DEFAULT_PLAYER_WEIGHTS,
        help="Pesos RF-DETR de jogadores já usados pelo pipeline.",
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=0.4,
        help="Confiança mínima do detector de jogadores.",
    )
    parser.add_argument(
        "--court-filter",
        action="store_true",
        help=(
            "Mantém somente detecções cujo bottom-center projetado esteja "
            "dentro do background carregado."
        ),
    )
    parser.add_argument(
        "--court-margin",
        type=float,
        default=10.0,
        metavar="px",
        help=(
            "Margem interna, em pixels do background carregado, usada pelo "
            "--court-filter (padrão: 10)."
        ),
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Exibe a janela com o vídeo e minimapa em tempo real durante o processamento.",
    )
    parser.add_argument(
        "--layout",
        choices=["stacked", "side-by-side", "overlay"],
        default="stacked",
        help=(
            "Layout visual: 'stacked' (vídeo em cima, quadra embaixo sem sobrepor),"
            " 'side-by-side' (lado a lado), ou 'overlay' (minimapa no canto)."
        ),
    )
    return parser.parse_args()


def compose_visualization(
    video_frame: np.ndarray,
    minimap: np.ndarray | None,
    layout: str,
    canvas_size: tuple[int, int],
    frame_id: int,
    num_players: int,
) -> np.ndarray:
    """Combina o frame do jogo e o minimapa tático conforme o layout configurado."""
    if layout == "overlay" or minimap is None:
        return video_frame

    canvas_width, canvas_height = canvas_size

    if layout == "stacked":
        top_frame = video_frame
        bar_h = 26
        bar = np.full((bar_h, canvas_width, 3), (25, 22, 20), dtype=np.uint8)
        cv2.line(bar, (0, 0), (canvas_width, 0), (55, 50, 45), 1)
        cv2.line(bar, (0, bar_h - 1), (canvas_width, bar_h - 1), (55, 50, 45), 1)
        cv2.putText(
            bar,
            "QUADRA TATICA 2D  (PROJECAO HOMOGRAFIA)",
            (14, 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 230, 255),
            1,
            cv2.LINE_AA,
        )
        status_text = f"Jogadores na quadra: {num_players}"
        (tw, _), _ = cv2.getTextSize(status_text, cv2.FONT_HERSHEY_SIMPLEX, 0.40, 1)
        cv2.putText(
            bar,
            status_text,
            (canvas_width - tw - 14, 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40,
            (200, 200, 200),
            1,
            cv2.LINE_AA,
        )
        target_h = max(10, canvas_height - top_frame.shape[0] - bar_h)
        bottom_frame = cv2.resize(minimap, (canvas_width, target_h), interpolation=cv2.INTER_LINEAR)
        return np.vstack([top_frame, bar, bottom_frame])

    elif layout == "side-by-side":
        target_w = max(10, canvas_width - video_frame.shape[1] - 8)
        scaled_minimap = cv2.resize(minimap, (target_w, canvas_height), interpolation=cv2.INTER_LINEAR)
        divider = np.full((canvas_height, 8, 3), (40, 35, 30), dtype=np.uint8)
        return np.hstack([video_frame, divider, scaled_minimap])

    return video_frame


def require_file(path: str, label: str) -> Path:
    resolved = Path(path)
    if not resolved.is_file():
        raise FileNotFoundError(f"{label} não encontrado: {resolved}")
    return resolved


def output_path_for_test(requested_path: str, video_path: Path) -> Path:
    """Cria um nome versionado por jogo sem substituir uma execução anterior."""
    requested = Path(requested_path)
    suffix = requested.suffix or ".mp4"

    def filename_component(value: str) -> str:
        cleaned = "".join(
            character if character.isalnum() or character in "-_" else "_"
            for character in value
        ).strip("_")
        return cleaned or "video"

    requested_stem = filename_component(requested.stem)
    game_name = filename_component(video_path.stem)
    output_dir = requested.parent
    version = 1

    while True:
        candidate = output_dir / (
            f"{requested_stem}_{game_name}_teste_v{version:03d}{suffix}"
        )
        if not candidate.exists():
            return candidate
        version += 1


def load_manual_correspondences(
    points_path: Path,
) -> tuple[np.ndarray, np.ndarray, Path, Path | None, np.ndarray | None, np.ndarray | None, tuple[int, int] | None]:
    with points_path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    try:
        original = data["pontos_original"]
        target = data["pontos_target"]
        calibration_image_path = Path(data["imagem_original"])
        target_image_path = Path(data["imagem_target"]) if data.get("imagem_target") else None
    except KeyError as error:
        raise ValueError(
            "JSON inválido: são esperados os campos 'imagem_original', "
            "'pontos_original' e 'pontos_target' do "
            "prepare_homography_points.py."
        ) from error

    saved_target_size = data.get("target_size")
    if saved_target_size is not None:
        if (
            not isinstance(saved_target_size, list)
            or len(saved_target_size) != 2
            or any(type(value) is not int or value <= 0 for value in saved_target_size)
        ):
            raise ValueError("'target_size' deve ser [largura, altura] em pixels.")
        saved_target_size = tuple(saved_target_size)

    original_by_id = {int(point["id"]): point for point in original}
    target_by_id = {int(point["id"]): point for point in target}
    point_ids = sorted(original_by_id.keys() & target_by_id.keys())

    if len(point_ids) < 4:
        raise ValueError(
            "São necessárias ao menos quatro correspondências com IDs em comum."
        )

    src_pts = np.array(
        [[original_by_id[point_id]["x"], original_by_id[point_id]["y"]]
        for point_id in point_ids],
        dtype=np.float32,
    )
    dst_pts = np.array(
        [[target_by_id[point_id]["x"], target_by_id[point_id]["y"]]
        for point_id in point_ids],
        dtype=np.float32,
    )
    saved_homography = data.get("homography_matrix")
    if saved_homography is not None:
        saved_homography = np.asarray(saved_homography, dtype=np.float64)
        if saved_homography.shape != (3, 3) or not np.isfinite(saved_homography).all():
            raise ValueError(
                "'homography_matrix' do JSON deve ser uma matriz 3x3 finita."
            )

    saved_inliers = data.get("inliers")
    if saved_inliers is not None:
        saved_inliers = np.asarray(saved_inliers, dtype=bool).ravel()
        if len(saved_inliers) != len(src_pts):
            saved_inliers = None

    return src_pts, dst_pts, calibration_image_path, target_image_path, saved_homography, saved_inliers, saved_target_size


def reprojection_errors(
    src_pts: np.ndarray, dst_pts: np.ndarray, homography: np.ndarray
) -> np.ndarray:
    projected = cv2.perspectiveTransform(
        src_pts.reshape(-1, 1, 2), homography
    ).reshape(-1, 2)
    return np.linalg.norm(projected - dst_pts, axis=1)


def calculate_homography(
    src_pts: np.ndarray, dst_pts: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    homography, inlier_mask = cv2.findHomography(
        src_pts, dst_pts, cv2.RANSAC, 5.0
    )
    if homography is None or inlier_mask is None:
        raise RuntimeError("Não foi possível calcular a homografia manual.")

    errors = reprojection_errors(src_pts, dst_pts, homography)
    return homography, inlier_mask.ravel().astype(bool), errors


def print_homography_report(
    homography: np.ndarray,
    inliers: np.ndarray,
    errors: np.ndarray,
    source: str,
) -> None:
    print("[*] Homografia manual fixa")
    print(f"  Fonte da matriz         : {source}")
    print(f"  Pontos correspondentes : {len(inliers)}")
    print(f"  Inliers registrados    : {int(inliers.sum())}/{len(inliers)}")
    print("  Matriz H:")
    print(np.array2string(homography, precision=8, suppress_small=False))
    print(f"  Erro médio reprojeção  : {errors.mean():.3f} px (todos os pontos)")
    if inliers.any():
        print(
            "  Erro médio dos inliers : "
            f"{errors[inliers].mean():.3f} px"
        )


def bbox_bottom_center(detection: list[float]) -> tuple[float, float] | None:
    """Retorna o mesmo pé usado por DrawStep no minimapa: ((x1+x2)/2, y2)."""
    if len(detection) < 4:
        return None
    x1, y1, x2, y2 = (float(value) for value in detection[:4])
    if not np.isfinite((x1, y1, x2, y2)).all() or x2 < x1 or y2 < y1:
        return None
    return (x1 + x2) / 2.0, y2


def court_bounds_polygon(
    background_width: int, background_height: int, margin: float
) -> np.ndarray:
    """Toda a área do target, com margem interna nas quatro bordas."""
    if margin < 0:
        raise ValueError("--court-margin deve ser maior ou igual a zero.")

    left = margin
    right = background_width - 1.0 - margin
    top = margin
    bottom = background_height - 1.0 - margin
    if left >= right or top >= bottom:
        raise ValueError(
            "--court-margin é grande demais para as dimensões do background."
        )
    return np.array(
        [[left, top], [right, top], [right, bottom], [left, bottom]],
        dtype=np.float32,
    ).reshape(-1, 1, 2)


def minimap_overlay_size(
    background_width: int,
    background_height: int,
    frame_width: int,
    frame_height: int,
) -> tuple[int, int]:
    """Exibe o target até 2x seu tamanho nativo, limitado a meia tela."""
    max_width = min(background_width * 2, frame_width // 2, frame_width - 21)
    max_height = min(background_height * 2, frame_height // 2, frame_height - 21)
    if max_width < 1 or max_height < 1:
        raise ValueError("Frame pequeno demais para o overlay do minimapa.")
    scale = min(max_width / background_width, max_height / background_height)
    return max(1, round(background_width * scale)), max(1, round(background_height * scale))


def filter_detections_by_court(
    detections: list[list[float]],
    homography: np.ndarray,
    valid_region: np.ndarray,
) -> tuple[
    list[list[float]],
    int,
    list[tuple[tuple[float, float], tuple[float, float], bool]],
]:
    """Filtra por bottom-center projetado, sem alterar a homografia fixa."""
    bottom_centers: list[tuple[float, float]] = []
    valid_detections: list[list[float]] = []
    for detection in detections:
        bottom_center = bbox_bottom_center(detection)
        if bottom_center is None:
            continue
        valid_detections.append(detection)
        bottom_centers.append(bottom_center)

    if not bottom_centers:
        return [], len(detections), []

    projected_points = cv2.perspectiveTransform(
        np.asarray(bottom_centers, dtype=np.float32).reshape(-1, 1, 2), homography
    ).reshape(-1, 2)
    kept: list[list[float]] = []
    debug_points: list[tuple[tuple[float, float], tuple[float, float], bool]] = []
    for detection, bottom_center, point in zip(
        valid_detections, bottom_centers, projected_points
    ):
        if not np.isfinite(point).all():
            continue
        target_point = (float(point[0]), float(point[1]))
        inside = (
            cv2.pointPolygonTest(valid_region, target_point, False) >= 0
        )
        debug_points.append((bottom_center, target_point, inside))
        if inside:
            kept.append(detection)
    return kept, len(detections) - len(kept), debug_points


def exact_player_class_ids(class_names: object) -> set[int]:
    """Resolve somente a classe de rótulo exatamente igual a ``player``."""
    if isinstance(class_names, dict):
        entries = class_names.items()
    elif isinstance(class_names, list):
        entries = enumerate(class_names)
    else:
        raise ValueError("Não foi possível ler class_names do RF-DETR.")

    player_ids = {
        int(class_id)
        for class_id, class_name in entries
        if str(class_name).strip().casefold() == "player"
    }
    if not player_ids:
        raise ValueError(
            "O RF-DETR não declarou uma classe exatamente chamada 'player'."
        )
    return player_ids


def main() -> int:
    args = parse_args()
    try:
        video_path = require_file(args.video, "Vídeo")
        points_path = require_file(args.points_json, "JSON de pontos")
        background_path = require_file(args.background, "Background")
        require_file(args.detector_weights, "Pesos do detector de jogadores")

        (
            src_pts,
            dst_pts,
            calibration_image_path,
            target_image_path,
            saved_homography,
            saved_inliers,
            saved_target_size,
        ) = load_manual_correspondences(points_path)
        calibration_image_path = require_file(
            str(calibration_image_path), "Imagem de calibração do JSON"
        )
        calibration_image = cv2.imread(str(calibration_image_path))
        if calibration_image is None:
            raise ValueError(
                "Não foi possível carregar a imagem de calibração: "
                f"{calibration_image_path}"
            )
        calibration_height, calibration_width = calibration_image.shape[:2]
        background_image = cv2.imread(str(background_path))
        if background_image is None:
            raise ValueError(
                f"Não foi possível carregar o Background: {background_path}"
            )
        background_height, background_width = background_image.shape[:2]
        if saved_target_size is not None and saved_target_size != (
            background_width, background_height
        ):
            raise ValueError(
                "As dimensões do background diferem das salvas no JSON."
            )
        if target_image_path is None or target_image_path.resolve() != background_path.resolve():
            raise ValueError(
                "O JSON não corresponde ao --background informado. "
                "Calibre e salve um JSON separado para este target."
            )
        if not np.isfinite(dst_pts).all() or np.any(dst_pts < 0) or np.any(
            dst_pts > np.array([background_width - 1, background_height - 1])
        ):
            raise ValueError("O JSON contém pontos target fora do background.")
        overlay_size = minimap_overlay_size(
            background_width, background_height, calibration_width, calibration_height
        )
        court_region = None
        if args.court_filter:
            court_region = court_bounds_polygon(
                background_width, background_height, args.court_margin
            )
        if saved_homography is None:
            homography, inliers, errors = calculate_homography(src_pts, dst_pts)
            homography_source = "recalculada dos pontos (fallback)"
        else:
            # A H salva pelo tuner é a calibração escolhida visualmente. Não a
            # recalculamos: pontos servem apenas para relatar seu erro residual.
            homography = saved_homography
            inliers = (
                saved_inliers
                if saved_inliers is not None
                else np.ones(len(src_pts), dtype=bool)
            )
            errors = reprojection_errors(src_pts, dst_pts, homography)
            homography_source = "homography_matrix salva no JSON tuned"
        print_homography_report(homography, inliers, errors, homography_source)
    except (OSError, ValueError, RuntimeError, json.JSONDecodeError) as error:
        print(f"[ERROR] {error}", file=sys.stderr)
        return 1

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"[ERROR] Não foi possível abrir o vídeo: {video_path}", file=sys.stderr)
        return 1

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    video_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    video_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_limit = args.max_frames if args.max_frames > 0 else total_frames

    calibration_aspect_ratio = calibration_width / calibration_height
    video_aspect_ratio = video_width / video_height
    print(f"[*] Calibration image path: {calibration_image_path}")
    print(f"[*] Calibration image: {calibration_width}x{calibration_height}")
    print(f"[*] Input video: {video_width}x{video_height}")
    print(
        "[*] Frames will be resized to calibration resolution: "
        f"{calibration_width}x{calibration_height}"
    )
    if abs(calibration_aspect_ratio - video_aspect_ratio) > 0.01:
        print(
            "[WARNING] A proporção da imagem de calibração difere da do "
            "vídeo; o resize pode distorcer a geometria."
        )
    if court_region is None:
        print("[*] Filtro de quadra: desativado")
    else:
        print(
            "[*] Filtro de quadra: área inteira do background "
            f"({background_width}x{background_height}), margem interna "
            f"de {args.court_margin:.1f} px"
        )
        print(f"  Polígono: {court_region.reshape(-1, 2).tolist()}")

    if args.layout == "stacked":
        scale = calibration_width / background_width
        scaled_minimap_height = int(round(background_height * scale))
        bar_height = 26
        canvas_width = calibration_width
        canvas_height = calibration_height + bar_height + scaled_minimap_height
    elif args.layout == "side-by-side":
        scale = calibration_height / background_height
        scaled_minimap_width = int(round(background_width * scale))
        bar_width = 8
        canvas_width = calibration_width + bar_width + scaled_minimap_width
        canvas_height = calibration_height
    else:  # overlay
        canvas_width = calibration_width
        canvas_height = calibration_height

    output_path = output_path_for_test(args.output_video, video_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (canvas_width, canvas_height),
    )
    if not writer.isOpened():
        cap.release()
        print(f"[ERROR] Não foi possível criar: {output_path}", file=sys.stderr)
        return 1

    print(
        f"[*] Vídeo: {video_path} "
        f"({video_width}x{video_height}, {fps:.2f} FPS)"
    )
    print(f"[*] Layout: {args.layout} -> Canvas: {canvas_width}x{canvas_height}")
    print(f"[*] Saída versionada: {output_path}")
    print(f"[*] Frames a processar: {frame_limit}")
    print("[*] Carregando RF-DETR de jogadores (sem detector de keypoints da quadra) …")
    detector = RFDETRDetector(
        weights_path=args.detector_weights,
        confidence=args.confidence,
        frame_rate=max(1, int(round(fps))),
    )
    try:
        player_class_ids = exact_player_class_ids(detector.class_names)
    except ValueError as error:
        cap.release()
        writer.release()
        print(f"[ERROR] {error}", file=sys.stderr)
        return 1
    print(
        "[*] Filtro de classe: somente 'player' "
        f"(IDs {sorted(player_class_ids)}); demais classes não serão desenhadas."
    )
    print(
        "[*] Coordenadas RF-DETR: as bboxes são retornadas na resolução da "
        "imagem enviada a detector.track()."
    )
    print(
        f"[*] Minimap: target {background_width}x{background_height}; "
        f"overlay {overlay_size[0]}x{overlay_size[1]}"
    )

    # DrawStep já contém a projeção de pés por perspectiveTransform. O template
    # permanece vazio para que dst_homo não participe deste teste manual.
    draw_step = DrawStep(
        overlay_size=overlay_size,
        template_path="",
        minimap_image_path=str(background_path),
        draw_minimap_keypoints=False,
        draw_template_keypoints=False,
        draw_frame_keypoints=False,
        draw_minimap_overlay=(args.layout == "overlay"),
    )

    processed = 0
    total_detections = 0
    non_player_detections = 0
    kept_detections = 0
    court_filtered_detections = 0
    remaining_debug_detections = 5
    try:
        while processed < frame_limit:
            ok, frame = cap.read()
            if not ok:
                break

            calibration_frame = cv2.resize(
                frame,
                (calibration_width, calibration_height),
                interpolation=cv2.INTER_LINEAR,
            )
            if processed == 0:
                detector_height, detector_width = calibration_frame.shape[:2]
                print(
                    "[*] Frame enviado ao RF-DETR: "
                    f"{detector_width}x{detector_height}; H espera "
                    f"{calibration_width}x{calibration_height}."
                )
            raw_detections = detector.track(calibration_frame)
            total_detections += len(raw_detections)

            player_detections = [
                detection
                for detection in raw_detections
                if len(detection) >= 6 and int(detection[5]) in player_class_ids
            ]
            non_player_detections += len(raw_detections) - len(player_detections)

            if court_region is None:
                detections = player_detections
                filtered_in_frame = 0
                debug_points = []
            else:
                (
                    detections,
                    filtered_in_frame,
                    debug_points,
                ) = filter_detections_by_court(
                    player_detections, homography, court_region
                )
            for camera_point, target_point, inside in debug_points[
                :remaining_debug_detections
            ]:
                result = "inside" if inside else "outside"
                print(
                    f"[DEBUG] frame={processed} bottom-center camera="
                    f"({camera_point[0]:.1f}, {camera_point[1]:.1f}) -> "
                    f"target=({target_point[0]:.1f}, {target_point[1]:.1f}) "
                    f"-> {result}"
                )
                remaining_debug_detections -= 1
            kept_detections += len(detections)
            court_filtered_detections += filtered_in_frame

            frame_data = FrameData(
                frame_id=processed,
                image=calibration_frame.copy(),
                detections=detections,
                tracks=detections,
                homography_matrix=homography,
                class_names=detector.class_names,
                fps=fps,
            )
            annotated_frame = draw_step.process(frame_data)
            annotated = compose_visualization(
                annotated_frame.image,
                annotated_frame.minimap_image,
                args.layout,
                (canvas_width, canvas_height),
                processed,
                len(detections),
            )
            writer.write(annotated)
            processed += 1

            if args.show:
                cv2.imshow("Validacao Homografia - Video", annotated)
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q"), ord("Q")):
                    print("[*] Interrompido pelo usuário.")
                    break

            if processed % 30 == 0:
                print(
                    f"  frame {processed}/{frame_limit} | "
                    f"brutas={len(raw_detections)} | "
                    f"player={len(player_detections)} | "
                    f"mantidas={len(detections)} | quadra={filtered_in_frame}"
                )
    finally:
        cap.release()
        writer.release()
        if args.show:
            cv2.destroyAllWindows()

    print(f"[*] Frames processados: {processed}")
    print("[*] Detecções RF-DETR:")
    print(f"  Total bruto                  : {total_detections}")
    print(f"  Removidas por não serem player: {non_player_detections}")
    print(f"  Removidas pelo filtro de quadra: {court_filtered_detections}")
    print(f"  Player desenhados/projetados : {kept_detections}")
    print("  Classe efetivamente desenhada: player")
    print(f"[*] Vídeo de validação: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
