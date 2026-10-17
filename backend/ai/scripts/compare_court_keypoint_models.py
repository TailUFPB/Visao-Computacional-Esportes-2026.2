#!/usr/bin/env python3
"""Compara os checkpoints de keypoints de quadra em uma unica imagem.

Este experimento reutiliza ``YOLOCourtDetector`` sem modificar o detector ou o
pipeline principal. A avaliacao da geometria dos pontos e propositalmente
manual: o script apenas registra as deteccoes e cria anotacoes visuais.
"""

import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from src.detectors.court.yolo_court_detector import YOLOCourtDetector


MODEL_PATHS = (
    Path("models/pesos-modelos/rotacao-passada/points-detection/yolo26m-court-v4.pt"),
    Path("models/pesos-modelos/rotacao-passada/points-detection/yolo26m-court-v7.pt"),
    Path("models/pesos-modelos/rotacao-passada/points-detection/yolo26m-court-v8.pt"),
    Path("models/pesos-modelos/rotacao-passada/points-detection/yolo26m-court-v8a.pt"),
    Path("models/pesos-modelos/rotacao-passada/points-detection/yolo26l-court-v1a-teste.pt"),
)
HEADER_HEIGHT = 68
PANEL_MARGIN = 12


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compara todos os modelos herdados de keypoints de quadra.",
    )
    parser.add_argument("--image", required=True, help="Imagem a processar.")
    parser.add_argument(
        "--confidence",
        required=True,
        type=float,
        help="Threshold de confianca aplicado identicamente a todos os modelos.",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help=(
            "Diretorio para imagens anotadas "
            "(ex.: outputs/court_keypoints/lpb)."
        ),
    )
    parser.add_argument(
        "--stats-dir",
        help=(
            "Diretorio para results.csv e summary.csv. Se omitido e "
            "--output-dir estiver em outputs/court_keypoints/, usa o caminho "
            "equivalente em outputs/stats/court_keypoints/."
        ),
    )
    return parser.parse_args()


def validate_inputs(image_path: Path, confidence: float) -> None:
    if not image_path.is_file():
        raise FileNotFoundError(f"Imagem nao encontrada: {image_path}")
    if not 0.0 <= confidence <= 1.0:
        raise ValueError("--confidence deve estar entre 0.0 e 1.0.")

    missing_models = [path for path in MODEL_PATHS if not path.is_file()]
    if missing_models:
        print("[ERRO] Pesos ausentes; o experimento nao sera iniciado:")
        for path in missing_models:
            print(f"  - {path}")
        raise FileNotFoundError(f"{len(missing_models)} arquivo(s) de pesos ausente(s).")

    print("[*] Todos os pesos foram encontrados:")
    for path in MODEL_PATHS:
        print(f"  - {path}")


def add_header(image: np.ndarray, model_name: str, confidence: float, count: int) -> np.ndarray:
    """Adiciona uma faixa superior sem cobrir a quadra."""
    canvas = cv2.copyMakeBorder(
        image,
        HEADER_HEIGHT,
        0,
        0,
        0,
        cv2.BORDER_CONSTANT,
        value=(25, 25, 25),
    )
    cv2.putText(
        canvas,
        model_name,
        (12, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        f"threshold={confidence:.2f} | keypoints={count}",
        (12, 54),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return canvas


def annotate_keypoints(
    image: np.ndarray,
    model_name: str,
    confidence: float,
    keypoints: list[tuple[float, float, int, float]],
) -> np.ndarray:
    annotated = image.copy()
    for x, y, keypoint_id, keypoint_confidence in keypoints:
        center = (int(round(x)), int(round(y)))
        cv2.circle(annotated, center, 6, (0, 255, 0), -1, cv2.LINE_AA)
        cv2.circle(annotated, center, 8, (0, 70, 0), 1, cv2.LINE_AA)
        cv2.putText(
            annotated,
            f"{keypoint_id}:{keypoint_confidence:.2f}",
            (center[0] + 9, center[1] - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (0, 0, 255),
            2,
            cv2.LINE_AA,
        )
    return add_header(annotated, model_name, confidence, len(keypoints))


def build_comparison(panels: list[np.ndarray]) -> np.ndarray:
    """Monta um grid 3x2, mantendo cada painel no tamanho original."""
    max_height = max(panel.shape[0] for panel in panels)
    max_width = max(panel.shape[1] for panel in panels)
    rows, columns = 2, 3
    comparison = np.full(
        (
            rows * max_height + (rows + 1) * PANEL_MARGIN,
            columns * max_width + (columns + 1) * PANEL_MARGIN,
            3,
        ),
        35,
        dtype=np.uint8,
    )
    for index, panel in enumerate(panels):
        row, column = divmod(index, columns)
        y = PANEL_MARGIN + row * (max_height + PANEL_MARGIN)
        x = PANEL_MARGIN + column * (max_width + PANEL_MARGIN)
        comparison[y : y + panel.shape[0], x : x + panel.shape[1]] = panel
    return comparison


def write_csvs(output_dir: Path, rows: list[dict[str, object]], summaries: list[dict[str, object]]) -> None:
    with (output_dir / "results.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["model", "keypoint_id", "x", "y", "confidence", "threshold"],
        )
        writer.writeheader()
        writer.writerows(rows)

    with (output_dir / "summary.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "model",
                "keypoints_detected",
                "mean_confidence",
                "min_confidence",
                "max_confidence",
            ],
        )
        writer.writeheader()
        writer.writerows(summaries)


def resolve_stats_dir(image_output_dir: Path, requested_stats_dir: str | None) -> Path:
    if requested_stats_dir:
        return Path(requested_stats_dir)

    court_keypoints_dir = REPOSITORY_ROOT / "outputs" / "court_keypoints"
    try:
        relative_output_dir = image_output_dir.resolve().relative_to(court_keypoints_dir.resolve())
    except ValueError:
        return image_output_dir / "stats"
    return REPOSITORY_ROOT / "outputs" / "stats" / "court_keypoints" / relative_output_dir


def main() -> None:
    args = parse_args()
    image_path = Path(args.image)
    output_dir = Path(args.output_dir)
    stats_dir = resolve_stats_dir(output_dir, args.stats_dir)
    validate_inputs(image_path, args.confidence)

    image = cv2.imread(str(image_path))
    if image is None:
        raise RuntimeError(f"Nao foi possivel ler a imagem: {image_path}")
    output_dir.mkdir(parents=True, exist_ok=True)
    stats_dir.mkdir(parents=True, exist_ok=True)

    result_rows: list[dict[str, object]] = []
    summaries: list[dict[str, object]] = []
    panels: list[np.ndarray] = []

    for weights_path in MODEL_PATHS:
        model_name = weights_path.stem
        print(f"\n{'=' * 72}\nModelo: {model_name}")
        detector = YOLOCourtDetector(str(weights_path), confidence=args.confidence)
        keypoints = detector.extract_keypoints(image)
        print(f"Keypoints encontrados: {len(keypoints)}")
        for x, y, keypoint_id, keypoint_confidence in keypoints:
            print(f"ID {keypoint_id} -> ({x:.2f}, {y:.2f}) conf={keypoint_confidence:.4f}")
            result_rows.append(
                {
                    "model": model_name,
                    "keypoint_id": keypoint_id,
                    "x": f"{x:.6f}",
                    "y": f"{y:.6f}",
                    "confidence": f"{keypoint_confidence:.6f}",
                    "threshold": f"{args.confidence:.6f}",
                }
            )

        confidences = [point[3] for point in keypoints]
        summaries.append(
            {
                "model": model_name,
                "keypoints_detected": len(keypoints),
                "mean_confidence": f"{np.mean(confidences):.6f}" if confidences else "",
                "min_confidence": f"{min(confidences):.6f}" if confidences else "",
                "max_confidence": f"{max(confidences):.6f}" if confidences else "",
            }
        )
        panel = annotate_keypoints(image, model_name, args.confidence, keypoints)
        output_path = output_dir / f"{model_name}.jpg"
        if not cv2.imwrite(str(output_path), panel):
            raise RuntimeError(f"Falha ao salvar imagem anotada: {output_path}")
        panels.append(panel)

    comparison_path = output_dir / "comparison.jpg"
    if not cv2.imwrite(str(comparison_path), build_comparison(panels)):
        raise RuntimeError(f"Falha ao salvar comparacao: {comparison_path}")
    write_csvs(stats_dir, result_rows, summaries)

    print(f"\n{'=' * 72}\nRESUMO")
    for summary in summaries:
        print(
            f"{summary['model']}: {summary['keypoints_detected']} keypoints | "
            f"media={summary['mean_confidence'] or 'N/A'} | "
            f"min={summary['min_confidence'] or 'N/A'} | "
            f"max={summary['max_confidence'] or 'N/A'}"
        )
    print(f"\nImagens salvas em: {output_dir}")
    print(f"CSVs salvos em: {stats_dir}")


if __name__ == "__main__":
    main()
