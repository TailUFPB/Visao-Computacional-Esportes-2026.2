#!/usr/bin/env python3
"""Renderiza os landmarks esperados do detector sobre a imagem da quadra."""

import json
from pathlib import Path

import cv2
import numpy as np


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
IMAGE_PATH = REPOSITORY_ROOT / "assets" / "Background_2.png"
POINTS_PATH = REPOSITORY_ROOT / "assets" / "dst_homo_2.json"
OUTPUT_DIR = REPOSITORY_ROOT / "outputs" / "court_keypoints" / "landmarks"

CIRCLE_RADIUS = 9
FONT = cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE = 0.75
TEXT_THICKNESS = 2
TEXT_PADDING = 5
OUTPUT_SCALE = 2


def load_landmarks(path: Path) -> list[tuple[int, float, float]]:
    """Le os landmarks validos, descartando IDs artificiais (>= 1000)."""
    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    landmarks = []
    for point in data.get("dst_homo", []):
        landmark_id = int(point["id"])
        if landmark_id < 1000:
            landmarks.append((landmark_id, float(point["x"]), float(point["y"])))
    return landmarks


def intersects(first: tuple[int, int, int, int], second: tuple[int, int, int, int]) -> bool:
    return not (
        first[2] <= second[0]
        or first[0] >= second[2]
        or first[3] <= second[1]
        or first[1] >= second[3]
    )


def plan_labels(
    image: np.ndarray,
    landmarks: list[tuple[int, float, float]],
) -> list[tuple[int, int, int, tuple[int, int, int, int]]]:
    """Escolhe posicoes proximas que nao escondem outros landmarks ou IDs."""
    height, width = image.shape[:2]
    centers = [(int(round(x)), int(round(y))) for _, x, y in landmarks]
    occupied: list[tuple[int, int, int, int]] = []
    planned = []

    for landmark_id, (x, y) in zip((point[0] for point in landmarks), centers):
        text = str(landmark_id)
        (text_width, text_height), baseline = cv2.getTextSize(
            text, FONT, FONT_SCALE, TEXT_THICKNESS
        )
        distance = CIRCLE_RADIUS + 6
        candidates = [
            (x + distance, y - distance),
            (x + distance, y + distance + text_height),
            (x - distance - text_width, y - distance),
            (x - distance - text_width, y + distance + text_height),
            (x - text_width // 2, y - distance),
            (x - text_width // 2, y + distance + text_height),
        ]
        options = []
        for text_x, text_y in candidates:
            text_x = max(TEXT_PADDING, min(width - text_width - TEXT_PADDING, text_x))
            text_y = max(text_height + TEXT_PADDING, min(height - baseline - TEXT_PADDING, text_y))
            rectangle = (
                text_x - TEXT_PADDING,
                text_y - text_height - TEXT_PADDING,
                text_x + text_width + TEXT_PADDING,
                text_y + baseline + TEXT_PADDING,
            )
            overlap_score = sum(intersects(rectangle, previous) for previous in occupied) * 10_000
            landmark_score = sum(
                rectangle[0] <= cx <= rectangle[2] and rectangle[1] <= cy <= rectangle[3]
                for cx, cy in centers
                if (cx, cy) != (x, y)
            ) * 1_000
            self_overlap_score = (
                500
                if rectangle[0] <= x <= rectangle[2] and rectangle[1] <= y <= rectangle[3]
                else 0
            )
            options.append(
                (overlap_score + landmark_score + self_overlap_score, text_x, text_y, rectangle)
            )

        _, text_x, text_y, rectangle = min(options, key=lambda option: option[0])
        occupied.append(rectangle)
        planned.append((landmark_id, text_x, text_y, rectangle))
    return planned


def draw_label(
    image: np.ndarray,
    landmark_id: int,
    text_x: int,
    text_y: int,
    rectangle: tuple[int, int, int, int],
) -> None:
    """Desenha um ID vermelho sobre uma caixa preta planejada."""
    cv2.rectangle(image, rectangle[:2], rectangle[2:], (0, 0, 0), cv2.FILLED)
    cv2.putText(
        image,
        str(landmark_id),
        (text_x, text_y),
        FONT,
        FONT_SCALE,
        (0, 0, 255),
        TEXT_THICKNESS,
        cv2.LINE_AA,
    )


def annotate(image: np.ndarray, landmarks: list[tuple[int, float, float]]) -> np.ndarray:
    annotated = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image.copy()
    for label in plan_labels(annotated, landmarks):
        draw_label(annotated, *label)
    for landmark_id, x, y in landmarks:
        center = (int(round(x)), int(round(y)))
        cv2.circle(annotated, center, CIRCLE_RADIUS, (0, 255, 0), cv2.FILLED, cv2.LINE_AA)
        cv2.circle(annotated, center, CIRCLE_RADIUS + 2, (0, 80, 0), 2, cv2.LINE_AA)
    return annotated


def save_image(path: Path, image: np.ndarray) -> None:
    if not cv2.imwrite(str(path), image):
        raise RuntimeError(f"Falha ao salvar: {path}")
    print(f"Salvo: {path}")


def main() -> None:
    if not IMAGE_PATH.is_file():
        raise FileNotFoundError(f"Imagem nao encontrada: {IMAGE_PATH}")
    if not POINTS_PATH.is_file():
        raise FileNotFoundError(f"JSON nao encontrado: {POINTS_PATH}")

    image = cv2.imread(str(IMAGE_PATH), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise RuntimeError(f"Nao foi possivel ler a imagem: {IMAGE_PATH}")

    landmarks = load_landmarks(POINTS_PATH)
    print(f"Landmarks validos renderizados: {len(landmarks)}")
    print("IDs artificiais (>= 1000) foram ignorados.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    scaled_image = cv2.resize(
        image,
        None,
        fx=OUTPUT_SCALE,
        fy=OUTPUT_SCALE,
        interpolation=cv2.INTER_NEAREST,
    )
    scaled_landmarks = [
        (landmark_id, x * OUTPUT_SCALE, y * OUTPUT_SCALE)
        for landmark_id, x, y in landmarks
    ]
    annotated = annotate(scaled_image, scaled_landmarks)
    save_image(OUTPUT_DIR / "landmarks_expected.png", annotated)

    _, width = annotated.shape[:2]
    midpoint = width // 2
    left_half = annotated[:, :midpoint]
    right_half = annotated[:, midpoint:]
    save_image(
        OUTPUT_DIR / "landmarks_expected_left.png",
        left_half,
    )
    save_image(
        OUTPUT_DIR / "landmarks_expected_right.png",
        right_half,
    )


if __name__ == "__main__":
    main()
