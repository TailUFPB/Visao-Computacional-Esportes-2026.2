import json

import cv2
import numpy as np
import pytest

from court_homography import (
    compute_fixed_homography,
    court_region,
    foot_points,
    load_point_pairs,
    points_inside_region,
    project_points,
)

# ids de classe do detector do SpotAI (só para os testes de filtro por classe)
PLAYER, REFEREE = 3, 9

# Homografia conhecida: escala 2x + translação (10, 20)
KNOWN_H = np.array([[2.0, 0.0, 10.0], [0.0, 2.0, 20.0], [0.0, 0.0, 1.0]])
SRC = np.array([[0, 0], [100, 0], [100, 50], [0, 50], [50, 25]], dtype=np.float32)
DST = SRC * 2 + np.array([10, 20], dtype=np.float32)


def write_points_json(path, src, dst, **extra):
    data = {
        "imagem_original": "frame.png",
        "imagem_target": "court.png",
        "pontos_original": [{"id": i + 1, "x": float(x), "y": float(y)} for i, (x, y) in enumerate(src)],
        "pontos_target": [{"id": i + 1, "x": float(x), "y": float(y)} for i, (x, y) in enumerate(dst)],
        **extra,
    }
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_load_point_pairs_reads_prepare_tool_format(tmp_path):
    path = write_points_json(tmp_path / "pts.json", SRC, DST)

    pairs = load_point_pairs(path)

    np.testing.assert_allclose(pairs.src, SRC)
    np.testing.assert_allclose(pairs.dst, DST)
    assert pairs.original_image == "frame.png"
    assert pairs.target_image == "court.png"


def test_load_point_pairs_matches_by_id_and_ignores_unpaired(tmp_path):
    path = tmp_path / "pts.json"
    data = {
        "pontos_original": [{"id": i, "x": float(i), "y": 0.0} for i in (1, 2, 3, 4, 5)],
        "pontos_target": [{"id": i, "x": float(i) * 10, "y": 0.0} for i in (4, 3, 2, 1)],
    }
    path.write_text(json.dumps(data), encoding="utf-8")

    pairs = load_point_pairs(path)

    np.testing.assert_allclose(pairs.src[:, 0], [1, 2, 3, 4])
    np.testing.assert_allclose(pairs.dst[:, 0], [10, 20, 30, 40])
    assert pairs.ids == [1, 2, 3, 4]


def test_load_point_pairs_requires_four_pairs(tmp_path):
    path = write_points_json(tmp_path / "pts.json", SRC[:3], DST[:3])

    with pytest.raises(ValueError, match="4"):
        load_point_pairs(path)


def test_compute_fixed_homography_recovers_known_transform():
    result = compute_fixed_homography(SRC, DST)

    np.testing.assert_allclose(result.matrix, KNOWN_H, atol=1e-4)
    assert result.inliers == len(SRC)
    assert result.reprojection_error < 1e-3


def test_compute_fixed_homography_rejects_outlier_with_ransac():
    dst = DST.copy()
    dst = np.vstack([dst, [[900, 900]]]).astype(np.float32)
    src = np.vstack([SRC, [[20, 40]]]).astype(np.float32)

    result = compute_fixed_homography(src, dst)

    assert result.inliers == len(SRC)
    np.testing.assert_allclose(result.matrix, KNOWN_H, atol=1e-3)


def test_project_points_applies_homography():
    projected = project_points(KNOWN_H, np.array([[5, 5], [0, 0]], dtype=np.float32))

    np.testing.assert_allclose(projected, [[20, 30], [10, 20]])


def test_project_points_handles_empty_input():
    assert project_points(KNOWN_H, np.empty((0, 2), dtype=np.float32)).shape == (0, 2)


def test_foot_points_uses_bottom_center_and_filters_classes():
    detections = [
        [10, 10, 30, 50, 0.9, PLAYER, 1],
        [100, 100, 120, 140, 0.9, REFEREE, 2],
    ]

    points, kept = foot_points(detections, class_ids={PLAYER})

    np.testing.assert_allclose(points, [[20, 50]])
    assert kept == [detections[0]]


def test_points_inside_region_uses_convex_hull_of_marked_points():
    region = np.array([[0, 0], [10, 0], [10, 10], [0, 10], [5, 5]], dtype=np.float32)

    inside = points_inside_region(np.array([[5, 5], [20, 5]], dtype=np.float32), region)

    assert inside.tolist() == [True, False]


def test_court_region_uses_outermost_lines_of_template():
    court = np.zeros((40, 30, 3), dtype=np.uint8)
    cv2.rectangle(court, (5, 8), (24, 31), (255, 255, 255), 1)  # linhas da quadra
    cv2.circle(court, (15, 20), 4, (255, 255, 255), 1)  # garrafão/círculo interno

    region = court_region(court)

    np.testing.assert_allclose(region, [[5, 8], [24, 8], [24, 31], [5, 31]])


def test_court_region_ignores_pixels_escuros():
    court = np.full((20, 20, 3), 40, dtype=np.uint8)  # fundo cinza-escuro, não é linha
    court[10, 4:16] = 255

    region = court_region(court)

    np.testing.assert_allclose(region, [[4, 10], [15, 10], [15, 10], [4, 10]])


def test_court_region_rejects_template_sem_linhas():
    with pytest.raises(ValueError, match="linha"):
        court_region(np.zeros((10, 10, 3), dtype=np.uint8))
