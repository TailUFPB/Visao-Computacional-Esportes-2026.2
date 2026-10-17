"""Testes do caminho recomendado: template -> cliques sintéticos -> H -> avaliação e refino."""

import json

import cv2
import numpy as np
import pytest

from court_homography import (
    CalibrationObservations,
    CameraGuard,
    HalfCourtModel,
    evaluate_holdout,
    line_residuals_cm,
    load_calibration,
    pixels_to_meters,
    refine_with_lines,
    resolve_template,
    solve_homography,
)

# Câmera sintética: H_true leva metros -> pixels de uma imagem 1280x720
H_TRUE_M_TO_PX = np.array([[48.0, 9.0, 260.0], [2.0, -22.0, 640.0], [0.0, 0.012, 1.0]])
H_TRUE_PX_TO_M = np.linalg.inv(H_TRUE_M_TO_PX)
IMAGE_SIZE = (1280, 720)


def to_px(points_m):
    pts = np.asarray(points_m, dtype=np.float64).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(pts, H_TRUE_M_TO_PX).reshape(-1, 2)


def synthetic_observations(court: HalfCourtModel) -> CalibrationObservations:
    point_ids = [2, 3, 6, 7, 10]
    points = {i: tuple(to_px([court.keypoints_m[i]])[0]) for i in point_ids}
    p1, p2 = court.lines_m["linha de fundo"]
    line = [tuple(p) for p in to_px([np.add(p1, (3, 0)), np.add(p1, (11, 0))])]
    arc = [tuple(p) for p in to_px(court.arc_polyline_m("arco de 2 pontos", samples=5)[1:4])]
    return CalibrationObservations(points=points, lines={"linha de fundo": line}, arcs={"arco de 2 pontos": arc})


def render_court(court: HalfCourtModel) -> np.ndarray:
    """Desenha as linhas brancas da quadra numa imagem escura, como a câmera veria."""
    image = np.full((IMAGE_SIZE[1], IMAGE_SIZE[0], 3), 60, np.uint8)
    for polyline in court.court_lines_m():
        pts = to_px(polyline).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(image, [pts], False, (255, 255, 255), 3, cv2.LINE_AA)
    return image


def test_builtin_and_legacy_template_paths_resolve():
    assert resolve_template("fiba").name == "court_3x3_fiba.json"
    assert resolve_template("assets/court_3x3_half.json").name == "court_3x3_half.json"
    with pytest.raises(FileNotFoundError):
        resolve_template("nao_existe.json")


def test_solve_homography_recovers_synthetic_camera():
    court = HalfCourtModel("fiba", px_per_m=20.0)
    result = solve_homography(synthetic_observations(court), court)

    probe_m = np.array([[1.0, 1.0], [7.5, 5.0], [13.0, 9.0]])
    recovered = pixels_to_meters(result.H, to_px(probe_m), court.px_per_m)

    assert result.rms_m < 1e-3
    np.testing.assert_allclose(recovered, probe_m, atol=1e-3)


def test_load_calibration_reads_json_with_court_template(tmp_path):
    court = HalfCourtModel("fiba")
    data = {"court_template": "assets/court_3x3_fiba.json", **synthetic_observations(court).to_json()}
    path = tmp_path / "jogo.json"
    path.write_text(json.dumps(data), encoding="utf-8")

    result, loaded_court = load_calibration(path)

    assert loaded_court.length_m == 11.0
    assert result.rms_m < 1e-3


def test_too_few_constraints_is_rejected():
    court = HalfCourtModel("fiba")
    obs = CalibrationObservations(points={2: (10.0, 10.0), 3: (50.0, 12.0)})
    with pytest.raises(ValueError, match="Poucos dados"):
        solve_homography(obs, court)


def test_evaluate_holdout_reports_errors_in_meters():
    truth = np.array([[2.0, 2.0], [8.0, 4.0]])
    # H "errada" por 10 cm em x
    H_wrong = np.array([[1.0, 0.0, 0.1], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]) @ H_TRUE_PX_TO_M

    report = evaluate_holdout(H_wrong, to_px(truth), truth, names=["a", "b"])

    np.testing.assert_allclose(report.errors_m, [0.1, 0.1], atol=1e-5)
    assert report.summary()["count"] == 2


def test_refine_with_lines_fixes_a_perturbed_homography():
    court = HalfCourtModel("fiba")
    image = render_court(court)
    nudge = np.array([[1.0, 0.0, 0.25], [0.0, 1.0, -0.20], [0.0, 0.0, 1.0]])  # ~30 cm de erro
    H_start = nudge @ H_TRUE_PX_TO_M

    before = line_residuals_cm(H_start, image, court, window_m=0.6)["median_cm"]
    H_refined = refine_with_lines(H_start, image, court)
    after = line_residuals_cm(H_refined, image, court)["median_cm"]

    assert after < before
    assert after < 5.0


def test_camera_guard_accepts_same_view_and_rejects_other_view():
    rng = np.random.default_rng(0)
    reference = (rng.random((360, 640)) * 255).astype(np.uint8)
    reference = cv2.GaussianBlur(reference, (3, 3), 0)
    guard = CameraGuard(reference, scoreboard=None)

    infos = [guard.estimate(reference)[1] for _ in range(3)]
    assert infos[-1]["valid"]

    _, info = guard.estimate(np.zeros_like(reference))
    assert not info["valid"]
