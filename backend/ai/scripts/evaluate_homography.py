"""Avalia homografias com pontos de referência independentes, em metros.

O JSON de calibração contém correspondências usadas para estimar H. O JSON de
referência contém pontos de teste que não podem aparecer na calibração. As
quatro coordenadas do template definem como os pixels de destino viram metros.
"""

import argparse
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np


def _points_by_id(
    data: dict[str, Any], primary: str, alternate: str
) -> dict[int, np.ndarray]:
    values = data.get(primary, data.get(alternate))
    if not isinstance(values, list):
        raise ValueError(f"JSON de calibração sem '{primary}' ou '{alternate}'.")
    result: dict[int, np.ndarray] = {}
    for point in values:
        try:
            point_id = int(point["id"])
            if "x" in point and "y" in point:
                xy = [float(point["x"]), float(point["y"])]
            else:
                xy = [float(point["u"]), float(point["v"])]
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"Ponto inválido em '{primary}': {point!r}") from error
        if point_id in result:
            raise ValueError(f"ID duplicado {point_id} em '{primary}'.")
        if not np.isfinite(xy).all():
            raise ValueError(f"Coordenada não finita no ponto {point_id}.")
        result[point_id] = np.asarray(xy, dtype=np.float64)
    return result


def homography_from_calibration(path: Path) -> np.ndarray:
    with path.open(encoding="utf-8") as file:
        data = json.load(file)

    saved = data.get("homography_matrix")
    if saved is not None:
        matrix = np.asarray(saved, dtype=np.float64)
        if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
            raise ValueError(f"Matriz homography_matrix inválida em {path}.")
        return matrix

    source = _points_by_id(data, "pontos_original", "src_homo")
    target = _points_by_id(data, "pontos_target", "dst_homo")
    if source.keys() != target.keys():
        raise ValueError(f"{path}: IDs dos pontos de origem e destino não correspondem.")
    common = sorted(source)
    if len(common) < 4:
        raise ValueError(f"{path}: são necessários ao menos quatro pares de pontos.")
    src = np.asarray([source[key] for key in common], dtype=np.float32)
    dst = np.asarray([target[key] for key in common], dtype=np.float32)
    matrix, inliers = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
    if matrix is None or inliers is None or not np.isfinite(matrix).all():
        raise ValueError(f"Não foi possível calcular H a partir de {path}.")
    if int(inliers.sum()) < 4:
        raise ValueError(f"H de {path} reteve menos de quatro inliers.")
    return matrix


def _validate_references(data: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, list[str]]:
    entries = data.get("references")
    if not isinstance(entries, list) or not entries:
        raise ValueError("O arquivo de referência precisa ter uma lista 'references' não vazia.")
    src, world, names = [], [], []
    for index, item in enumerate(entries, start=1):
        try:
            image_xy = np.asarray(item["image_px"], dtype=np.float64)
            court_xy = np.asarray(item["court_m"], dtype=np.float64)
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"Referência {index} precisa de image_px e court_m.") from error
        if image_xy.shape != (2,) or court_xy.shape != (2,):
            raise ValueError(f"Referência {index}: image_px/court_m devem ser pares [x, y].")
        if not np.isfinite(image_xy).all() or not np.isfinite(court_xy).all():
            raise ValueError(f"Referência {index} contém coordenadas não finitas.")
        src.append(image_xy)
        world.append(court_xy)
        names.append(str(item.get("name", index)))
    return np.asarray(src, dtype=np.float64), np.asarray(world, dtype=np.float64), names


def evaluate(
    calibration_path: Path,
    references: dict[str, Any],
) -> dict[str, Any]:
    source_points, truth_m, names = _validate_references(references)
    source_size = references.get("source_size_px")
    if source_size is not None:
        size = np.asarray(source_size, dtype=np.float64)
        if size.shape != (2,) or not np.isfinite(size).all() or np.any(size <= 0):
            raise ValueError("source_size_px deve ser [largura, altura] positiva.")
        if np.any(source_points < 0) or np.any(source_points > size - 1):
            raise ValueError("Há referências image_px fora de source_size_px.")

    # Se a calibração veio do mesmo frame, impeça a reutilização literal de
    # correspondências de treino como referências de validação.
    if references.get("source_image"):
        with calibration_path.open(encoding="utf-8") as file:
            calibration_data = json.load(file)
        calibration_image = calibration_data.get("imagem_original")
        metadata = calibration_data.get("metadata", {})
        calibration_image = calibration_image or metadata.get("source_image")
        if calibration_image and Path(str(calibration_image)).name == Path(
            str(references["source_image"])
        ).name:
            key = "pontos_original" if "pontos_original" in calibration_data else "src_homo"
            alternate = "src_homo" if key != "src_homo" else "pontos_original"
            training_points = _points_by_id(calibration_data, key, alternate)
            for point in source_points:
                if any(
                    np.linalg.norm(point - train_point) < 0.5
                    for train_point in training_points.values()
                ):
                    raise ValueError(
                        "Referência coincide com um ponto de calibração no mesmo frame; "
                        "use um ponto independente."
                    )

    target_corners = np.asarray(references.get("target_court_corners_px"), dtype=np.float32)
    world_corners = np.asarray(references.get("court_corners_m"), dtype=np.float32)
    if target_corners.shape != (4, 2) or world_corners.shape != (4, 2):
        raise ValueError(
            "O JSON de referência precisa definir quatro target_court_corners_px "
            "e os court_corners_m correspondentes, em ordem."
        )
    if not np.isfinite(target_corners).all() or not np.isfinite(world_corners).all():
        raise ValueError("As coordenadas dos cantos da quadra precisam ser finitas.")
    if (
        len(np.unique(target_corners, axis=0)) != 4
        or len(np.unique(world_corners, axis=0)) != 4
    ):
        raise ValueError("Os quatro cantos da quadra precisam ser distintos.")
    try:
        pixel_to_meter = cv2.getPerspectiveTransform(target_corners, world_corners)
    except cv2.error as error:
        raise ValueError("Os cantos não definem uma transformação template→metros válida.") from error
    if abs(np.linalg.det(pixel_to_meter)) < 1e-12:
        raise ValueError("Os cantos do template não definem uma transformação válida.")

    image_to_target = homography_from_calibration(calibration_path)
    projected_target = cv2.perspectiveTransform(
        source_points.astype(np.float32).reshape(-1, 1, 2), image_to_target
    ).reshape(-1, 2)
    projected_world = cv2.perspectiveTransform(
        projected_target.astype(np.float32).reshape(-1, 1, 2), pixel_to_meter
    ).reshape(-1, 2)
    if not np.isfinite(projected_world).all():
        raise ValueError(f"A homografia de {calibration_path} gerou projeção não finita.")

    errors = np.linalg.norm(projected_world - truth_m, axis=1)
    return {
        "calibration": str(calibration_path),
        "source_image": references.get("source_image"),
        "source_frame_index": references.get("source_frame_index"),
        "coordinate_space": references.get("coordinate_space", "raw"),
        "reference_count": int(len(errors)),
        "error_m": {
            "mean": float(errors.mean()),
            "median": float(np.median(errors)),
            "rmse": float(np.sqrt(np.mean(errors**2))),
            "p90": float(np.percentile(errors, 90)),
            "max": float(errors.max()),
        },
        "points": [
            {
                "name": names[index],
                "projected_m": projected_world[index].round(4).tolist(),
                "reference_m": truth_m[index].round(4).tolist(),
                "error_m": round(float(errors[index]), 4),
            }
            for index in range(len(errors))
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--references", required=True, type=Path, help="JSON de pontos independentes."
    )
    parser.add_argument(
        "--calibration", required=True, type=Path, help="JSON da calibração atual."
    )
    parser.add_argument(
        "--compare", type=Path, help="Segunda calibração para comparação pareada."
    )
    parser.add_argument(
        "--compare-references",
        type=Path,
        help="Referências no segundo sistema de pixels (ex.: imagem undistort).",
    )
    args = parser.parse_args()

    with args.references.open(encoding="utf-8") as file:
        references = json.load(file)
    reports = [evaluate(args.calibration, references)]
    if args.compare:
        compare_references = references
        if args.compare_references:
            with args.compare_references.open(encoding="utf-8") as file:
                compare_references = json.load(file)
        if args.compare_references:
            _, baseline_truth, baseline_names = _validate_references(references)
            _, compare_truth, compare_names = _validate_references(compare_references)
            if baseline_names != compare_names or not np.allclose(baseline_truth, compare_truth):
                raise ValueError(
                    "--compare-references precisa manter os mesmos nomes e coordenadas "
                    "court_m das referências baseline."
                )
        reports.append(evaluate(args.compare, compare_references))
    elif args.compare_references:
        parser.error("--compare-references requer --compare.")
    print(
        json.dumps(
            {"scenario": references.get("scenario", "unspecified"), "results": reports},
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
