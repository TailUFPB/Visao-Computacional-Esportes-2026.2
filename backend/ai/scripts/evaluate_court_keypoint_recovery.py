#!/usr/bin/env python3
"""Bateria isolada de recuperacao de keypoints de quadra sem retreinamento."""

import argparse
import csv
import gc
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[1]
MODELS = (
    Path("models/pesos-modelos/rotacao-passada/points-detection/yolo26m-court-v4.pt"),
    Path("models/pesos-modelos/rotacao-passada/points-detection/yolo26m-court-v7.pt"),
    Path("models/pesos-modelos/rotacao-passada/points-detection/yolo26m-court-v8.pt"),
    Path("models/pesos-modelos/rotacao-passada/points-detection/yolo26m-court-v8a.pt"),
    Path("models/pesos-modelos/rotacao-passada/points-detection/yolo26l-court-v1a-teste.pt"),
)
HEADER_HEIGHT = 78
MARGIN = 12


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", help="Frame para os experimentos de imagem.")
    source.add_argument("--video", help="Video para o experimento de agregacao temporal.")
    parser.add_argument("--det-conf", type=float, default=0.10, help="Confianca minima da pose/quadra.")
    parser.add_argument("--kpt-conf", type=float, default=0.10, help="Confianca minima individual do keypoint.")
    parser.add_argument("--roi", type=int, nargs=4, metavar=("X1", "Y1", "X2", "Y2"), help="ROI manual da quadra.")
    parser.add_argument("--start-time", type=float, default=0.0, help="Inicio do video em segundos.")
    parser.add_argument("--num-frames", type=int, default=30, help="Numero de frames para agregacao temporal.")
    parser.add_argument("--frame-step", type=int, default=1, help="Intervalo entre frames temporais.")
    parser.add_argument(
        "--output-dir",
        default="outputs/court_keypoints/recovery_tests/lpb",
        help="Raiz dos resultados (padrao: outputs/court_keypoints/recovery_tests/lpb).",
    )
    parser.add_argument(
        "--experiments",
        nargs="+",
        choices=("baseline", "flip", "resolution", "flip_resolution", "threshold_split", "roi"),
        help="Executa apenas estes grupos; omitido executa a bateria completa de imagem.",
    )
    parser.add_argument("--resolution-sizes", type=int, nargs="+", choices=(640, 960, 1280), help="Subconjunto de resolucoes para `resolution`.")
    parser.add_argument("--flip-resolution-sizes", type=int, nargs="+", choices=(960, 1280), help="Subconjunto de resolucoes para `flip_resolution`.")
    parser.add_argument("--threshold-split-indices", type=int, nargs="+", choices=(1, 2, 3, 4), help="Subconjunto (1 a 4) das combinacoes de threshold_split.")
    parser.add_argument("--models", nargs="+", choices=tuple(path.stem for path in MODELS), help="Subconjunto de checkpoints; omitido executa todos.")
    return parser.parse_args()


def validate(args: argparse.Namespace) -> None:
    source = Path(args.image or args.video)
    if not source.is_file():
        raise FileNotFoundError(f"Fonte nao encontrada: {source}")
    for name, value in (("--det-conf", args.det_conf), ("--kpt-conf", args.kpt_conf)):
        if not 0 <= value <= 1:
            raise ValueError(f"{name} deve estar entre 0 e 1.")
    if args.roi and (args.roi[0] >= args.roi[2] or args.roi[1] >= args.roi[3]):
        raise ValueError("ROI invalida: esperado X1 < X2 e Y1 < Y2.")
    if args.num_frames < 1 or args.frame_step < 1:
        raise ValueError("--num-frames e --frame-step devem ser positivos.")


def model_paths(selected_models: list[str] | None = None) -> tuple[list[Path], list[str]]:
    available, errors = [], []
    for relative_path in MODELS:
        if selected_models and relative_path.stem not in selected_models:
            continue
        path = ROOT / relative_path
        if path.is_file():
            available.append(path)
        else:
            errors.append(f"Peso ausente: {relative_path}")
    return available, errors


def extract_keypoints(
    model: YOLO,
    image: np.ndarray,
    det_conf: float,
    kpt_conf: float,
    imgsz: int | None,
    flip: bool = False,
    roi: tuple[int, int, int, int] | None = None,
) -> list[tuple[float, float, int, float]]:
    """Usa a melhor pose e separa o filtro da pose do filtro de keypoints."""
    original_height, original_width = image.shape[:2]
    working = cv2.flip(image, 1) if flip else image
    x_offset = y_offset = 0
    if roi:
        x1, y1, x2, y2 = roi
        x1, x2 = max(0, x1), min(original_width, x2)
        y1, y2 = max(0, y1), min(original_height, y2)
        if x1 >= x2 or y1 >= y2:
            raise ValueError("ROI nao intersecta a imagem.")
        working = working[y1:y2, x1:x2]
        x_offset, y_offset = x1, y1

    kwargs = {"source": working, "conf": det_conf, "verbose": False}
    if imgsz is not None:
        kwargs["imgsz"] = imgsz
    results = model.predict(**kwargs)
    if not results or results[0].keypoints is None or results[0].boxes is None:
        return []
    if len(results[0].boxes) == 0 or len(results[0].keypoints.xy) == 0:
        return []

    best_idx = int(np.argmax(results[0].boxes.conf.cpu().numpy()))
    keypoints = results[0].keypoints
    coordinates = keypoints.xy[best_idx].cpu().numpy()
    confidences = (
        keypoints.conf[best_idx].cpu().numpy()
        if keypoints.conf is not None
        else np.ones(len(coordinates), dtype=float)
    )
    recovered = []
    for keypoint_id, ((x, y), confidence) in enumerate(zip(coordinates, confidences)):
        if confidence <= kpt_conf or (x <= 0 and y <= 0):
            continue
        x, y = float(x) + x_offset, float(y) + y_offset
        if flip:
            x = original_width - 1 - x
        recovered.append((x, y, keypoint_id, float(confidence)))
    return recovered


def annotate(
    image: np.ndarray,
    model_name: str,
    experiment: str,
    keypoints: list[tuple[float, float, int, float]],
    det_conf: float,
    kpt_conf: float,
    imgsz: int | None,
) -> np.ndarray:
    canvas = cv2.copyMakeBorder(image.copy(), HEADER_HEIGHT, 0, 0, 0, cv2.BORDER_CONSTANT, value=(25, 25, 25))
    for x, y, keypoint_id, confidence in keypoints:
        center = (int(round(x)), int(round(y)) + HEADER_HEIGHT)
        cv2.circle(canvas, center, 7, (0, 255, 0), -1, cv2.LINE_AA)
        cv2.circle(canvas, center, 9, (0, 80, 0), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"{keypoint_id}:{confidence:.2f}", (center[0] + 9, center[1] - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2, cv2.LINE_AA)
    cv2.putText(canvas, model_name, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(canvas, f"{experiment} | imgsz={imgsz or 'default'} | keypoints={len(keypoints)}", (12, 53), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(canvas, f"det_conf={det_conf:.2f} | kpt_conf={kpt_conf:.2f}", (12, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
    return canvas


def save_comparison(path: Path, panels: list[np.ndarray]) -> None:
    height = max(panel.shape[0] for panel in panels)
    width = max(panel.shape[1] for panel in panels)
    grid = np.full((2 * height + 3 * MARGIN, 3 * width + 4 * MARGIN, 3), 35, dtype=np.uint8)
    for index, panel in enumerate(panels):
        row, column = divmod(index, 3)
        y, x = MARGIN + row * (height + MARGIN), MARGIN + column * (width + MARGIN)
        grid[y : y + panel.shape[0], x : x + panel.shape[1]] = panel
    if not cv2.imwrite(str(path), grid):
        raise RuntimeError(f"Falha ao salvar {path}")


def write_keypoint_csv(path: Path, rows: list[dict[str, object]], completed_models: set[str] | None = None) -> None:
    fields = ["model", "experiment", "keypoint_id", "x", "y", "confidence", "det_conf", "kpt_conf", "imgsz"]
    existing = []
    if path.is_file():
        with path.open(newline="", encoding="utf-8") as file:
            existing = list(csv.DictReader(file))
    updated_models = completed_models or {str(row["model"]) for row in rows}
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows([row for row in existing if row["model"] not in updated_models])
        writer.writerows(rows)


def summary_row(model: str, experiment: str, imgsz: int | None, det_conf: float, kpt_conf: float, points: list[tuple[float, float, int, float]]) -> dict[str, object]:
    confidences = [point[3] for point in points]
    return {
        "model": model, "experiment": experiment, "imgsz": imgsz or "default",
        "det_conf": f"{det_conf:.2f}", "kpt_conf": f"{kpt_conf:.2f}", "num_keypoints": len(points),
        "mean_confidence": f"{np.mean(confidences):.6f}" if confidences else "",
        "median_confidence": f"{np.median(confidences):.6f}" if confidences else "",
        "min_confidence": f"{min(confidences):.6f}" if confidences else "",
        "max_confidence": f"{max(confidences):.6f}" if confidences else "",
    }


def run_image_experiments(args: argparse.Namespace, image: np.ndarray, output_dir: Path, paths: list[Path], errors: list[str]) -> list[dict[str, object]]:
    experiments = [("baseline", output_dir / "baseline", None, False, args.det_conf, args.kpt_conf, None)]
    resolution_sizes = args.resolution_sizes or (640, 960, 1280)
    flip_resolution_sizes = args.flip_resolution_sizes or (960, 1280)
    split_combinations = ((0.10, 0.10), (0.20, 0.10), (0.30, 0.10), (0.20, 0.20))
    if args.threshold_split_indices:
        split_combinations = tuple(split_combinations[index - 1] for index in args.threshold_split_indices)
    experiments += [(f"resolution_imgsz_{size}", output_dir / "resolution" / f"imgsz_{size}", size, False, args.det_conf, args.kpt_conf, None) for size in resolution_sizes]
    experiments += [("flip", output_dir / "flip", None, True, args.det_conf, args.kpt_conf, None)]
    experiments += [(f"flip_imgsz_{size}", output_dir / "flip_resolution" / f"imgsz_{size}", size, True, args.det_conf, args.kpt_conf, None) for size in flip_resolution_sizes]
    experiments += [(f"threshold_split_det_{det:.2f}_kpt_{kpt:.2f}", output_dir / "threshold_split" / f"det_{det:.2f}_kpt_{kpt:.2f}", None, False, det, kpt, None) for det, kpt in split_combinations]
    if args.roi:
        experiments.append(("roi", output_dir / "roi", None, False, args.det_conf, args.kpt_conf, tuple(args.roi)))

    if args.experiments:
        selected = set(args.experiments)
        experiments = [
            item for item in experiments
            if item[0] in selected
            or item[0].startswith("resolution_") and "resolution" in selected
            or item[0].startswith("flip_imgsz_") and "flip_resolution" in selected
            or item[0].startswith("threshold_split_") and "threshold_split" in selected
        ]

    summaries = []
    for experiment, directory, imgsz, flip, det_conf, kpt_conf, roi in experiments:
        directory.mkdir(parents=True, exist_ok=True)
        panels, rows = [], []
        print(f"\n[{experiment}] imgsz={imgsz or 'default'} det={det_conf:.2f} kpt={kpt_conf:.2f}")
        for weights in paths:
            model_name = weights.stem
            model = None
            try:
                model = YOLO(str(weights))
                points = extract_keypoints(model, image, det_conf, kpt_conf, imgsz, flip, roi)
                print(f"  {model_name}: {len(points)} keypoints")
                panel = annotate(image, model_name, experiment, points, det_conf, kpt_conf, imgsz)
                image_path = directory / f"{model_name}.jpg"
                if not cv2.imwrite(str(image_path), panel):
                    raise RuntimeError(f"Falha ao salvar {image_path}")
                panels.append(panel)
                for x, y, keypoint_id, confidence in points:
                    rows.append({"model": model_name, "experiment": experiment, "keypoint_id": keypoint_id, "x": f"{x:.6f}", "y": f"{y:.6f}", "confidence": f"{confidence:.6f}", "det_conf": f"{det_conf:.2f}", "kpt_conf": f"{kpt_conf:.2f}", "imgsz": imgsz or "default"})
                summaries.append(summary_row(model_name, experiment, imgsz, det_conf, kpt_conf, points))
            except Exception as error:  # um checkpoint ruim nao impede os demais
                message = f"{experiment} | {model_name}: {type(error).__name__}: {error}"
                print(f"  ERRO {message}")
                errors.append(message)
            finally:
                del model
                gc.collect()
        write_keypoint_csv(directory / "results.csv", rows, {path.stem for path in paths})
        saved_panels = [cv2.imread(str(directory / f"{path.stem}.jpg")) for path in MODELS]
        saved_panels = [panel for panel in saved_panels if panel is not None]
        if saved_panels:
            save_comparison(directory / "comparison.jpg", saved_panels)
    return summaries


def robust_aggregate(points_by_id: dict[int, list[tuple[float, float, float]]]) -> tuple[list[tuple[float, float, int, float]], list[dict[str, object]]]:
    aggregated, details = [], []
    for keypoint_id, samples in sorted(points_by_id.items()):
        values = np.asarray(samples, dtype=float)
        center = np.median(values[:, :2], axis=0)
        distances = np.linalg.norm(values[:, :2] - center, axis=1)
        median_distance = float(np.median(distances))
        mad = float(np.median(np.abs(distances - median_distance)))
        cutoff = median_distance + max(1.0, 3.0 * 1.4826 * mad)
        kept = values[distances <= cutoff]
        final_xy = np.median(kept[:, :2], axis=0)
        final_confidence = float(np.mean(kept[:, 2]))
        aggregated.append((float(final_xy[0]), float(final_xy[1]), keypoint_id, final_confidence))
        details.append({"keypoint_id": keypoint_id, "detections": len(samples), "kept_after_outlier_filter": len(kept), "mean_confidence": f"{final_confidence:.6f}", "median_x": f"{final_xy[0]:.6f}", "median_y": f"{final_xy[1]:.6f}", "mad_distance": f"{mad:.6f}"})
    return aggregated, details


def run_temporal(args: argparse.Namespace, output_dir: Path, paths: list[Path], errors: list[str]) -> list[dict[str, object]]:
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise RuntimeError(f"Nao foi possivel abrir o video: {args.video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(args.start_time * fps))
    frames = []
    while len(frames) < args.num_frames:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
        for _ in range(args.frame_step - 1):
            cap.read()
    cap.release()
    if not frames:
        raise RuntimeError("Nenhum frame foi lido para a agregacao temporal.")
    directory = output_dir / "temporal"
    directory.mkdir(parents=True, exist_ok=True)
    summaries, panels, standard_rows = [], [], []
    for weights in paths:
        model_name = weights.stem
        try:
            model = YOLO(str(weights))
            grouped: dict[int, list[tuple[float, float, float]]] = defaultdict(list)
            for frame in frames:
                for x, y, keypoint_id, confidence in extract_keypoints(model, frame, args.det_conf, args.kpt_conf, None):
                    grouped[keypoint_id].append((x, y, confidence))
            points, details = robust_aggregate(grouped)
            panel = annotate(frames[0], model_name, "temporal", points, args.det_conf, args.kpt_conf, None)
            image_path = directory / f"{model_name}.jpg"
            if not cv2.imwrite(str(image_path), panel):
                raise RuntimeError(f"Falha ao salvar {image_path}")
            panels.append(panel)
            summaries.append(summary_row(model_name, "temporal", None, args.det_conf, args.kpt_conf, points))
            for x, y, keypoint_id, confidence in points:
                standard_rows.append({"model": model_name, "experiment": "temporal", "keypoint_id": keypoint_id, "x": f"{x:.6f}", "y": f"{y:.6f}", "confidence": f"{confidence:.6f}", "det_conf": f"{args.det_conf:.2f}", "kpt_conf": f"{args.kpt_conf:.2f}", "imgsz": "default"})
            with (directory / f"{model_name}_aggregation.json").open("w", encoding="utf-8") as file:
                json.dump(details, file, indent=2)
            print(f"[temporal] {model_name}: {len(points)} keypoints agregados de {len(frames)} frames")
        except Exception as error:
            errors.append(f"temporal | {model_name}: {type(error).__name__}: {error}")
    write_keypoint_csv(directory / "results.csv", standard_rows)
    if panels:
        save_comparison(directory / "comparison.jpg", panels)
    return summaries


def write_summaries(output_dir: Path, summaries: list[dict[str, object]], errors: list[str], args: argparse.Namespace) -> None:
    directory = output_dir / "summaries"
    directory.mkdir(parents=True, exist_ok=True)
    fields = ["model", "experiment", "imgsz", "det_conf", "kpt_conf", "num_keypoints", "mean_confidence", "median_confidence", "min_confidence", "max_confidence"]
    summary_path = directory / "all_results.csv"
    existing = []
    if summary_path.is_file():
        with summary_path.open(newline="", encoding="utf-8") as file:
            existing = list(csv.DictReader(file))
    all_rows = {
        (row["model"], row["experiment"], str(row["imgsz"]), str(row["det_conf"]), str(row["kpt_conf"])): row
        for row in existing
    }
    for row in summaries:
        all_rows[(row["model"], row["experiment"], str(row["imgsz"]), str(row["det_conf"]), str(row["kpt_conf"]))] = row
    merged_summaries = sorted(all_rows.values(), key=lambda row: (row["experiment"], row["model"]))
    with summary_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(merged_summaries)
    experiments = ", ".join(sorted({str(row["experiment"]) for row in merged_summaries}))
    with (directory / "README.md").open("w", encoding="utf-8") as file:
        file.write("# Recovery tests\n\n")
        file.write(f"Experimentos registrados: {experiments}.\n\n")
        file.write("Cada pasta de experimento contem `comparison.jpg` e `results.csv`; `all_results.csv` contem o resumo por modelo/combinacao.\n\n")
        file.write("A avaliacao de correcao geometrica e manual; este experimento nao seleciona um modelo vencedor.\n")
        if errors:
            file.write("\n## Erros\n\n" + "\n".join(f"- {error}" for error in errors) + "\n")


def main() -> None:
    args = parse_args()
    validate(args)
    output_dir = ROOT / args.output_dir
    paths, errors = model_paths(args.models)
    for error in errors:
        print(f"ERRO: {error}")
    if not paths:
        raise FileNotFoundError("Nenhum peso solicitado foi encontrado.")
    output_dir.mkdir(parents=True, exist_ok=True)
    if args.image:
        image = cv2.imread(args.image)
        if image is None:
            raise RuntimeError(f"Nao foi possivel ler a imagem: {args.image}")
        summaries = run_image_experiments(args, image, output_dir, paths, errors)
    else:
        summaries = run_temporal(args, output_dir, paths, errors)
    write_summaries(output_dir, summaries, errors, args)
    print(f"\nResultados: {output_dir}")
    print(f"Resumo: {output_dir / 'summaries' / 'all_results.csv'}")
    if errors:
        print(f"Erros/incompatibilidades: {len(errors)} (detalhes em summaries/README.md)")


if __name__ == "__main__":
    main()
