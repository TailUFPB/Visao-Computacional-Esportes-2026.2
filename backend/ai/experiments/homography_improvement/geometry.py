"""Explicit camera -> nominal court metres, independent line/arc checks."""
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/issue-20/improved"
ANNOTATIONS = json.loads((Path(__file__).parent / "annotations.json").read_text())


def project(points, h):
    return cv2.perspectiveTransform(np.asarray(points, np.float32).reshape(-1, 1, 2), h).reshape(-1, 2)


def matrices(scene):
    data = ANNOTATIONS[scene]
    src = np.float32([p["image_px"] for p in data["training"]])
    dst = np.float32([p["court_m"] for p in data["training"]])
    improved = cv2.getPerspectiveTransform(src, dst)
    raw = json.loads((ROOT / f"assets/homografia_{'lpb' if scene == 'indoor' else 'outdoor'}_refinada.json").read_text())
    old = np.asarray(raw["homography_matrix"], np.float64)
    if scene == "outdoor":
        old = old @ np.diag([3., 3., 1.])
    pixel_world = cv2.getPerspectiveTransform(
        np.float32([[630, 10], [630, 357], [320, 357], [320, 10]]),
        np.float32([[0, 0], [15, 0], [15, data["depth_m"]], [0, data["depth_m"]]]),
    )
    return pixel_world @ old, improved


def court_curves(depth):
    result = [np.array([[0, 0], [15, 0], [15, depth], [0, depth], [0, 0]]),
              np.array([[5.05, 0], [5.05, 5.8], [9.95, 5.8], [9.95, 0]])]
    for x, y, r, a, b in [(7.5, 1.575, 6.75, 0, np.pi),
                           (7.5, 5.8, 1.8, 0, 2*np.pi),
                           (7.5, 1.575, 1.25, 0, np.pi)]:
        t = np.linspace(a, b, 180)
        result.append(np.c_[x + r*np.cos(t), y + r*np.sin(t)])
    return result


def validation(scene, h):
    data = ANNOTATIONS[scene]
    pixel_errors, metre_errors, details = [], [], []
    inv = np.linalg.inv(h)
    for line in data["validation_lines"]:
        axis, value = line["axis"], line["value"]
        points = np.float32(line["image_px"])
        world = project(points, h)
        metric = np.abs(world[:, axis] - value)
        l = np.array([float(axis == 0), float(axis == 1), -value])
        image_line = h.T @ l
        pix = np.abs(np.c_[points, np.ones(len(points))] @ image_line) / np.linalg.norm(image_line[:2])
        pixel_errors.extend(pix); metre_errors.extend(metric)
        details.append({"name": line["name"], "px": pix.tolist(), "nominal_m": metric.tolist()})
    for arc in data["validation_arcs"]:
        points = np.float32(arc["image_px"])
        world = project(points, h)
        center = np.array(arc["center_m"])
        metric = np.abs(np.linalg.norm(world-center, axis=1) - arc["radius_m"])
        theta = np.linspace(0, 2*np.pi, 4000)
        curve = project(center + arc["radius_m"] * np.c_[np.cos(theta), np.sin(theta)], inv)
        pix = np.array([np.linalg.norm(curve-p, axis=1).min() for p in points])
        pixel_errors.extend(pix); metre_errors.extend(metric)
        details.append({"name": arc["name"], "px": pix.tolist(), "nominal_m": metric.tolist()})
    return {"reference_count": len(pixel_errors), "mean_px": float(np.mean(pixel_errors)),
            "p90_px": float(np.percentile(pixel_errors, 90)), "max_px": float(np.max(pixel_errors)),
            "mean_nominal_m": float(np.mean(metre_errors)), "details": details}


def render_overlay(scene, h, filename):
    frame = cv2.imread(str(OUT / scene / "images/median.png"))
    mask = np.zeros(frame.shape[:2], np.uint8)
    for curve in court_curves(ANNOTATIONS[scene]["depth_m"]):
        p = project(curve, np.linalg.inv(h))
        if np.isfinite(p).all() and np.abs(p).max() < 1e6:
            cv2.polylines(mask, [p.astype(np.int32)], False, 255, 1, cv2.LINE_AA)
    frame[mask > 0] = (0, 255, 255)
    for point in ANNOTATIONS[scene]["training"]:
        cv2.circle(frame, tuple(map(int, point["image_px"])), 4, (0, 200, 0), -1)
    for line in ANNOTATIONS[scene]["validation_lines"] + ANNOTATIONS[scene]["validation_arcs"]:
        for p in line["image_px"]:
            cv2.circle(frame, tuple(map(int, p)), 3, (255, 0, 255), -1)
    cv2.imwrite(str(OUT / scene / "images" / filename), frame)


if __name__ == "__main__":
    for scene in ANNOTATIONS:
        baseline, improved = matrices(scene)
        report = {"dimension_note": ANNOTATIONS[scene]["dimension_note"],
                  "baseline": validation(scene, baseline), "improved": validation(scene, improved)}
        print(scene, json.dumps({k: v for k, v in report.items() if k != "dimension_note"}, indent=2))
        (OUT / scene / "metrics/geometry.json").write_text(json.dumps(report, indent=2))
        (OUT / scene / "config/camera_to_world.json").write_text(json.dumps({"matrix": improved.tolist(),
             "source_size_px": [640,360] if scene == "indoor" else [1280,720],
             "units": "nominal_m", "width_m": 15, "depth_m": ANNOTATIONS[scene]["depth_m"],
             "annotations": str(Path(__file__).parent / "annotations.json")}, indent=2))
        render_overlay(scene, baseline, "geometry_before.png")
        render_overlay(scene, improved, "geometry_after.png")
