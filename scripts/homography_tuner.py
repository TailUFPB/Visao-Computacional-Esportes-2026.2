"""Refinamento visual de uma homografia manual com uma única matriz 3x3."""

import argparse
import copy
import json
import sys
from pathlib import Path

import cv2
import numpy as np


WINDOW_NAME = "Homography tuner - LPB"
INFO_PANEL_WIDTH = 430
POINT_PICK_RADIUS = 14
PANE_WIDTH = 840
PANE_HEIGHT = 300
SOURCE_PANE_HEIGHT = 560
SOURCE_SIDE_MARGIN = 80
SOURCE_TOP_MARGIN = 60
SOURCE_BOTTOM_MARGIN = 180
PANE_GAP = 8
TITLE_HEIGHT = 28
CAGE_HANDLE_RADIUS = 14
CAGE_EDGE_RADIUS = 10


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Cria ou refina visualmente uma homografia manual."
    )
    parser.add_argument("--image", required=True, help="Imagem da câmera.")
    parser.add_argument("--background", required=True, help="Template da quadra.")
    parser.add_argument(
        "--points-json",
        help="JSON de pontos existente; omita para iniciar uma calibração nova.",
    )
    parser.add_argument(
        "--output-json",
        required=True,
        help="Destino do JSON refinado.",
    )
    return parser.parse_args()


def require_image(path: Path, label: str) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(f"{label} não encontrada: {path}")
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"Não foi possível carregar {label.lower()}: {path}")
    return image


class HomographyTuner:
    def __init__(
        self,
        image_path: Path,
        background_path: Path,
        points_path: Path | None,
        output_path: Path,
    ) -> None:
        self.image_path = image_path
        self.background_path = background_path
        self.points_path = points_path
        self.fresh_calibration = points_path is None
        self.output_path = output_path

        self.image = require_image(image_path, "Imagem original")
        self.background = require_image(background_path, "Background")

        if points_path is None:
            if output_path.exists():
                raise ValueError(
                    f"O JSON de saída já existe: {output_path}. "
                    "Passe --points-json para continuar uma calibração existente."
                )
            source_height, source_width = self.image.shape[:2]
            target_height, target_width = self.background.shape[:2]
            source_corners = [
                (0, 0), (source_width - 1, 0),
                (source_width - 1, source_height - 1), (0, source_height - 1),
            ]
            target_corners = [
                (0, 0), (target_width - 1, 0),
                (target_width - 1, target_height - 1), (0, target_height - 1),
            ]
            self.input_data = {
                "imagem_original": str(image_path.resolve()),
                "imagem_target": str(background_path.resolve()),
                "pontos_original": [
                    {"id": index, "x": x, "y": y}
                    for index, (x, y) in enumerate(source_corners, 1)
                ],
                "pontos_target": [
                    {"id": index, "x": x, "y": y}
                    for index, (x, y) in enumerate(target_corners, 1)
                ],
            }
        else:
            if not points_path.is_file():
                raise FileNotFoundError(f"JSON de pontos não encontrado: {points_path}")
            with points_path.open("r", encoding="utf-8") as file:
                self.input_data = json.load(file)
            saved_target = self.input_data.get("imagem_target")
            if saved_target is None or Path(saved_target).resolve() != background_path.resolve():
                raise ValueError(
                    "O JSON de pontos foi criado para outro background. "
                    "Use o target correspondente ou omita --points-json "
                    "para iniciar uma calibração nova sem a H antiga."
                )

        self.point_ids, self.source_points, self.target_points = self._load_points()
        self.initial_point_ids = self.point_ids.copy()
        self.initial_target_points = self.target_points.copy()
        self.next_point_id = max(self.point_ids, default=0) + 1
        self.initial_next_point_id = self.next_point_id

        self.homography: np.ndarray | None = None
        self.target_to_camera: np.ndarray | None = None
        self.target_anchors = np.empty((0, 2), dtype=np.float32)
        self.camera_anchors = np.empty((0, 2), dtype=np.float32)
        self.inliers = np.zeros(len(self.point_ids), dtype=bool)
        self.errors = np.full(len(self.point_ids), np.inf, dtype=np.float64)
        self.mean_error = float("inf")
        self.mean_inlier_error = float("inf")
        self.save_consistency_error = float("inf")
        self.save_consistency_reason: str | None = "homography not initialized"

        self.mode = "A"
        self.edit_mode = "projection"
        self.opacity = 0.55
        self.overlay_enabled = True
        self.layout = "vertical"
        self.selected_index: int | None = None
        self.selected_space: str | None = None
        self.drag_snapshot_taken = False
        self.drag_applied = False
        self.focused_index: int | None = None
        self.hovered_index: int | None = None
        self.hovered_space: str | None = None
        self.adding_stage: str | None = None
        self.pending_source_point: np.ndarray | None = None
        self.cage_hover: dict[str, object] | None = None
        self.cage_drag: dict[str, object] | None = None
        self.undo_stack: list[dict[str, object]] = []
        self.viewports = {
            "source": {
                "zoom": 1.0,
                "center": self._source_fit_center(PANE_WIDTH, SOURCE_PANE_HEIGHT),
            },
            "target": {
                "zoom": 1.0,
                "center": np.array(
                    [
                        self.background.shape[1] / 2.0,
                        self.background.shape[0] / 2.0,
                    ],
                    dtype=np.float64,
                ),
            },
        }
        self.pane_rects: dict[str, tuple[int, int, int, int]] = {}
        self.pane_scales: dict[str, float] = {}
        self.panning_space: str | None = None
        self.pan_last: tuple[int, int] | None = None
        self.zoom_space = "source"
        self.dirty = True
        self.status_message = "PROJECTION: arraste canto ou aresta da cage amarela."

        self.background_edges = self._make_background_edges()
        self._initialise_projection()
        self.initial_source_points = self.source_points.copy()
        self.initial_homography = self.homography.copy()
        self.initial_target_to_camera = self.target_to_camera.copy()
        self.initial_target_anchors = self.target_anchors.copy()
        self.initial_camera_anchors = self.camera_anchors.copy()

    def _load_points(self) -> tuple[list[int], np.ndarray, np.ndarray]:
        try:
            original = self.input_data["pontos_original"]
            target = self.input_data["pontos_target"]
        except KeyError as error:
            raise ValueError(
                "O JSON precisa conter 'pontos_original' e 'pontos_target'."
            ) from error

        original_ids = [int(point["id"]) for point in original]
        target_ids = [int(point["id"]) for point in target]
        if len(set(original_ids)) != len(original_ids):
            raise ValueError("IDs duplicados em 'pontos_original'.")
        if len(set(target_ids)) != len(target_ids):
            raise ValueError("IDs duplicados em 'pontos_target'.")
        if set(original_ids) != set(target_ids):
            missing_source = sorted(set(target_ids) - set(original_ids))
            missing_target = sorted(set(original_ids) - set(target_ids))
            raise ValueError(
                "Os pares src/dst possuem IDs diferentes: "
                f"sem src={missing_source}, sem dst={missing_target}."
            )

        original_by_id = {int(point["id"]): point for point in original}
        target_by_id = {int(point["id"]): point for point in target}
        point_ids = sorted(original_by_id)
        if len(point_ids) < 4:
            raise ValueError("São necessárias ao menos quatro correspondências.")

        source_points = np.array(
            [
                [original_by_id[point_id]["x"], original_by_id[point_id]["y"]]
                for point_id in point_ids
            ],
            dtype=np.float32,
        )
        target_points = np.array(
            [
                [target_by_id[point_id]["x"], target_by_id[point_id]["y"]]
                for point_id in point_ids
            ],
            dtype=np.float32,
        )
        if not np.isfinite(source_points).all() or not np.isfinite(target_points).all():
            raise ValueError("Os pontos src/dst precisam conter coordenadas finitas.")
        target_height, target_width = self.background.shape[:2]
        if np.any(target_points < 0) or np.any(
            target_points > np.array([target_width - 1, target_height - 1])
        ):
            raise ValueError("O JSON contém pontos fora das dimensões do background.")
        return point_ids, source_points, target_points

    def _make_background_edges(self) -> np.ndarray:
        gray = cv2.cvtColor(self.background, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (3, 3), 0)
        edges = cv2.Canny(gray, 50, 150)
        colored = np.zeros_like(self.background)
        colored[edges > 0] = (0, 255, 255)
        return colored

    def _default_target_anchors(self) -> np.ndarray:
        """Âncoras interiores do target carregado, sem supor quadra completa."""
        height, width = self.background.shape[:2]
        return np.array(
            [
                [width * 0.05, height * 0.05],
                [width * 0.95, height * 0.05],
                [width * 0.95, height * 0.95],
                [width * 0.05, height * 0.95],
            ],
            dtype=np.float32,
        )

    @staticmethod
    def _normalise_matrix(matrix: np.ndarray | None) -> np.ndarray | None:
        if matrix is None or matrix.shape != (3, 3) or not np.isfinite(matrix).all():
            return None
        scale = float(matrix[2, 2])
        if abs(scale) < np.finfo(np.float64).eps:
            scale = float(np.max(np.abs(matrix)))
        if abs(scale) < np.finfo(np.float64).eps:
            return None
        return matrix.astype(np.float64) / scale

    @staticmethod
    def _valid_cage(points: np.ndarray) -> bool:
        points = np.asarray(points, dtype=np.float32).reshape(-1, 2)
        return len(points) == 4 and bool(np.isfinite(points).all())

    def _set_projection(
        self,
        target_to_camera: np.ndarray,
        target_anchors: np.ndarray | None = None,
        camera_anchors: np.ndarray | None = None,
    ) -> bool:
        projection = self._normalise_matrix(target_to_camera)
        if projection is None:
            return False
        try:
            homography = self._normalise_valid_homography(np.linalg.inv(projection))
        except np.linalg.LinAlgError:
            return False
        if homography is None:
            return False

        anchors_target = (
            self.target_anchors
            if target_anchors is None
            else np.asarray(target_anchors, dtype=np.float32).reshape(-1, 2)
        )
        if len(anchors_target) != 4 or not self._valid_cage(anchors_target):
            return False
        projected_anchors = cv2.perspectiveTransform(
            anchors_target.reshape(-1, 1, 2), projection
        ).reshape(-1, 2)
        if camera_anchors is not None:
            requested = np.asarray(camera_anchors, dtype=np.float32).reshape(-1, 2)
            if len(requested) != 4 or not np.allclose(
                projected_anchors, requested, atol=0.05
            ):
                return False
        if not self._valid_cage(projected_anchors):
            return False

        candidate_projection = self._normalise_matrix(np.linalg.inv(homography))
        if candidate_projection is None:
            return False
        candidate_camera_anchors = cv2.perspectiveTransform(
            anchors_target.reshape(-1, 1, 2), candidate_projection
        ).reshape(-1, 2)
        candidate_source_points = cv2.perspectiveTransform(
            self.target_points.reshape(-1, 1, 2), candidate_projection
        ).reshape(-1, 2)
        if not (
            np.isfinite(candidate_camera_anchors).all()
            and np.isfinite(candidate_source_points).all()
        ):
            return False

        self.homography = homography
        self.target_to_camera = candidate_projection
        self.target_anchors = anchors_target.astype(np.float32)
        self.camera_anchors = candidate_camera_anchors.astype(np.float32)
        self.source_points = candidate_source_points.astype(np.float32)
        self._update_metrics(self.homography)
        return True

    def _set_camera_anchors(self, camera_anchors: np.ndarray) -> bool:
        """Resolve G dos quatro anchors; os pontos antigos não determinam H."""
        candidate = np.asarray(camera_anchors, dtype=np.float32).reshape(4, 2)
        if not self._valid_cage(candidate):
            return False
        try:
            projection = cv2.getPerspectiveTransform(self.target_anchors, candidate)
        except cv2.error:
            return False
        projection = self._normalise_matrix(projection)
        if projection is None:
            return False
        try:
            homography = np.linalg.inv(projection)
        except np.linalg.LinAlgError:
            return False
        if not self.is_valid_homography(homography):
            return False
        source_points = cv2.perspectiveTransform(
            self.target_points.reshape(-1, 1, 2), projection
        ).reshape(-1, 2)
        if not np.isfinite(source_points).all():
            return False

        self.camera_anchors = candidate.copy()
        self.target_to_camera = projection
        self.homography = homography
        self.source_points = source_points.astype(np.float32)
        self._update_metrics(homography)
        return True

    def _initialise_projection(self) -> None:
        saved_matrix = self.input_data.get("homography_matrix")
        mask = None
        if saved_matrix is not None:
            initial_homography = self._normalise_valid_homography(
                np.asarray(saved_matrix, dtype=np.float64)
            )
        else:
            initial_homography, mask = cv2.findHomography(
                self.source_points, self.target_points, cv2.RANSAC, 5.0
            )
            initial_homography = self._normalise_valid_homography(initial_homography)
        if initial_homography is None:
            raise ValueError("O JSON nao fornece uma homografia inicial valida.")

        validation_anchors = self._default_target_anchors()
        editor = self.input_data.get("projection_editor")
        loaded_editor = False
        if isinstance(editor, dict) and saved_matrix is None:
            try:
                target_anchors = np.asarray(
                    editor["target_anchors"], dtype=np.float32
                ).reshape(4, 2)
                camera_anchors = np.asarray(
                    editor["camera_anchors"], dtype=np.float32
                ).reshape(4, 2)
                projection = cv2.getPerspectiveTransform(target_anchors, camera_anchors)
                loaded_editor = self._set_projection(
                    projection, validation_anchors
                )
            except (KeyError, TypeError, ValueError, cv2.error):
                loaded_editor = False

        if not loaded_editor:
            projection = np.linalg.inv(initial_homography)
            if not self._set_projection(projection, validation_anchors):
                raise ValueError("Nao foi possivel criar uma projective cage valida.")
            self._update_metrics(self.homography, mask)
        if saved_matrix is not None:
            self.status_message = "PROJECTION carregada da matriz H do JSON."
        elif loaded_editor:
            self.status_message = "PROJECTION carregada dos anchors do JSON."
        else:
            self.status_message = (
                "Calibracao nova: ajuste a projecao antes de salvar."
                if self.fresh_calibration
                else "PROJECTION inicializada pelos pontos do JSON."
            )

    def is_valid_homography(self, homography: np.ndarray | None) -> bool:
        normalized = self._normalise_matrix(homography)
        if normalized is None:
            return False
        try:
            inverse = np.linalg.inv(normalized)
        except np.linalg.LinAlgError:
            return False
        return bool(np.isfinite(inverse).all())

    def _normalise_valid_homography(
        self, homography: np.ndarray | None
    ) -> np.ndarray | None:
        normalized = self._normalise_matrix(homography)
        return normalized if self.is_valid_homography(normalized) else None

    def _solve_homography(
        self,
        source_points: np.ndarray | None = None,
        target_points: np.ndarray | None = None,
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        manual_source = self.source_points if source_points is None else source_points
        manual_target = self.target_points if target_points is None else target_points
        if len(manual_source) < 4:
            return None, None
        if len(manual_source) == 4:
            homography = cv2.getPerspectiveTransform(
                manual_source.astype(np.float32), manual_target.astype(np.float32)
            )
            mask = np.ones((4, 1), dtype=np.uint8)
        else:
            homography, mask = cv2.findHomography(
                manual_source, manual_target, cv2.RANSAC, 5.0
            )
        return self._normalise_valid_homography(homography), mask

    def _sync_derived_source_points(self) -> bool:
        if self.target_to_camera is None:
            return False
        try:
            derived = cv2.perspectiveTransform(
                self.target_points.reshape(-1, 1, 2), self.target_to_camera
            ).reshape(-1, 2)
        except cv2.error:
            return False
        if not np.isfinite(derived).all():
            return False
        self.source_points = derived.astype(np.float32)
        if self.homography is not None:
            self._update_metrics(self.homography)
        return True

    def _update_metrics(
        self, homography: np.ndarray, manual_mask: np.ndarray | None = None
    ) -> None:
        count = len(self.source_points)
        projected = cv2.perspectiveTransform(
            self.source_points.reshape(-1, 1, 2), homography
        ).reshape(-1, 2)
        self.errors = np.linalg.norm(projected - self.target_points, axis=1)
        if manual_mask is None or len(manual_mask) < count:
            self.inliers = self.errors <= 5.0
        else:
            self.inliers = manual_mask[:count].ravel().astype(bool)
        self.mean_error = float(self.errors.mean()) if count else float("inf")
        self.mean_inlier_error = (
            float(self.errors[self.inliers].mean())
            if self.inliers.any()
            else float("inf")
        )
        self.save_consistency_error = self.mean_error
        self.save_consistency_reason = (
            "not enough points" if count < 4 else None
        )

    def recalculate(self) -> bool:
        if self.edit_mode != "points":
            self.status_message = "Internal guard: points cannot recalculate Projection."
            self.dirty = True
            return False
        count = len(self.source_points)
        if count < 4:
            self.status_message = "Homografia invalida: menos de quatro pontos."
            self.dirty = True
            return False

        homography, mask = self._solve_homography()
        if homography is None:
            self.status_message = "Nao foi possivel calcular uma H valida."
            self.dirty = True
            return False

        projection = self._normalise_matrix(np.linalg.inv(homography))
        if projection is None:
            self.status_message = "Nao foi possivel inverter a H calculada."
            self.dirty = True
            return False
        camera_anchors = cv2.perspectiveTransform(
            self.target_anchors.reshape(-1, 1, 2), projection
        ).reshape(-1, 2)
        if not self._valid_cage(camera_anchors):
            self.status_message = "Pontos rejeitados: produziriam uma cage invalida."
            self.dirty = True
            return False

        self.homography = homography
        self.target_to_camera = projection
        self.camera_anchors = camera_anchors.astype(np.float32)
        self._update_metrics(homography, mask)
        self.status_message = "H atualizada. Pressione S para salvar."
        self.dirty = True
        return True

    @staticmethod
    def _metric_text(value: float) -> str:
        return f"{value:.3f} px" if np.isfinite(value) else "indisponivel"


    def _target_view(self) -> np.ndarray:
        target_height, target_width = self.background.shape[:2]
        if self.mode == "A":
            return self.background.copy()
        if self.homography is None:
            view = self.background.copy()
            cv2.putText(
                view,
                "H INVALIDA",
                (30, 55),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 0, 255),
                2,
                cv2.LINE_AA,
            )
            return view

        warped = cv2.warpPerspective(
            self.image, self.homography, (target_width, target_height)
        )
        if self.mode == "B":
            return warped
        return cv2.addWeighted(
            warped,
            self.opacity,
            self.background,
            1.0 - self.opacity,
            0,
        )

    @staticmethod
    def _point_segment_distance(
        point: np.ndarray, start: np.ndarray, end: np.ndarray
    ) -> float:
        segment = end - start
        denominator = float(np.dot(segment, segment))
        if denominator <= 1e-9:
            return float(np.linalg.norm(point - start))
        ratio = float(np.clip(np.dot(point - start, segment) / denominator, 0.0, 1.0))
        return float(np.linalg.norm(point - (start + ratio * segment)))

    def _cage_display_points(self, space: str) -> np.ndarray:
        _x, _y, pane_width, pane_height = self.pane_rects[space]
        anchors = self.camera_anchors if space == "source" else self.target_anchors
        return np.array(
            [
                self._image_to_pane(space, point, pane_width, pane_height)
                for point in anchors
            ],
            dtype=np.float32,
        )

    def _find_cage_selection(
        self, pane_x: float, pane_y: float
    ) -> dict[str, object] | None:
        displayed = self._cage_display_points("source")
        mouse = np.array([pane_x, pane_y], dtype=np.float32)
        corner_distances = np.linalg.norm(displayed - mouse, axis=1)
        corner = int(np.argmin(corner_distances))
        if corner_distances[corner] <= CAGE_HANDLE_RADIUS:
            return {"kind": "corner", "index": corner}

        edge_distances = np.array(
            [
                self._point_segment_distance(
                    mouse, displayed[index], displayed[(index + 1) % 4]
                )
                for index in range(4)
            ]
        )
        edge = int(np.argmin(edge_distances))
        if edge_distances[edge] <= CAGE_EDGE_RADIUS:
            return {"kind": "edge", "index": edge}
        return None

    def _begin_cage_drag(self, real_x: float, real_y: float) -> bool:
        if self.cage_hover is None:
            return False
        selection = copy.deepcopy(self.cage_hover)
        kind = selection["kind"]
        index = int(selection["index"])
        if kind not in ("corner", "edge"):
            return False
        base_anchors = self.camera_anchors.copy()
        moving = (index,) if kind == "corner" else (index, (index + 1) % 4)
        locked = tuple(anchor for anchor in range(4) if anchor not in moving)
        normal = None
        if kind == "edge":
            edge_vector = base_anchors[moving[1]] - base_anchors[moving[0]]
            edge_length = float(np.linalg.norm(edge_vector))
            if edge_length <= 1e-9:
                return False
            normal = np.array(
                [-edge_vector[1], edge_vector[0]], dtype=np.float32
            ) / edge_length
        self._remember_state()
        self.cage_drag = {
            "selection": selection,
            "start_mouse": np.array([real_x, real_y], dtype=np.float32),
            "base_anchors": base_anchors,
            "moving": moving,
            "locked": locked,
            "normal": normal,
            "applied": False,
        }
        self.status_message = (
            f"PROJECTION: movendo {moving}; travados {locked}. "
            "SHIFT restringe aresta a perpendicular."
        )
        self.dirty = True
        return True

    def _update_cage_drag(self, real_x: float, real_y: float, shift: bool = False) -> None:
        if self.cage_drag is None:
            return
        start_mouse = np.asarray(self.cage_drag["start_mouse"], dtype=np.float32)
        delta = np.array([real_x, real_y], dtype=np.float32) - start_mouse
        normal = self.cage_drag["normal"]
        if shift and normal is not None:
            delta = np.dot(delta, normal) * normal
        candidate = np.asarray(self.cage_drag["base_anchors"], dtype=np.float32).copy()
        for index in self.cage_drag["moving"]:
            candidate[index] += delta
        if not self._set_camera_anchors(candidate):
            self.status_message = "Movimento rejeitado: H projetiva invalida."
            self.dirty = True
            return
        self.cage_drag["applied"] = True
        self.status_message = (
            f"PROJECTION: move {self.cage_drag['moving']}; "
            f"trava {self.cage_drag['locked']}"
            + (" (SHIFT: perpendicular)" if shift and normal is not None else "")
        )
        self.dirty = True

    def _finish_cage_drag(self) -> None:
        if self.cage_drag is None:
            return
        if not bool(self.cage_drag["applied"]) and self.undo_stack:
            self.undo_stack.pop()
        self.cage_drag = None
        self.dirty = True

    def _image_for_space(self, space: str) -> np.ndarray:
        return self.image if space == "source" else self.background

    def _points_for_space(self, space: str) -> np.ndarray:
        return self.source_points if space == "source" else self.target_points

    def _source_fit_scale(self, pane_width: int, pane_height: int) -> float:
        image_height, image_width = self.image.shape[:2]
        return min(
            (pane_width - 2 * SOURCE_SIDE_MARGIN) / image_width,
            (pane_height - SOURCE_TOP_MARGIN - SOURCE_BOTTOM_MARGIN)
            / image_height,
        )

    def _source_fit_center(self, pane_width: int, pane_height: int) -> np.ndarray:
        image_height, image_width = self.image.shape[:2]
        scale = self._source_fit_scale(pane_width, pane_height)
        return np.array(
            [
                image_width / 2.0,
                image_height / 2.0
                + (SOURCE_BOTTOM_MARGIN - SOURCE_TOP_MARGIN) / (2.0 * scale),
            ],
            dtype=np.float64,
        )

    def _viewport_scale(self, space: str, pane_width: int, pane_height: int) -> float:
        if space == "source":
            fit_scale = self._source_fit_scale(pane_width, pane_height)
        else:
            image = self.background
            fit_scale = min(pane_width / image.shape[1], pane_height / image.shape[0])
        return fit_scale * float(self.viewports[space]["zoom"])

    def _image_to_pane(
        self, space: str, point: np.ndarray, pane_width: int, pane_height: int
    ) -> tuple[float, float]:
        scale = self._viewport_scale(space, pane_width, pane_height)
        center = self.viewports[space]["center"]
        x = (float(point[0]) - center[0]) * scale + pane_width / 2.0
        y = (float(point[1]) - center[1]) * scale + pane_height / 2.0
        return x, y

    def _pane_to_image(
        self, space: str, x: float, y: float, pane_width: int, pane_height: int
    ) -> tuple[float, float]:
        scale = self._viewport_scale(space, pane_width, pane_height)
        center = self.viewports[space]["center"]
        real_x = (x - pane_width / 2.0) / scale + center[0]
        real_y = (y - pane_height / 2.0) / scale + center[1]
        return real_x, real_y

    def image_to_screen(self, space: str, point: np.ndarray) -> tuple[float, float]:
        pane_x, pane_y, pane_width, pane_height = self.pane_rects[space]
        local_x, local_y = self._image_to_pane(
            space, point, pane_width, pane_height
        )
        return pane_x + local_x, pane_y + local_y

    def screen_to_image(self, space: str, x: float, y: float) -> tuple[float, float]:
        pane_x, pane_y, pane_width, pane_height = self.pane_rects[space]
        return self._pane_to_image(
            space, x - pane_x, y - pane_y, pane_width, pane_height
        )

    def _render_pane(
        self,
        base: np.ndarray,
        space: str,
        pane_width: int,
        pane_height: int,
    ) -> np.ndarray:
        scale = self._viewport_scale(space, pane_width, pane_height)
        center = self.viewports[space]["center"]
        transform = np.array(
            [
                [scale, 0.0, pane_width / 2.0 - scale * center[0]],
                [0.0, scale, pane_height / 2.0 - scale * center[1]],
            ],
            dtype=np.float64,
        )
        pane = cv2.warpAffine(
            base,
            transform,
            (pane_width, pane_height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(28, 28, 28),
        )

        if space == "source":
            if self.overlay_enabled and self.target_to_camera is not None:
                target_to_pane = np.eye(3, dtype=np.float64)
                target_to_pane[:2] = transform
                projected_edges = cv2.warpPerspective(
                    self.background_edges,
                    target_to_pane @ self.target_to_camera,
                    (pane_width, pane_height),
                    flags=cv2.INTER_NEAREST,
                )
                mask = np.any(projected_edges > 0, axis=2)
                if mask.any():
                    pane[mask] = cv2.addWeighted(
                        pane[mask], 1.0 - self.opacity,
                        projected_edges[mask], self.opacity, 0,
                    )
            image_height, image_width = self.image.shape[:2]
            frame_corners = np.array(
                [[0, 0], [image_width - 1, 0],
                 [image_width - 1, image_height - 1], [0, image_height - 1]],
                dtype=np.float32,
            )
            displayed_frame = cv2.transform(
                frame_corners.reshape(-1, 1, 2), transform
            ).astype(np.int32)
            cv2.polylines(
                pane, [displayed_frame], True, (220, 220, 220), 2, cv2.LINE_AA
            )

        points = self._points_for_space(space)
        projection_mode = self.edit_mode == "projection"
        for index, (point, point_id) in enumerate(zip(points, self.point_ids)):
            x, y = self._image_to_pane(
                space, point, pane_width, pane_height
            )
            if not (-20 <= x < pane_width + 20 and -20 <= y < pane_height + 20):
                continue
            center_xy = (int(round(x)), int(round(y)))
            is_inlier = index < len(self.inliers) and bool(self.inliers[index])
            if projection_mode:
                color = (110, 175, 110) if is_inlier else (90, 90, 170)
                radius = 3
            else:
                color = (40, 220, 40) if is_inlier else (30, 30, 240)
                radius = 9 if self.hovered_index == index else 7
                label_scale = 0.50
            if not projection_mode and self.focused_index == index:
                cv2.circle(pane, center_xy, radius + 5, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.circle(pane, center_xy, radius + 1, (0, 0, 0), -1, cv2.LINE_AA)
            cv2.circle(pane, center_xy, radius, color, -1, cv2.LINE_AA)
            if not projection_mode:
                label_x = center_xy[0] + (10 if index % 2 == 0 else -18)
                label_y = center_xy[1] + (-8 if (index // 2) % 2 == 0 else 16)
                cv2.putText(
                    pane,
                    str(point_id),
                    (label_x, label_y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    label_scale,
                    (0, 0, 0),
                    3,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    pane,
                    str(point_id),
                    (label_x, label_y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    label_scale,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )

        cage_points = self.camera_anchors if space == "source" else self.target_anchors
        displayed_cage = np.array(
            [
                self._image_to_pane(space, point, pane_width, pane_height)
                for point in cage_points
            ],
            dtype=np.float32,
        )
        selection = (
            self.cage_drag["selection"] if self.cage_drag is not None else self.cage_hover
        ) if space == "source" else None
        selected_indices: set[int] = set()
        selected_edge: int | None = None
        if selection is not None:
            kind = selection["kind"]
            index = selection["index"]
            if kind == "corner" and index is not None:
                selected_indices.add(int(index))
            elif kind == "edge" and index is not None:
                selected_edge = int(index)
                selected_indices.update((selected_edge, (selected_edge + 1) % 4))
        locked_indices = set(range(4)) - selected_indices if selection else set()

        cage_polyline = np.rint(displayed_cage).astype(np.int32).reshape(-1, 1, 2)
        cage_color = (0, 220, 255) if projection_mode and space == "source" else (100, 100, 100)
        cv2.polylines(
            pane,
            [cage_polyline],
            True,
            cage_color,
            2 if projection_mode else 1,
            cv2.LINE_AA,
        )
        if selected_edge is not None:
            first = tuple(np.rint(displayed_cage[selected_edge]).astype(int))
            second = tuple(
                np.rint(displayed_cage[(selected_edge + 1) % 4]).astype(int)
            )
            cv2.line(pane, first, second, (80, 255, 80), 3, cv2.LINE_AA)

        prefix = "p" if space == "source" else "q"
        for index, displayed in enumerate(displayed_cage):
            center_xy = tuple(np.rint(displayed).astype(int))
            selected = index in selected_indices
            cv2.circle(
                pane,
                center_xy,
                10 if selected else (7 if projection_mode else 4),
                (
                    (80, 255, 80)
                    if selected
                    else (80, 80, 255)
                    if index in locked_indices
                    else cage_color
                ),
                -1,
                cv2.LINE_AA,
            )
            cv2.circle(
                pane,
                center_xy,
                11 if selected else (8 if projection_mode else 5),
                (20, 20, 20),
                1,
            )
            if projection_mode:
                cv2.putText(
                    pane,
                    f"{prefix}{index}"
                    + (" MOVE" if selected else " FIXO" if index in locked_indices else ""),
                    (center_xy[0] + 8, center_xy[1] + 4),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.42,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )

        if space == "source" and self.pending_source_point is not None:
            x, y = self._image_to_pane(
                space, self.pending_source_point, pane_width, pane_height
            )
            cv2.drawMarker(
                pane,
                (int(round(x)), int(round(y))),
                (255, 255, 0),
                cv2.MARKER_CROSS,
                18,
                2,
                cv2.LINE_AA,
            )
        return pane

    def _information_panel(self, height: int) -> np.ndarray:
        panel = np.full((height, INFO_PANEL_WIDTH, 3), 28, dtype=np.uint8)
        mode_name = {
            "A": "target normal",
            "B": "warp da camera",
            "C": "warp + background",
        }[self.mode]
        source_height, source_width = self.image.shape[:2]
        target_height, target_width = self.background.shape[:2]
        projection_mode = self.edit_mode == "projection"
        consistency_text = (
            self._metric_text(self.save_consistency_error)
            if np.isfinite(self.save_consistency_error)
            else f"unavailable: {self.save_consistency_reason or 'unknown reason'}"
        )
        lines: list[tuple[str, tuple[int, int, int], float]] = [
            ("HOMOGRAPHY TUNER", (0, 220, 255), 0.65),
            (
                f"MODE: {'PROJECTION' if projection_mode else 'POINT'}",
                (255, 180, 0) if projection_mode else (120, 255, 120),
                0.62,
            ),
            (
                "Drag a yellow cage corner or edge on camera."
                if projection_mode
                else "Drag/add/remove correspondence points.",
                (180, 230, 255),
                0.40,
            ),
            (
                "Points src = H^-1(target)."
                if projection_mode
                else "Points are derived from H/G.",
                (180, 230, 255),
                0.40,
            ),
            (f"Target: {self.mode} - {mode_name}", (255, 255, 255), 0.50),
            (
                f"{'Pontos derivados' if projection_mode else 'Pares editaveis'}: "
                f"{len(self.point_ids)}",
                (255, 255, 255),
                0.48,
            ),
            (f"Source: {source_width}x{source_height}", (255, 255, 255), 0.46),
            (f"Target: {target_width}x{target_height}", (255, 255, 255), 0.46),
            (f"Opacidade: {self.opacity:.0%}", (255, 255, 255), 0.50),
            (
                f"Overlay: {'ON' if self.overlay_enabled else 'OFF'}",
                (255, 255, 255),
                0.50,
            ),
            (
                "Save consistency: " + consistency_text,
                (255, 255, 255),
                0.44,
            ),
            ("", (255, 255, 255), 0.5),
        ]

        if self.edit_mode == "points":
            lines.extend(
                [
                    (
                        f"Inliers: {int(self.inliers.sum())}/{len(self.inliers)}",
                        (255, 255, 255),
                        0.48,
                    ),
                    (
                        f"Erro medio: {self._metric_text(self.mean_error)}",
                        (255, 255, 255),
                        0.46,
                    ),
                    ("", (255, 255, 255), 0.5),
                ]
            )

        determinant_h = (
            float(np.linalg.det(self.homography))
            if self.homography is not None
            else float("nan")
        )
        determinant_g = (
            float(np.linalg.det(self.target_to_camera))
            if self.target_to_camera is not None
            else float("nan")
        )
        lines.extend(
            [
                (f"det(H): {determinant_h:.5e}", (220, 220, 220), 0.42),
                (f"det(G): {determinant_g:.5e}", (220, 220, 220), 0.42),
                ("", (255, 255, 255), 0.5),
                ("H camera -> target:", (0, 220, 255), 0.50),
            ]
        )

        if self.homography is None:
            lines.append(("indisponivel", (80, 80, 255), 0.48))
        else:
            for row in self.homography:
                lines.append(
                    (
                        "[" + "  ".join(f"{value: .5e}" for value in row) + "]",
                        (220, 220, 220),
                        0.39,
                    )
                )

        lines.append(("G target -> camera:", (0, 220, 255), 0.50))
        if self.target_to_camera is None:
            lines.append(("indisponivel", (80, 80, 255), 0.48))
        else:
            for row in self.target_to_camera:
                lines.append(
                    (
                        "[" + "  ".join(f"{value: .5e}" for value in row) + "]",
                        (220, 220, 220),
                        0.39,
                    )
                )

        if (
            self.edit_mode == "points"
            and self.focused_index is not None
            and self.focused_index < len(self.point_ids)
        ):
            selected_error = self.errors[self.focused_index]
            selected_status = (
                "inlier"
                if self.focused_index < len(self.inliers)
                and self.inliers[self.focused_index]
                else "outlier"
            )
            lines.extend(
                [
                    ("", (255, 255, 255), 0.5),
                    (
                        f"Selecionado: {self.point_ids[self.focused_index]}",
                        (0, 220, 255),
                        0.48,
                    ),
                    (
                        f"Erro: {self._metric_text(float(selected_error))}",
                        (230, 230, 230),
                        0.46,
                    ),
                    (f"Status: {selected_status}", (230, 230, 230), 0.46),
                ]
            )

        cage_selection = (
            self.cage_drag["selection"] if self.cage_drag is not None else self.cage_hover
        )
        if cage_selection is not None:
            if self.cage_drag is not None:
                moving = self.cage_drag["moving"]
                locked = self.cage_drag["locked"]
            else:
                index = int(cage_selection["index"])
                moving = (
                    (index,)
                    if cage_selection["kind"] == "corner"
                    else (index, (index + 1) % 4)
                )
                locked = tuple(anchor for anchor in range(4) if anchor not in moving)
            lines.extend(
                [
                    ("", (255, 255, 255), 0.5),
                    (
                        "Cage: "
                        f"{cage_selection['kind']} {cage_selection['index']}",
                        (0, 220, 255),
                        0.44,
                    ),
                    ("MOVE: " + ", ".join(f"p{i}" for i in moving), (80, 255, 80), 0.44),
                    ("FIXO: " + ", ".join(f"p{i}" for i in locked), (80, 80, 255), 0.44),
                ]
            )

        lines.extend(
            [
                ("", (255, 255, 255), 0.5),
                ("ATALHOS", (0, 220, 255), 0.52),
                ("1/A  Target normal", (230, 230, 230), 0.44),
                ("2/B  Target com warp", (230, 230, 230), 0.44),
                ("3/C  Target comparacao", (230, 230, 230), 0.44),
                ("M    Projection mode", (230, 230, 230), 0.46),
                ("P    Point edit disabled", (100, 100, 220), 0.46),
                ("N/D  Points derived from H", (80, 80, 255), 0.40),
                ("SHIFT + aresta: perpendicular", (230, 230, 230), 0.42),
                ("+/-  Zoom no painel ativo", (230, 230, 230), 0.42),
                ("[ ]  Opacidade do overlay", (230, 230, 230), 0.42),
                ("Botao direito/Ctrl+arrastar: mover imagem", (230, 230, 230), 0.38),
                ("F    Fit images", (230, 230, 230), 0.44),
                ("O    Toggle overlay", (230, 230, 230), 0.44),
                ("L    Layout vertical/horiz.", (230, 230, 230), 0.40),
                ("U    Undo", (230, 230, 230), 0.46),
                ("R    Reset", (230, 230, 230), 0.46),
                ("S    Save", (230, 230, 230), 0.46),
                ("ESC  Cancelar / sair", (230, 230, 230), 0.44),
                ("", (255, 255, 255), 0.5),
                (self.status_message[:48], (120, 230, 120), 0.42),
            ]
        )

        y = 30
        for text, color, scale in lines:
            if text:
                cv2.putText(
                    panel,
                    text,
                    (14, y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    scale,
                    color,
                    1,
                    cv2.LINE_AA,
                )
            y += 16
        return panel

    def compose_display(self) -> np.ndarray:
        if self.layout == "vertical":
            pane_width = PANE_WIDTH
            source_rect = (0, TITLE_HEIGHT, pane_width, SOURCE_PANE_HEIGHT)
            target_title_y = TITLE_HEIGHT + SOURCE_PANE_HEIGHT + PANE_GAP
            target_rect = (
                0,
                target_title_y + TITLE_HEIGHT,
                pane_width,
                PANE_HEIGHT,
            )
            content_width = pane_width
            content_height = target_rect[1] + PANE_HEIGHT
        else:
            pane_width = 500
            source_rect = (0, TITLE_HEIGHT, pane_width, SOURCE_PANE_HEIGHT)
            target_rect = (
                pane_width + PANE_GAP,
                TITLE_HEIGHT,
                pane_width,
                SOURCE_PANE_HEIGHT,
            )
            target_title_y = 0
            content_width = pane_width * 2 + PANE_GAP
            content_height = TITLE_HEIGHT + SOURCE_PANE_HEIGHT

        canvas_height = max(content_height, 760)
        panel_x = content_width + PANE_GAP
        canvas = np.full(
            (canvas_height, panel_x + INFO_PANEL_WIDTH, 3), 18, dtype=np.uint8
        )

        source_pane = self._render_pane(
            self.image, "source", source_rect[2], source_rect[3]
        )
        target_pane = self._render_pane(
            self._target_view(), "target", target_rect[2], target_rect[3]
        )
        sx, sy, sw, sh = source_rect
        tx, ty, tw, th = target_rect
        canvas[sy : sy + sh, sx : sx + sw] = source_pane
        canvas[ty : ty + th, tx : tx + tw] = target_pane

        cv2.putText(
            canvas,
            f"CAMERA / ORIGINAL  zoom {self.viewports['source']['zoom']:.2f}x",
            (8, 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (0, 220, 255),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            f"TARGET / BACKGROUND  zoom {self.viewports['target']['zoom']:.2f}x",
            (tx + 8, target_title_y + 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (0, 220, 255),
            1,
            cv2.LINE_AA,
        )

        canvas[:, panel_x:] = self._information_panel(canvas_height)
        self.pane_rects = {"source": source_rect, "target": target_rect}
        self.pane_scales = {
            "source": self._viewport_scale("source", source_rect[2], source_rect[3]),
            "target": self._viewport_scale("target", target_rect[2], target_rect[3]),
        }
        return canvas

    def _remember_state(self) -> None:
        self.undo_stack.append(
            {
                "point_ids": self.point_ids.copy(),
                "source_points": self.source_points.copy(),
                "target_points": self.target_points.copy(),
                "homography": self.homography.copy(),
                "target_to_camera": self.target_to_camera.copy(),
                "target_anchors": self.target_anchors.copy(),
                "camera_anchors": self.camera_anchors.copy(),
                "next_point_id": self.next_point_id,
                "edit_mode": self.edit_mode,
            }
        )
        if len(self.undo_stack) > 100:
            self.undo_stack.pop(0)

    def _remember_current_points(self) -> None:
        self._remember_state()

    def _pane_at(self, x: int, y: int) -> tuple[str, float, float] | None:
        for space, (pane_x, pane_y, pane_width, pane_height) in self.pane_rects.items():
            if pane_x <= x < pane_x + pane_width and pane_y <= y < pane_y + pane_height:
                return space, float(x - pane_x), float(y - pane_y)
        return None

    def _nearest_point_index(
        self, space: str, pane_x: float, pane_y: float
    ) -> int | None:
        points = self._points_for_space(space)
        if len(points) == 0:
            return None
        _x, _y, pane_width, pane_height = self.pane_rects[space]
        displayed = np.array(
            [
                self._image_to_pane(space, point, pane_width, pane_height)
                for point in points
            ],
            dtype=np.float32,
        )
        distances = np.linalg.norm(
            displayed - np.array([pane_x, pane_y], dtype=np.float32), axis=1
        )
        index = int(np.argmin(distances))
        if distances[index] <= POINT_PICK_RADIUS:
            return index
        return None

    def fit_images(self) -> None:
        self.viewports["source"]["zoom"] = 1.0
        source_width = PANE_WIDTH if self.layout == "vertical" else 500
        self.viewports["source"]["center"] = self._source_fit_center(
            source_width, SOURCE_PANE_HEIGHT
        )
        self.viewports["target"]["zoom"] = 1.0
        self.viewports["target"]["center"] = np.array(
            [self.background.shape[1] / 2.0, self.background.shape[0] / 2.0]
        )
        self.status_message = "Zoom e pan restaurados."
        self.dirty = True

    def enter_projection_mode(self) -> bool:
        if not self._sync_derived_source_points():
            self.status_message = "Cannot enter PROJECTION: failed to derive src from G."
            self.dirty = True
            return False
        self.edit_mode = "projection"
        self._clear_interaction_state()
        self.overlay_enabled = True
        self.status_message = "PROJECTION: arraste canto/aresta; pontos derivam de H."
        self.dirty = True
        return True

    def enter_point_mode(self) -> bool:
        self.status_message = "Pontos sao derivados da projecao; edicao desativada."
        self.dirty = True
        return False

    def _zoom_pane(
        self, space: str, pane_x: float, pane_y: float, direction: int
    ) -> None:
        if direction == 0:
            return
        _x, _y, pane_width, pane_height = self.pane_rects[space]
        real_x, real_y = self._pane_to_image(
            space, pane_x, pane_y, pane_width, pane_height
        )
        old_zoom = float(self.viewports[space]["zoom"])
        factor = 1.20 if direction > 0 else 1.0 / 1.20
        minimum_zoom = 0.2
        new_zoom = float(np.clip(old_zoom * factor, minimum_zoom, 12.0))
        self.viewports[space]["zoom"] = new_zoom
        new_scale = self._viewport_scale(space, pane_width, pane_height)
        self.viewports[space]["center"] = np.array(
            [
                real_x - (pane_x - pane_width / 2.0) / new_scale,
                real_y - (pane_y - pane_height / 2.0) / new_scale,
            ],
            dtype=np.float64,
        )
        self.dirty = True

    def start_adding_pair(self) -> None:
        if self.edit_mode != "points":
            self.status_message = "Pontos derivados de H; adicao desativada."
            self.dirty = True
            return
        self.adding_stage = "source"
        self.pending_source_point = None
        self.selected_index = None
        self.selected_space = None
        self.focused_index = None
        self.status_message = "Selecione o ponto na camera."
        self.dirty = True

    def cancel_adding_pair(self) -> None:
        self.adding_stage = None
        self.pending_source_point = None
        self.status_message = "Adicao cancelada."
        self.dirty = True

    def _add_source_click(self, real_x: float, real_y: float) -> None:
        image_height, image_width = self.image.shape[:2]
        self.pending_source_point = np.array(
            [
                np.clip(real_x, 0, image_width - 1),
                np.clip(real_y, 0, image_height - 1),
            ],
            dtype=np.float32,
        )
        self.adding_stage = "target"
        self.status_message = "Selecione o ponto correspondente no target."
        self.dirty = True

    def _finish_adding_pair(self, real_x: float, real_y: float) -> None:
        if self.pending_source_point is None:
            return
        self._remember_current_points()
        self.point_ids.append(self.next_point_id)
        self.next_point_id += 1
        self.source_points = np.vstack(
            [self.source_points, self.pending_source_point.reshape(1, 2)]
        ).astype(np.float32)
        target_height, target_width = self.background.shape[:2]
        target_point = np.array(
            [
                np.clip(real_x, 0, target_width - 1),
                np.clip(real_y, 0, target_height - 1),
            ],
            dtype=np.float32,
        )
        self.target_points = np.vstack(
            [self.target_points, target_point.reshape(1, 2)]
        ).astype(np.float32)
        self.adding_stage = None
        self.pending_source_point = None
        self.focused_index = len(self.point_ids) - 1
        added_id = self.point_ids[-1]
        if self.recalculate():
            self.status_message = f"Par {added_id} adicionado."
        else:
            failed_status = self.status_message
            self._restore_state(self.undo_stack.pop())
            self.status_message = f"Adicao rejeitada: {failed_status}"
        self.dirty = True

    def _remove_point(self, index: int) -> None:
        if self.edit_mode != "points":
            self.status_message = "Pontos derivados de H; remocao desativada."
            self.dirty = True
            return
        if not 0 <= index < len(self.point_ids):
            self.status_message = "Selecao invalida; clique novamente no par."
            self.dirty = True
            return
        if len(self.point_ids) <= 4:
            self.status_message = "Nao e possivel remover: H exige ao menos 4 pares."
            self.dirty = True
            return
        removed_id = self.point_ids[index]
        self._remember_current_points()
        del self.point_ids[index]
        self.source_points = np.delete(self.source_points, index, axis=0).reshape(-1, 2)
        self.target_points = np.delete(self.target_points, index, axis=0).reshape(-1, 2)
        self.selected_index = None
        self.selected_space = None
        self.focused_index = None
        self.adding_stage = None
        self.pending_source_point = None
        if self.recalculate():
            self.status_message = f"Par {removed_id} removido."
        else:
            failed_status = self.status_message
            self._restore_state(self.undo_stack.pop())
            self.status_message = f"Remocao rejeitada: {failed_status}"
        self.dirty = True

    def delete_focused_point(self) -> None:
        if self.edit_mode != "points":
            self.status_message = "Pontos derivados de H; remocao desativada."
            self.dirty = True
            return
        if self.focused_index is None or self.focused_index >= len(self.point_ids):
            self.status_message = "Selecione um ponto com clique antes de remover."
            self.dirty = True
            return
        self._remove_point(self.focused_index)

    def on_mouse(self, event: int, x: int, y: int, flags: int, _param: object) -> None:
        if event in (cv2.EVENT_LBUTTONUP, cv2.EVENT_MBUTTONUP, cv2.EVENT_RBUTTONUP):
            if event == cv2.EVENT_LBUTTONUP and self.cage_drag is not None:
                self._finish_cage_drag()
            if (
                event == cv2.EVENT_LBUTTONUP
                and self.drag_snapshot_taken
                and not self.drag_applied
                and self.undo_stack
            ):
                self.undo_stack.pop()
            self.selected_index = None
            self.selected_space = None
            self.drag_snapshot_taken = False
            self.drag_applied = False
            self.panning_space = None
            self.pan_last = None
            return

        pane_hit = self._pane_at(x, y)
        if pane_hit is not None:
            self.zoom_space = pane_hit[0]
        if event == cv2.EVENT_MOUSEWHEEL:
            # Touchpad gestures can make HighGUI scale the entire canvas.
            return

        if event in (
            cv2.EVENT_MBUTTONDOWN,
            cv2.EVENT_RBUTTONDOWN,
            cv2.EVENT_LBUTTONDOWN,
        ):
            shift_pan = (
                self.edit_mode == "points"
                and event == cv2.EVENT_LBUTTONDOWN
                and bool(flags & cv2.EVENT_FLAG_SHIFTKEY)
            )
            ctrl_pan = (
                event == cv2.EVENT_LBUTTONDOWN
                and bool(flags & cv2.EVENT_FLAG_CTRLKEY)
            )
            button_pan = event in (cv2.EVENT_MBUTTONDOWN, cv2.EVENT_RBUTTONDOWN)
            if (button_pan or ctrl_pan or shift_pan) and pane_hit is not None:
                self.panning_space = pane_hit[0]
                self.pan_last = (x, y)
                return

        if event == cv2.EVENT_MOUSEMOVE and self.panning_space is not None:
            if self.pan_last is not None:
                delta_x = x - self.pan_last[0]
                delta_y = y - self.pan_last[1]
                scale = self.pane_scales[self.panning_space]
                self.viewports[self.panning_space]["center"] -= np.array(
                    [delta_x / scale, delta_y / scale]
                )
                self.pan_last = (x, y)
                self.dirty = True
            return

        if pane_hit is None:
            if event == cv2.EVENT_MOUSEMOVE:
                self.hovered_index = None
                self.hovered_space = None
                self.cage_hover = None
                self.dirty = True
            return

        space, pane_x, pane_y = pane_hit
        _rect_x, _rect_y, pane_width, pane_height = self.pane_rects[space]
        real_x, real_y = self.screen_to_image(space, x, y)

        if self.edit_mode == "projection":
            if space != "source":
                if event == cv2.EVENT_MOUSEMOVE and self.cage_hover is not None:
                    self.cage_hover = None
                    self.dirty = True
                return
            if event == cv2.EVENT_LBUTTONDOWN:
                self.cage_hover = self._find_cage_selection(pane_x, pane_y)
                if not self._begin_cage_drag(real_x, real_y):
                    self.status_message = "Clique em um canto ou aresta da cage amarela."
                    self.dirty = True
                return
            if event == cv2.EVENT_MOUSEMOVE and self.cage_drag is not None:
                self._update_cage_drag(
                    real_x, real_y, bool(flags & cv2.EVENT_FLAG_SHIFTKEY)
                )
                return
            if event == cv2.EVENT_MOUSEMOVE:
                selection = self._find_cage_selection(pane_x, pane_y)
                changed = selection != self.cage_hover
                self.cage_hover = selection
                if changed:
                    self.dirty = True
                return

        if event == cv2.EVENT_LBUTTONDOWN:
            if self.adding_stage == "target":
                if space != "target":
                    self.status_message = "Clique no painel TARGET para completar o par."
                    self.dirty = True
                    return
                self._finish_adding_pair(real_x, real_y)
                return
            if self.adding_stage == "source":
                if space != "source":
                    self.status_message = "Clique no painel CAMERA para iniciar o par."
                    self.dirty = True
                    return
                self._add_source_click(real_x, real_y)
                return

            index = self._nearest_point_index(space, pane_x, pane_y)
            if index is not None:
                self.selected_index = index
                self.selected_space = space
                self.drag_snapshot_taken = False
                self.drag_applied = False
                self.focused_index = index
                self.status_message = (
                    f"Par {self.point_ids[index]} selecionado; D remove, arrastar ajusta."
                )
                self.dirty = True
            else:
                self.focused_index = None
                self.dirty = True
        elif event == cv2.EVENT_MOUSEMOVE and self.selected_index is not None:
            if space != self.selected_space:
                return
            if not 0 <= self.selected_index < len(self.point_ids):
                self._clear_interaction_state()
                self.status_message = "Selecao ficou invalida; selecione o par novamente."
                self.dirty = True
                return
            if not self.drag_snapshot_taken:
                self._remember_current_points()
                self.drag_snapshot_taken = True
            if self.selected_space == "source":
                image_height, image_width = self.image.shape[:2]
                points = self.source_points
            else:
                image_height, image_width = self.background.shape[:2]
                points = self.target_points
            previous_point = points[self.selected_index].copy()
            points[self.selected_index] = (
                np.clip(real_x, 0, image_width - 1),
                np.clip(real_y, 0, image_height - 1),
            )
            if not self.recalculate():
                failed_status = self.status_message
                points[self.selected_index] = previous_point
                self.status_message = f"Movimento rejeitado: {failed_status}"
                self.dirty = True
            else:
                self.drag_applied = True
        elif event == cv2.EVENT_MOUSEMOVE:
            hovered = self._nearest_point_index(space, pane_x, pane_y)
            if hovered != self.hovered_index or space != self.hovered_space:
                self.hovered_index = hovered
                self.hovered_space = space if hovered is not None else None
                self.dirty = True

    def _clear_interaction_state(self) -> None:
        self.selected_index = None
        self.selected_space = None
        self.drag_snapshot_taken = False
        self.drag_applied = False
        self.adding_stage = None
        self.pending_source_point = None
        self.cage_hover = None
        self.cage_drag = None
        self.focused_index = None
        self.hovered_index = None
        self.hovered_space = None
        self.panning_space = None
        self.pan_last = None

    def _restore_state(self, state: dict[str, object]) -> None:
        self.point_ids = list(state["point_ids"])
        self.source_points = np.asarray(state["source_points"], dtype=np.float32)
        self.target_points = np.asarray(state["target_points"], dtype=np.float32)
        self.homography = np.asarray(state["homography"], dtype=np.float64)
        self.target_to_camera = np.asarray(
            state["target_to_camera"], dtype=np.float64
        )
        self.target_anchors = np.asarray(state["target_anchors"], dtype=np.float32)
        self.camera_anchors = np.asarray(state["camera_anchors"], dtype=np.float32)
        self.next_point_id = int(state["next_point_id"])
        self.edit_mode = str(state["edit_mode"])
        self._clear_interaction_state()
        self._update_metrics(self.homography)

    def reset(self) -> None:
        self._remember_state()
        self.point_ids = self.initial_point_ids.copy()
        self.source_points = self.initial_source_points.copy()
        self.target_points = self.initial_target_points.copy()
        self.homography = self.initial_homography.copy()
        self.target_to_camera = self.initial_target_to_camera.copy()
        self.target_anchors = self.initial_target_anchors.copy()
        self.camera_anchors = self.initial_camera_anchors.copy()
        self.next_point_id = self.initial_next_point_id
        self.edit_mode = "projection"
        self._clear_interaction_state()
        self._sync_derived_source_points()
        self.fit_images()
        self.status_message = "H/G e pontos derivados restaurados."
        self.dirty = True

    def undo(self) -> None:
        if not self.undo_stack:
            self.status_message = "Nada para desfazer."
            self.dirty = True
            return
        state = self.undo_stack.pop()
        self._restore_state(state)
        self.status_message = "Ultima alteracao desfeita."
        self.dirty = True

    def _saved_homography_reprojection_error(
        self, saved_source: np.ndarray, saved_target: np.ndarray
    ) -> tuple[np.ndarray | None, float, float]:
        """Reconstrói H apenas para conferir os pares que serão salvos."""
        if len(saved_source) < 4 or len(saved_source) != len(saved_target):
            return None, float("inf"), float("inf")
        saved_homography, _mask = cv2.findHomography(
            saved_source.astype(np.float32),
            saved_target.astype(np.float32),
            0,
        )
        saved_homography = self._normalise_valid_homography(saved_homography)
        if saved_homography is None or self.homography is None:
            return None, float("inf"), float("inf")

        saved_projection = cv2.perspectiveTransform(
            saved_source.reshape(-1, 1, 2).astype(np.float32), saved_homography
        ).reshape(-1, 2)
        differences = np.linalg.norm(saved_projection - saved_target, axis=1)
        return (
            saved_homography,
            float(differences.mean()),
            float(differences.max()),
        )

    def save(self) -> None:
        if self.homography is None:
            self.status_message = "Save cancelado: H atual e invalida."
            self.dirty = True
            return

        if (
            self.edit_mode == "projection"
            and not self._sync_derived_source_points()
        ):
            self.status_message = "Save cancelado: nao foi possivel sincronizar src com H."
            self.save_consistency_reason = "could not derive src from G"
            self.dirty = True
            return

        saved_homography, saved_mean_difference, saved_max_difference = (
            self._saved_homography_reprojection_error(
                self.source_points, self.target_points
            )
        )
        if saved_homography is None:
            self.status_message = "Save cancelado: pares nao reconstroem uma H valida."
            self.save_consistency_reason = "saved pairs do not define a valid H"
            self.dirty = True
            return

        output_data = copy.deepcopy(self.input_data)
        original_records = {
            int(record["id"]): record for record in output_data["pontos_original"]
        }
        target_records = {
            int(record["id"]): record for record in output_data["pontos_target"]
        }
        output_data["pontos_original"] = []
        output_data["pontos_target"] = []
        for point_id, source, target in zip(
            self.point_ids, self.source_points, self.target_points
        ):
            original_record = copy.deepcopy(
                original_records.get(point_id, {"id": point_id})
            )
            original_record["x"] = float(source[0])
            original_record["y"] = float(source[1])
            output_data["pontos_original"].append(original_record)

            target_record = copy.deepcopy(target_records.get(point_id, {"id": point_id}))
            target_record["x"] = float(target[0])
            target_record["y"] = float(target[1])
            output_data["pontos_target"].append(target_record)

        output_data["target_size"] = [self.background.shape[1], self.background.shape[0]]
        output_data["homography_matrix"] = self.homography.tolist()
        output_data["inliers"] = self.inliers.astype(int).tolist()
        output_data["mean_reprojection_error"] = self.mean_error
        output_data["mean_inlier_reprojection_error"] = self.mean_inlier_error
        output_data["projection_editor"] = {
            "target_anchors": self.target_anchors.astype(float).tolist(),
            "camera_anchors": self.camera_anchors.astype(float).tolist(),
        }

        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        with self.output_path.open("w", encoding="utf-8") as file:
            json.dump(output_data, file, ensure_ascii=False, indent=4)
        warning_threshold = 1.0
        self.save_consistency_error = saved_mean_difference
        self.save_consistency_reason = None
        if saved_max_difference > warning_threshold:
            self.status_message = (
                f"WARNING save difere da H: max {saved_max_difference:.3f}px"
            )
            print(
                "[WARNING] H reconstruida dos pontos salvos difere da H atual: "
                f"media={saved_mean_difference:.6f}px, "
                f"max={saved_max_difference:.6f}px"
            )
        else:
            self.status_message = (
                f"Salvo e verificado: diferenca max {saved_max_difference:.3f}px"
            )
            print(
                "[*] Verificacao H salva: "
                f"media={saved_mean_difference:.6f}px, "
                f"max={saved_max_difference:.6f}px"
            )
        self.dirty = True
        print(f"[*] Homografia refinada salva em: {self.output_path}")

    def _set_opacity(self, value: int) -> None:
        self.opacity = max(0.0, min(1.0, value / 100.0))
        self.dirty = True

    def _zoom_active_pane(self, direction: int) -> None:
        _x, _y, pane_width, pane_height = self.pane_rects[self.zoom_space]
        self._zoom_pane(
            self.zoom_space, pane_width / 2.0, pane_height / 2.0, direction
        )

    def run(self) -> None:
        # Toda a interface é desenhada no canvas; controles Qt nativos podem
        # aplicar zoom ao canvas completo em vez de somente ao painel da imagem.
        cv2.namedWindow(
            WINDOW_NAME, cv2.WINDOW_AUTOSIZE | cv2.WINDOW_GUI_NORMAL
        )
        cv2.imshow(WINDOW_NAME, self.compose_display())
        cv2.setMouseCallback(WINDOW_NAME, self.on_mouse)

        while True:
            if self.dirty:
                cv2.imshow(WINDOW_NAME, self.compose_display())
                self.dirty = False

            key = cv2.waitKeyEx(16)
            if key == 27:
                if self.cage_drag is not None:
                    self.cage_drag = None
                    self.undo()
                    self.status_message = "Arrasto da linha cancelado."
                    continue
                if self.adding_stage is not None:
                    self.cancel_adding_pair()
                    continue
                break
            if key in (ord("+"), ord("=")):
                self._zoom_active_pane(1)
            elif key in (ord("-"), ord("_")):
                self._zoom_active_pane(-1)
            elif key == ord("]"):
                self._set_opacity(int(round(min(1.0, self.opacity + 0.05) * 100)))
            elif key == ord("["):
                self._set_opacity(int(round(max(0.0, self.opacity - 0.05) * 100)))
            elif key in (ord("1"), ord("a"), ord("A")):
                self.mode = "A"
                self.status_message = "Target normal."
                self.dirty = True
            elif key in (ord("2"), ord("b"), ord("B")):
                self.mode = "B"
                self.status_message = "Target mostrando o warp da camera."
                self.dirty = True
            elif key in (ord("3"), ord("c"), ord("C")):
                self.mode = "C"
                self.status_message = "Target comparando warp e background."
                self.dirty = True
            elif key in (ord("n"), ord("N")):
                self.start_adding_pair()
            elif key in (ord("x"), ord("X")):
                self.cancel_adding_pair()
            elif key in (ord("d"), ord("D"), 8, 127, 0xFFFF, 0x01000007):
                self.delete_focused_point()
            elif key in (ord("u"), ord("U")):
                self.undo()
            elif key in (ord("r"), ord("R")):
                self.reset()
            elif key in (ord("s"), ord("S")):
                self.save()
            elif key in (ord("o"), ord("O")):
                self.overlay_enabled = not self.overlay_enabled
                self.status_message = (
                    "Overlay amarelo ligado."
                    if self.overlay_enabled
                    else "Overlay amarelo desligado."
                )
                self.dirty = True
            elif key in (ord("m"), ord("M")):
                self.enter_projection_mode()
            elif key in (ord("p"), ord("P")):
                self.enter_point_mode()
            elif key in (ord("f"), ord("F")):
                self.fit_images()
            elif key in (ord("l"), ord("L")):
                self.layout = (
                    "horizontal" if self.layout == "vertical" else "vertical"
                )
                self.fit_images()
                self.status_message = f"Layout {self.layout}."

            if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                break

        cv2.destroyWindow(WINDOW_NAME)


def main() -> int:
    args = parse_args()
    try:
        tuner = HomographyTuner(
            image_path=Path(args.image),
            background_path=Path(args.background),
            points_path=Path(args.points_json) if args.points_json else None,
            output_path=Path(args.output_json),
        )
        print(f"[*] Imagem: {tuner.image_path}")
        print(f"[*] Background: {tuner.background_path}")
        print(f"[*] Target: {tuner.background.shape[1]}x{tuner.background.shape[0]}")
        print(f"[*] Pontos: {len(tuner.point_ids)}")
        print(
            "[*] No modo Projection, arraste canto/aresta da cage amarela. "
            "O alterna overlay; 1/2/3 visualizam; U, R, S e ESC controlam."
        )
        tuner.run()
    except (OSError, ValueError, RuntimeError, json.JSONDecodeError, cv2.error) as error:
        print(f"[ERROR] {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
