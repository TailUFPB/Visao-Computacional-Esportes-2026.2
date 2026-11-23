"""Refinamento visual de uma homografia manual com uma única matriz 3x3."""

import argparse
import copy
import json
import sys
import unicodedata
from pathlib import Path

import cv2
import numpy as np

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from src.homography.line_fit import (  # noqa: E402
    LINE_FIT_ACCEPTABLE_M,
    LINE_FIT_EXCELLENT_M,
    LineFitResult,
    LineFitScorer,
    refine_homography,
)
from src.homography.reference_frame import (  # noqa: E402
    DEFAULT_SAMPLE_COUNT,
    load_or_extract_reference_frame,
)


WINDOW_NAME = "Homography tuner"
# Meia quadra FIBA 3x3 em escala (30 px/m), gerada por scripts/make_3x3_template.py,
# em cada orientação: lado da imagem onde fica a cesta.
COURT_TEMPLATES = {
    "right": Path("assets/court_3x3_template_right.png"),  # LPB (câmera lateral)
    "top": Path("assets/court_3x3_template.png"),          # drone / outdoor
    "left": Path("assets/court_3x3_template_left.png"),
}
DEFAULT_BASKET_SIDE = "right"
# Faixa de baixo do frame ignorada na conferência pelas linhas: placar e logos
# da transmissão têm texto branco que seria confundido com linha da quadra.
DEFAULT_IGNORE_BOTTOM = 0.12
LINE_FIT_COLORS = {  # BGR, para o overlay colorido pelo erro
    "excellent": (60, 220, 60),
    "acceptable": (0, 215, 255),
    "bad": (60, 60, 240),
    "missing": (170, 170, 170),
}
VERDICT_COLORS = {
    "EXCELENTE": (60, 230, 60),
    "BOM": (30, 200, 255),
    "REVISAR": (50, 70, 240),
    "AMBIGUO": (50, 70, 240),
    "SEM LINHAS": (130, 130, 130),
}
DEFAULT_CALIBRATION_DIR = Path("assets/calibration")
INFO_PANEL_WIDTH = 430
POINT_PICK_RADIUS = 14
STATUS_LINE_CHARS = 46
STATUS_MAX_LINES = 3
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


# Raio da lupa (em px no pane) dentro do qual ela é ativada
MAGNIFIER_TRIGGER_RADIUS = 60
MAGNIFIER_ZOOM = 3
MAGNIFIER_HALF = 40   # extrai região de 80×80 px ao redor do cursor
MAGNIFIER_OUT = 240   # tamanho do quadrado ampliado


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Cria ou refina visualmente uma homografia manual.",
        epilog=(
            "Exemplo rápido: uv run python scripts/homography_tuner.py "
            "--video videos/Jogo12.mp4  (extrai a quadra sem jogadores e salva "
            "em assets/calibration/Jogo12.json). Para drone/outdoor, acrescente "
            "--basket-side top."
        ),
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--video",
        help=(
            "Vídeo da câmera fixa. O tuner extrai sozinho um frame sem jogadores "
            "(mediana de vários frames) e calibra sobre ele."
        ),
    )
    source.add_argument("--image", help="Imagem da câmera (alternativa a --video).")
    parser.add_argument(
        "--basket-side",
        choices=list(COURT_TEMPLATES),
        default=DEFAULT_BASKET_SIDE,
        help=(
            "De que lado do vídeo fica a cesta; escolhe o template no mesmo sentido. "
            "right = LPB (padrão), top = drone/outdoor, left = cesta à esquerda."
        ),
    )
    parser.add_argument(
        "--background",
        help="Outro template da quadra (substitui --basket-side).",
    )
    parser.add_argument(
        "--points-json",
        help=(
            "JSON de pontos existente para continuar ou usar como ponto de partida. "
            "Se omitido e o JSON de saída já existir, a calibração continua dele."
        ),
    )
    parser.add_argument(
        "--output-json",
        help=(
            "Destino do JSON refinado "
            f"(padrão: {DEFAULT_CALIBRATION_DIR}/<nome do vídeo ou imagem>.json)."
        ),
    )
    parser.add_argument(
        "--ignore-bottom",
        type=float,
        default=DEFAULT_IGNORE_BOTTOM,
        metavar="FRACAO",
        help=(
            "Fração de baixo do frame ignorada na conferência pelas linhas, por causa "
            f"do placar da transmissão (padrão: {DEFAULT_IGNORE_BOTTOM}; use 0 no drone)."
        ),
    )
    video_options = parser.add_argument_group("frame de referência (com --video)")
    video_options.add_argument(
        "--start",
        type=float,
        default=0.0,
        metavar="SEG",
        help="Início do trecho usado na mediana, em segundos (padrão: 0).",
    )
    video_options.add_argument(
        "--end",
        type=float,
        default=None,
        metavar="SEG",
        help="Fim do trecho usado na mediana, em segundos (padrão: fim do vídeo).",
    )
    video_options.add_argument(
        "--median-frames",
        type=int,
        default=DEFAULT_SAMPLE_COUNT,
        metavar="N",
        help=f"Quantidade de frames na mediana (padrão: {DEFAULT_SAMPLE_COUNT}).",
    )
    video_options.add_argument(
        "--refresh-frame",
        action="store_true",
        help="Extrai o frame de novo mesmo que já exista um salvo.",
    )
    parser.add_argument(
        "--pixels-per-meter",
        type=float,
        default=None,
        help=(
            "Escala do template em px por metro. Normalmente não é preciso: é lida "
            "do JSON gerado com o template (assets/dst_homo_3x3.json, 30 px/m)."
        ),
    )
    parser.add_argument(
        "--court-size",
        default=None,
        metavar="LARGURAxALTURA",
        help=(
            "Legado, para templates sem escala conhecida (ex.: Background_2.png): "
            "dimensões em metros, no formato 'L,A', que a imagem inteira representa. "
            "Ignorado quando o template tem escala própria."
        ),
    )
    args = parser.parse_args()
    if args.background is None:
        args.background = str(COURT_TEMPLATES[args.basket_side])
    return args


def require_image(path: Path, label: str) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(f"{label} não encontrada: {path}")
    # fromfile + imdecode aceita caminhos com acento no Windows (cv2.imread não).
    image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Não foi possível carregar {label.lower()}: {path}")
    return image


def portable_path(path: Path) -> str:
    """Caminho relativo à raiz do repositório quando possível, para o JSON abrir em outra máquina."""
    resolved = path.resolve()
    try:
        return resolved.relative_to(REPOSITORY_ROOT).as_posix()
    except ValueError:
        return str(resolved)


def ascii_text(text: str) -> str:
    """cv2.putText não desenha acentos; troca por letras sem acento."""
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")


def load_template_scale(background_path: Path) -> dict | None:
    """Procura, ao lado do template, o JSON gerado junto com ele (make_3x3_template.py).

    Esse JSON informa ``pixels_per_meter`` e ``margin_px``, o que permite medir o
    erro em metros reais e posicionar a moldura inicial nos cantos da quadra.
    Retorna None para templates sem escala conhecida (ex.: Background_2.png).
    """
    for candidate in sorted(background_path.parent.glob("*.json")):
        try:
            data = json.loads(candidate.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(data, dict) or "pixels_per_meter" not in data:
            continue
        if Path(str(data.get("template_image", ""))).name == background_path.name:
            return data
    return None


def resolve_session_paths(args: argparse.Namespace) -> tuple[Path, Path, Path | None]:
    """Define imagem, JSON de saída e JSON de partida a partir dos argumentos.

    Retorna (imagem, saída, pontos). Com --video, extrai (ou reaproveita) o
    frame mediano. Sem --output-json, salva em assets/calibration/<nome>.json.
    Sem --points-json, continua do JSON de saída se ele já existir.
    """
    if args.video:
        video_path = Path(args.video)
        image_path, extracted = load_or_extract_reference_frame(
            video_path,
            sample_count=args.median_frames,
            start_seconds=args.start,
            end_seconds=args.end,
            refresh=args.refresh_frame,
        )
        action = "extraído" if extracted else "reaproveitado (use --refresh-frame para refazer)"
        print(f"[*] Frame de referência {action}: {image_path}")
        name = video_path.stem
    else:
        image_path = Path(args.image)
        name = image_path.stem

    output_path = (
        Path(args.output_json)
        if args.output_json
        else DEFAULT_CALIBRATION_DIR / f"{name}.json"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)

    points_path = Path(args.points_json) if args.points_json else None
    if points_path is None and output_path.is_file():
        saved = json.loads(output_path.read_text(encoding="utf-8"))
        saved_target = saved.get("imagem_target") or saved.get("metadata", {}).get(
            "target_template"
        )
        if saved_target and Path(saved_target).name != Path(args.background).name:
            raise ValueError(
                f"Já existe uma calibração em {output_path}, feita sobre "
                f"'{Path(saved_target).name}', e agora o template é "
                f"'{Path(args.background).name}'.\n"
                "  Para começar do zero, salve em outro arquivo com --output-json "
                "ou renomeie o JSON existente."
            )
        print(f"[*] Continuando a calibração existente: {output_path}")
        points_path = output_path
    return image_path, output_path, points_path


class HomographyTuner:
    def __init__(
        self,
        image_path: Path,
        background_path: Path,
        points_path: Path | None,
        output_path: Path,
        court_size_m: tuple[float, float] | None = None,
        video_path: Path | None = None,
        pixels_per_meter: float | None = None,
        ignore_bottom_fraction: float = DEFAULT_IGNORE_BOTTOM,
    ) -> None:
        self.image_path = image_path
        self.video_path = video_path
        self.background_path = background_path
        self.points_path = points_path
        self.fresh_calibration = points_path is None
        self.output_path = output_path
        self.image = require_image(image_path, "Imagem original")
        self.background = require_image(background_path, "Background")

        # Escala do template (metros por pixel, eixos x e y). Prioridade:
        # --pixels-per-meter > JSON do template > --court-size (legado, divide a
        # imagem inteira) > desconhecida (erro só em pixels).
        self.template_scale = load_template_scale(background_path)
        self.meters_per_px: tuple[float, float] | None = None
        self.scale_source = "desconhecida"
        if pixels_per_meter is None and self.template_scale is not None:
            pixels_per_meter = float(self.template_scale["pixels_per_meter"])
            self.scale_source = f"template ({pixels_per_meter:g} px/m)"
        elif pixels_per_meter is not None:
            self.scale_source = f"--pixels-per-meter ({pixels_per_meter:g} px/m)"
        if pixels_per_meter is not None:
            self.meters_per_px = (1.0 / pixels_per_meter, 1.0 / pixels_per_meter)
        elif court_size_m is not None:
            bg_h, bg_w = self.background.shape[:2]
            self.meters_per_px = (court_size_m[0] / bg_w, court_size_m[1] / bg_h)
            self.scale_source = (
                f"--court-size {court_size_m[0]:g}x{court_size_m[1]:g} m sobre a imagem inteira"
            )

        # Conferência independente dos cliques: encaixe nas linhas do chão.
        # Só com escala isotrópica conhecida (px/m), para o erro sair em metros.
        self.line_fit: LineFitResult | None = None
        self.line_scorer: LineFitScorer | None = None
        if pixels_per_meter is not None:
            self.line_scorer = LineFitScorer(
                self.image, self.background, pixels_per_meter, ignore_bottom_fraction
            )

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
            if self.template_scale is not None and "court_corners_px" in self.template_scale:
                # Moldura inicial nos cantos da quadra, não nas bordas da margem.
                # Ordena como os cantos da imagem da câmera (sup. esq., sup. dir.,
                # inf. dir., inf. esq.) para a moldura inicial não começar girada.
                corners = np.asarray(self.template_scale["court_corners_px"], dtype=float)
                center = corners.mean(axis=0)
                angles = np.arctan2(corners[:, 1] - center[1], corners[:, 0] - center[0])
                ordered = corners[np.argsort(angles)]  # sentido horário na tela
                start = int(np.argmin(ordered.sum(axis=1)))  # superior esquerdo
                target_corners = [tuple(c) for c in np.roll(ordered, -start, axis=0)]
            elif self.template_scale is not None:
                margin = float(self.template_scale.get("margin_px", 0))
                ppm = float(self.template_scale["pixels_per_meter"])
                right = margin + ppm * float(self.template_scale["court_width_meters"])
                bottom = margin + ppm * float(self.template_scale["court_depth_meters"])
                target_corners = [
                    (margin, margin), (right, margin), (right, bottom), (margin, bottom),
                ]
            self.input_data = {
                "imagem_original": portable_path(image_path),
                "imagem_target": portable_path(background_path),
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
            if not saved_target and "metadata" in self.input_data:
                saved_target = self.input_data["metadata"].get("target_template")
            if saved_target:
                expected_name = Path(saved_target).name
                current_name = background_path.name
                if expected_name.lower() != current_name.lower():
                    raise ValueError(
                        f"O JSON foi criado para '{expected_name}', mas você passou '{current_name}'.\n"
                        f"  Corrija: --background assets/{expected_name}\n"
                        "  Ou omita --points-json para começar uma calibração nova."
                    )

        self.point_ids, self.source_points, self.target_points = self._load_points()
        self.initial_point_ids = self.point_ids.copy()
        self.initial_target_points = self.target_points.copy()
        self.next_point_id = max(self.point_ids, default=0) + 1
        self.initial_next_point_id = self.next_point_id

        self.homography: np.ndarray | None = None
        self.target_to_camera: np.ndarray | None = None
        # Métricas em metros (preenchidas por _update_metrics)
        self.errors_m: np.ndarray | None = None
        self.mean_error_m: float = float("inf")
        self.max_error_m: float = float("inf")
        self.worst_point_id: int | None = None
        # Lupa: coordenadas do cursor no pane source (px) — None = desativada
        self.magnifier_pane_pos: tuple[int, int] | None = None
        self.target_anchors = np.empty((0, 2), dtype=np.float32)
        self.camera_anchors = np.empty((0, 2), dtype=np.float32)
        self.inliers = np.zeros(len(self.point_ids), dtype=bool)
        self.errors = np.full(len(self.point_ids), np.inf, dtype=np.float64)
        self.mean_error = float("inf")
        self.mean_inlier_error = float("inf")
        self.save_consistency_error = float("inf")
        self.save_consistency_reason: str | None = "homography not initialized"

        self.mode = "A"
        self.edit_mode = "points"
        self.opacity = 0.55
        self.overlay_enabled = False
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
        original = self.input_data.get("pontos_original") or self.input_data.get("src_homo")
        target = self.input_data.get("pontos_target") or self.input_data.get("dst_homo")
        if original is None or target is None:
            raise ValueError(
                "O JSON precisa conter 'pontos_original'/'pontos_target' ou 'src_homo'/'dst_homo'."
            )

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
        raw_source_points = self.source_points.copy()
        raw_target_points = self.target_points.copy()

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

        # Preserva os pontos originais carregados do JSON para edição direta no Modo Pontos
        self.source_points = raw_source_points
        self.target_points = raw_target_points
        self.edit_mode = "points"
        self._update_metrics(self.homography, mask)
        self.status_message = "MODO PONTOS: clique e arraste para ajustar correspondencias (D=deletar, N=novo)."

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

        # Converter erros para metros se a escala do template é conhecida
        if self.meters_per_px is not None and count > 0:
            sx, sy = self.meters_per_px
            diff = projected - self.target_points
            self.errors_m = np.sqrt((diff[:, 0] * sx) ** 2 + (diff[:, 1] * sy) ** 2)
            self.mean_error_m = float(self.errors_m.mean())
            self.max_error_m = float(self.errors_m.max())
            worst_idx = int(np.argmax(self.errors_m))
            self.worst_point_id = (
                self.point_ids[worst_idx] if worst_idx < len(self.point_ids) else None
            )
        else:
            self.errors_m = None
            self.mean_error_m = float("inf")
            self.max_error_m = float("inf")
            self.worst_point_id = None

        if self.line_scorer is not None and count >= 4 and np.isfinite(homography).all():
            try:
                self.line_fit = self.line_scorer.score(homography)
            except np.linalg.LinAlgError:
                self.line_fit = None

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

    # ------------------------------------------------------------------
    # Snap to lines (tecla K)
    # ------------------------------------------------------------------

    def snap_points_to_lines(self) -> None:
        """Move cada ponto source para a linha branca mais próxima (≤ 10px).

        Detecta marcações brancas da quadra via threshold+Canny+Hough e
        puxa cada ponto de controle para o ponto mais próximo na linha
        detectada, desde que esteja a ≤ SNAP_THRESHOLD_PX pixels.
        Só opera no modo 'points'; no modo 'projection' exibe aviso.
        """
        if self.edit_mode != "points":
            self.status_message = "Snap: ativo apenas no modo PONTOS (tecla P)."
            self.dirty = True
            return

        SNAP_THRESHOLD_PX = 10

        gray = cv2.cvtColor(self.image, cv2.COLOR_BGR2GRAY)
        # Isolamos linhas brancas brilhantes (marcações da quadra)
        _, thresh = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY)
        edges = cv2.Canny(thresh, 50, 150)
        lines = cv2.HoughLinesP(
            edges, 1, np.pi / 180,
            threshold=60, minLineLength=30, maxLineGap=15,
        )
        if lines is None:
            self.status_message = "Snap: nenhuma linha branca detectada na imagem."
            self.dirty = True
            return

        new_source = self.source_points.copy()
        snapped = 0

        for i, pt in enumerate(new_source):
            best_dist = float("inf")
            best_proj: np.ndarray | None = None
            for line in lines:
                x1, y1, x2, y2 = line[0]
                p1 = np.array([x1, y1], dtype=np.float32)
                p2 = np.array([x2, y2], dtype=np.float32)
                seg = p2 - p1
                seg_len_sq = float(np.dot(seg, seg))
                if seg_len_sq < 1e-9:
                    continue
                t = float(np.clip(np.dot(pt - p1, seg) / seg_len_sq, 0.0, 1.0))
                proj = p1 + t * seg
                dist = float(np.linalg.norm(pt - proj))
                if dist < best_dist:
                    best_dist = dist
                    best_proj = proj
            if best_dist <= SNAP_THRESHOLD_PX and best_proj is not None:
                new_source[i] = best_proj
                snapped += 1

        if snapped == 0:
            self.status_message = (
                f"Snap: nenhum ponto a ≤{SNAP_THRESHOLD_PX}px de uma linha branca."
            )
            self.dirty = True
            return

        self._remember_state()
        self.source_points = new_source.astype(np.float32)
        if self.recalculate():
            self.status_message = f"Snap: {snapped} ponto(s) ajustados às linhas. U desfaz."
        else:
            self.status_message = "Snap: ajuste rejeitado (H inválida). U desfaz."

    # ------------------------------------------------------------------
    # Magnifier lens
    # ------------------------------------------------------------------

    def _draw_magnifier(
        self,
        pane: np.ndarray,
        pane_x: int,
        pane_y: int,
    ) -> None:
        """Sobrepõe uma lupa 3× no canto superior direito do pane source."""
        h, w = pane.shape[:2]
        half = MAGNIFIER_HALF
        out = MAGNIFIER_OUT

        x0 = max(0, pane_x - half)
        y0 = max(0, pane_y - half)
        x1 = min(w, pane_x + half)
        y1 = min(h, pane_y + half)
        region = pane[y0:y1, x0:x1]
        if region.size == 0:
            return

        magnified = cv2.resize(region, (out, out), interpolation=cv2.INTER_NEAREST)

        # Mira central
        cx, cy = out // 2, out // 2
        cv2.line(magnified, (cx - 12, cy), (cx + 12, cy), (0, 255, 100), 1, cv2.LINE_AA)
        cv2.line(magnified, (cx, cy - 12), (cx, cy + 12), (0, 255, 100), 1, cv2.LINE_AA)

        # Borda da lupa
        cv2.rectangle(magnified, (0, 0), (out - 1, out - 1), (0, 200, 255), 2)

        # Rótulo "LUPA 3×"
        cv2.putText(
            magnified, "LUPA 3x", (4, out - 6),
            cv2.FONT_HERSHEY_SIMPLEX, 0.36, (0, 200, 255), 1, cv2.LINE_AA,
        )

        # Posicionar no canto superior direito do pane
        px_start = w - out - 10
        py_start = 10
        if px_start >= 0 and py_start + out <= h:
            pane[py_start : py_start + out, px_start : px_start + out] = magnified

    # ------------------------------------------------------------------
    # Tooltip de ponto
    # ------------------------------------------------------------------

    def _draw_point_tooltip(
        self,
        pane: np.ndarray,
        pane_x: int,
        pane_y: int,
        point_id: int,
        error_px: float,
        error_m: float | None,
    ) -> None:
        """Tooltip flutuante com ID e erro do ponto sob o cursor."""
        if error_m is not None and np.isfinite(error_m):
            text = f"#{point_id}  {error_px:.1f}px  {error_m:.2f}m"
        else:
            text = f"#{point_id}  {error_px:.1f}px"

        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.44
        thickness = 1
        (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)

        h, w = pane.shape[:2]
        # Acima e à direita do ponto; clamped às bordas do pane
        tx = int(np.clip(pane_x + 14, 2, w - tw - 6))
        ty = int(np.clip(pane_y - 14, th + 4, h - 4))

        # Fundo escuro semitransparente
        cv2.rectangle(
            pane,
            (tx - 3, ty - th - 3),
            (tx + tw + 3, ty + baseline + 1),
            (25, 25, 25),
            -1,
        )
        cv2.rectangle(
            pane,
            (tx - 3, ty - th - 3),
            (tx + tw + 3, ty + baseline + 1),
            (80, 80, 80),
            1,
        )
        cv2.putText(pane, text, (tx, ty), font, scale, (210, 210, 210), thickness, cv2.LINE_AA)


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

    def _draw_line_fit(self, pane: np.ndarray, transform: np.ndarray) -> None:
        """Pinta os trechos de linha conferidos pela cor do erro (verde/amarelo/vermelho/cinza)."""
        fit = self.line_fit
        if fit is None or len(fit.camera_points) == 0:
            return
        pane_points = cv2.transform(
            fit.camera_points.reshape(-1, 1, 2), transform
        ).reshape(-1, 2)
        errors = fit.errors_m
        colors = np.empty((len(errors), 3), dtype=np.uint8)
        colors[:] = LINE_FIT_COLORS["missing"]
        found = np.isfinite(errors)
        colors[found & (errors < LINE_FIT_EXCELLENT_M)] = LINE_FIT_COLORS["excellent"]
        colors[found & (errors >= LINE_FIT_EXCELLENT_M) & (errors < LINE_FIT_ACCEPTABLE_M)] = (
            LINE_FIT_COLORS["acceptable"]
        )
        colors[found & (errors >= LINE_FIT_ACCEPTABLE_M)] = LINE_FIT_COLORS["bad"]
        height, width = pane.shape[:2]
        xs = np.round(pane_points[:, 0]).astype(int)
        ys = np.round(pane_points[:, 1]).astype(int)
        for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1)):  # ponto de 2x2 px
            px, py = xs + dx, ys + dy
            inside = (px >= 0) & (px < width) & (py >= 0) & (py < height)
            pane[py[inside], px[inside]] = colors[inside]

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
                self._draw_line_fit(pane, transform)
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
            is_hovered = self.hovered_index == index
            is_focused = self.focused_index == index

            if projection_mode:
                color = (110, 175, 110) if is_inlier else (90, 90, 170)
                radius = 4
            else:
                color = (50, 220, 80) if is_inlier else (35, 45, 240)
                radius = 11 if (is_hovered or is_focused) else 8

            if not projection_mode and (is_focused or is_hovered):
                cv2.circle(pane, center_xy, radius + 4, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.circle(pane, center_xy, radius + 1, (0, 0, 0), -1, cv2.LINE_AA)
            cv2.circle(pane, center_xy, radius, color, -1, cv2.LINE_AA)

            if not projection_mode:
                label_x = center_xy[0] + 11
                label_y = center_xy[1] - 8
                cv2.putText(
                    pane,
                    str(point_id),
                    (label_x, label_y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.50,
                    (0, 0, 0),
                    3,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    pane,
                    str(point_id),
                    (label_x, label_y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.50,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )

        if projection_mode:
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
            cage_color = (0, 220, 255) if space == "source" else (100, 100, 100)
            cv2.polylines(
                pane,
                [cage_polyline],
                True,
                cage_color,
                2,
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
                    10 if selected else 7,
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
                    11 if selected else 8,
                    (20, 20, 20),
                    1,
                )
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

        # Banners de instrução ao adicionar par
        if space == "source" and self.adding_stage == "source":
            banner = "▶ Clique aqui para marcar o ponto na câmera"
            banner_bg = (20, 90, 160)
            cv2.rectangle(pane, (0, pane_height - 28), (pane_width, pane_height), banner_bg, -1)
            cv2.putText(
                pane, banner, (10, pane_height - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.44, (255, 255, 255), 1, cv2.LINE_AA,
            )
        elif space == "target" and self.adding_stage == "target":
            banner = "▶ Clique aqui para marcar o ponto correspondente no background"
            banner_bg = (20, 130, 80)
            cv2.rectangle(pane, (0, pane_height - 28), (pane_width, pane_height), banner_bg, -1)
            cv2.putText(
                pane, banner, (10, pane_height - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.40, (255, 255, 255), 1, cv2.LINE_AA,
            )

        # Lupa: ativada quando o cursor está perto de um ponto no pane source
        if space == "source" and self.magnifier_pane_pos is not None:
            mx, my = self.magnifier_pane_pos
            self._draw_magnifier(pane, mx, my)

        # Tooltip do ponto sob hover
        if (
            space == "source"
            and not projection_mode
            and self.hovered_index is not None
            and self.hovered_space == "source"
            and self.hovered_index < len(self.point_ids)
        ):
            hov_pt = self.source_points[self.hovered_index]
            hov_x, hov_y = self._image_to_pane(space, hov_pt, pane_width, pane_height)
            hov_err_px = (
                float(self.errors[self.hovered_index])
                if self.hovered_index < len(self.errors)
                else float("inf")
            )
            hov_err_m = (
                float(self.errors_m[self.hovered_index])
                if self.errors_m is not None and self.hovered_index < len(self.errors_m)
                else None
            )
            self._draw_point_tooltip(
                pane,
                int(round(hov_x)),
                int(round(hov_y)),
                self.point_ids[self.hovered_index],
                hov_err_px,
                hov_err_m,
            )

        return pane

    def _information_panel(self, height: int) -> np.ndarray:
        panel = np.full((height, INFO_PANEL_WIDTH, 3), 28, dtype=np.uint8)
        projection_mode = self.edit_mode == "projection"
        source_height, source_width = self.image.shape[:2]
        target_height, target_width = self.background.shape[:2]

        # ------------------------------------------------------------------
        # Header
        # ------------------------------------------------------------------
        header_h = 34
        header_color = (45, 45, 45)
        cv2.rectangle(panel, (6, 4), (INFO_PANEL_WIDTH - 6, header_h), header_color, -1)
        cv2.rectangle(panel, (6, 4), (INFO_PANEL_WIDTH - 6, header_h), (70, 70, 70), 1)
        cv2.putText(
            panel, "HOMOGRAPHY TUNER",
            (14, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 220, 255), 1, cv2.LINE_AA,
        )
        out_name = self.output_path.name
        cv2.putText(
            panel, ascii_text(out_name)[:36],
            (14, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (130, 130, 130), 1, cv2.LINE_AA,
        )

        y = header_h + 8

        # ------------------------------------------------------------------
        # Modo
        # ------------------------------------------------------------------
        mode_h = 42
        mode_bg = (50, 30, 10) if projection_mode else (12, 42, 22)
        mode_border = (200, 120, 20) if projection_mode else (40, 180, 80)
        mode_text = "MODO: PROJECAO (M)" if projection_mode else "MODO: PONTOS (P)"
        mode_hint = "Arrastar cage amarela" if projection_mode else "Arrastar / N: Novo / D: Deletar / K: Snap"
        cv2.rectangle(panel, (6, y), (INFO_PANEL_WIDTH - 6, y + mode_h), mode_bg, -1)
        cv2.rectangle(panel, (6, y), (INFO_PANEL_WIDTH - 6, y + mode_h), mode_border, 1)
        cv2.putText(
            panel, mode_text,
            (14, y + 17), cv2.FONT_HERSHEY_SIMPLEX, 0.46,
            (255, 170, 70) if projection_mode else (70, 240, 120), 1, cv2.LINE_AA,
        )
        cv2.putText(
            panel, mode_hint,
            (14, y + 33), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (170, 170, 170), 1, cv2.LINE_AA,
        )
        y += mode_h + 8

        # ------------------------------------------------------------------
        # Metricas
        # ------------------------------------------------------------------
        n_pts = len(self.point_ids)
        n_inliers = int(self.inliers.sum()) if n_pts > 0 else 0
        inlier_ratio = n_inliers / max(n_pts, 1)

        metrics_h = 132
        cv2.rectangle(panel, (6, y), (INFO_PANEL_WIDTH - 6, y + metrics_h), (32, 32, 32), -1)
        cv2.rectangle(panel, (6, y), (INFO_PANEL_WIDTH - 6, y + metrics_h), (55, 55, 55), 1)
        cv2.putText(
            panel, "METRICAS DE PRECISAO",
            (14, y + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 200, 240), 1, cv2.LINE_AA,
        )
        cv2.line(panel, (6, y + 20), (INFO_PANEL_WIDTH - 6, y + 20), (55, 55, 55), 1)

        # Barra de inliers
        bar_x0, bar_x1 = 14, INFO_PANEL_WIDTH - 14
        bar_w = bar_x1 - bar_x0
        bar_y = y + 27
        filled = int(bar_w * inlier_ratio)
        bar_color = (
            (50, 200, 80) if inlier_ratio >= 0.75 else
            (30, 180, 220) if inlier_ratio >= 0.50 else
            (50, 60, 220)
        )
        cv2.rectangle(panel, (bar_x0, bar_y), (bar_x1, bar_y + 10), (45, 45, 45), -1)
        if filled > 0:
            cv2.rectangle(panel, (bar_x0, bar_y), (bar_x0 + filled, bar_y + 10), bar_color, -1)
        cv2.putText(
            panel, f"{n_inliers}/{n_pts} inliers ({inlier_ratio:.0%})",
            (bar_x0, bar_y + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (210, 210, 210), 1, cv2.LINE_AA,
        )

        # Encaixe nas linhas do chão: a métrica de precisão (independe dos cliques)
        fit = self.line_fit
        if fit is not None and len(fit.camera_points) > 0:
            verdict = fit.verdict
            median_text = (
                f"{fit.median_m * 100:.0f} cm" if np.isfinite(fit.median_m) else "sem linhas"
            )
            p90_text = f"{fit.p90_m * 100:.0f} cm" if np.isfinite(fit.p90_m) else "-"
            sharpness_text = (
                f"{fit.sharpness:.1f}x" if np.isfinite(fit.sharpness) else "-"
            )
            cv2.putText(
                panel, f"Encaixe nas linhas: {median_text}  [{verdict}]",
                (14, y + 70), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                VERDICT_COLORS[verdict], 1, cv2.LINE_AA,
            )
            cv2.putText(
                panel,
                f"Linhas achadas: {fit.found_fraction:.0%}   "
                f"90% < {p90_text}   nitidez {sharpness_text}",
                (14, y + 88), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (170, 170, 170), 1, cv2.LINE_AA,
            )
        elif self.line_scorer is None:
            cv2.putText(
                panel, "Sem escala do template: encaixe indisponivel",
                (14, y + 70), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (130, 130, 130), 1, cv2.LINE_AA,
            )
        else:
            cv2.putText(
                panel, "Encaixe nas linhas: nenhuma linha visivel",
                (14, y + 70), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (130, 130, 130), 1, cv2.LINE_AA,
            )
        cv2.putText(
            panel, "O = cores: verde<10cm amarelo<25cm vermelho>25 cinza=sem linha",
            (14, y + 104), cv2.FONT_HERSHEY_SIMPLEX, 0.31, (120, 120, 120), 1, cv2.LINE_AA,
        )

        # Erro nos pontos clicados: mede o ajuste, não a precisão.
        if n_pts <= 4:
            points_text = f"Pontos: {n_pts} (sem conferencia: erro sempre 0)"
        elif self.errors_m is not None and np.isfinite(self.mean_error_m):
            points_text = f"Pontos (ajuste): {self.mean_error_m * 100:.1f} cm - nao mede precisao"
        else:
            points_text = f"Pontos (ajuste): {self._metric_text(self.mean_error)}"
        cv2.putText(
            panel, points_text,
            (14, y + 122), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (140, 140, 140), 1, cv2.LINE_AA,
        )
        y += metrics_h + 8

        # ------------------------------------------------------------------
        # Visualizacao
        # ------------------------------------------------------------------
        view_h = 42
        cv2.rectangle(panel, (6, y), (INFO_PANEL_WIDTH - 6, y + view_h), (32, 32, 32), -1)
        cv2.rectangle(panel, (6, y), (INFO_PANEL_WIDTH - 6, y + view_h), (55, 55, 55), 1)
        cv2.putText(
            panel, "VISUALIZACAO",
            (14, y + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 200, 240), 1, cv2.LINE_AA,
        )
        cv2.line(panel, (6, y + 20), (INFO_PANEL_WIDTH - 6, y + 20), (55, 55, 55), 1)
        modes_text = ["[1] Normal", "[2] Warp", "[3] Overlay"]
        mode_colors = [(180, 180, 180)] * 3
        mode_active = {"A": 0, "B": 1, "C": 2}[self.mode]
        mode_colors[mode_active] = (0, 220, 255)
        mx = 14
        for i, (mt, mc) in enumerate(zip(modes_text, mode_colors)):
            cv2.putText(panel, mt, (mx, y + 35), cv2.FONT_HERSHEY_SIMPLEX, 0.38, mc, 1, cv2.LINE_AA)
            mx += 130
        y += view_h + 8

        # ------------------------------------------------------------------
        # Atalhos (grid 2 colunas)
        # ------------------------------------------------------------------
        shortcuts = [
            ("M", "Projecao"),   ("P", "Pontos"),
            ("N", "Novo par"),   ("D", "Deletar"),
            ("K", "Snap linhas"),("O", "Overlay"),
            ("[ ]", "Opacidade"),("F", "Fit view"),
            ("U", "Desfazer"),   ("R", "Reset"),
            ("A", "Ajuste auto"),("S", "Salvar"),
            ("ESC", "Sair"),
        ]
        row_h = 16
        short_h = 6 + (len(shortcuts) + 1) // 2 * row_h + 24
        cv2.rectangle(panel, (6, y), (INFO_PANEL_WIDTH - 6, y + short_h), (32, 32, 32), -1)
        cv2.rectangle(panel, (6, y), (INFO_PANEL_WIDTH - 6, y + short_h), (55, 55, 55), 1)
        cv2.putText(
            panel, "ATALHOS",
            (14, y + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 200, 240), 1, cv2.LINE_AA,
        )
        cv2.line(panel, (6, y + 20), (INFO_PANEL_WIDTH - 6, y + 20), (55, 55, 55), 1)
        col_w = (INFO_PANEL_WIDTH - 28) // 2
        sy0 = y + 34
        for i in range(0, len(shortcuts), 2):
            row = i // 2
            py = sy0 + row * row_h
            for col_idx, (key, desc) in enumerate(shortcuts[i:i+2]):
                px = 14 + col_idx * col_w
                cv2.putText(panel, f"[{key}]", (px, py),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 200, 255), 1, cv2.LINE_AA)
                cv2.putText(panel, desc, (px + 40, py),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.38, (190, 190, 190), 1, cv2.LINE_AA)
        y += short_h + 8

        # ------------------------------------------------------------------
        # Status (até 3 linhas)
        # ------------------------------------------------------------------
        lines: list[str] = []
        for word in ascii_text(self.status_message).split():
            # Uma palavra só vai para a linha seguinte quando transborda (sem
            # isso, palavras curtas voltavam para a linha anterior fora de ordem).
            if lines and len(lines[-1]) + len(word) + 1 <= STATUS_LINE_CHARS:
                lines[-1] += " " + word
            else:
                lines.append(word)
        if len(lines) > STATUS_MAX_LINES:
            lines = lines[:STATUS_MAX_LINES]
            lines[-1] = lines[-1][: STATUS_LINE_CHARS - 3] + "..."
        warning = "AINDA LONGE" in self.status_message
        status_h = 8 + 15 * max(1, len(lines))
        if y + status_h > height:
            status_h = max(0, height - y - 4)
        if status_h > 0:
            fill, border, text = (
                ((25, 25, 55), (50, 60, 170), (110, 140, 255))
                if warning
                else ((25, 40, 25), (40, 90, 40), (90, 230, 90))
            )
            cv2.rectangle(panel, (6, y), (INFO_PANEL_WIDTH - 6, y + status_h), fill, -1)
            cv2.rectangle(panel, (6, y), (INFO_PANEL_WIDTH - 6, y + status_h), border, 1)
            for index, line in enumerate(lines):
                cv2.putText(panel, line, (14, y + 16 + 15 * index),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.39, text, 1, cv2.LINE_AA)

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
        self.edit_mode = "projection"
        self._clear_interaction_state()
        self.overlay_enabled = True
        self.status_message = "MODO PROJEÇÃO: arraste cantos p0..p3 ou arestas da cage amarela."
        self.dirty = True
        return True

    def enter_point_mode(self) -> bool:
        self.edit_mode = "points"
        self._clear_interaction_state()
        self.recalculate()
        self.status_message = "MODO PONTOS: clique e arraste os pontos para calibrar (K=Snap, N=Novo, D=Deletar)."
        self.dirty = True
        return True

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
            # Atualizar posição da lupa no pane source
            if space == "source":
                _x, _y, pw, ph = self.pane_rects["source"]
                displayed_pts = [
                    self._image_to_pane("source", pt, pw, ph)
                    for pt in self.source_points
                ]
                if displayed_pts:
                    dists = [
                        float(np.linalg.norm(np.array([pane_x, pane_y]) - np.array(dp)))
                        for dp in displayed_pts
                    ]
                    if min(dists) <= MAGNIFIER_TRIGGER_RADIUS:
                        new_pos = (int(round(pane_x)), int(round(pane_y)))
                        if new_pos != self.magnifier_pane_pos:
                            self.magnifier_pane_pos = new_pos
                            self.dirty = True
                    else:
                        if self.magnifier_pane_pos is not None:
                            self.magnifier_pane_pos = None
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

    def auto_fit(self) -> None:
        """Tecla A: refina a homografia atual para encaixar nas linhas do chão.

        É um refinamento local: corrige até ~1 m a partir da posição atual. O
        resultado só é aplicado se a nota de encaixe melhorar; U desfaz.
        """
        if self.line_scorer is None:
            self.status_message = "Ajuste automatico indisponivel: template sem escala (px/m)."
            self.dirty = True
            return
        if self.homography is None:
            self.status_message = "Ajuste automatico: calibre algo antes (H invalida)."
            self.dirty = True
            return

        if self.template_scale is not None and "court_corners_px" in self.template_scale:
            corners = np.asarray(self.template_scale["court_corners_px"], dtype=np.float32)
        else:
            corners = self.target_anchors
        print("[*] Ajuste automatico pelas linhas...")
        result = refine_homography(self.line_scorer, self.homography, corners)
        before_cm = result.before.median_m * 100
        if not result.improved:
            self.status_message = (
                f"Ajuste automatico nao melhorou ({before_cm:.0f} cm). Aproxime as "
                "linhas amarelas das brancas (garrafao, arco) e tente de novo."
            )
            print(f"[*] {self.status_message}")
            self.dirty = True
            return

        self._remember_state()
        if not self._set_projection(np.linalg.inv(result.camera_to_template)):
            self.undo_stack.pop()
            self.status_message = "Ajuste automatico gerou uma H invalida; nada foi alterado."
            self.dirty = True
            return
        self._clear_interaction_state()
        self.overlay_enabled = True
        after_cm = result.after.median_m * 100
        if result.after.verdict in ("EXCELENTE", "BOM"):
            self.status_message = (
                f"Ajuste automatico: {before_cm:.0f} -> {after_cm:.0f} cm. "
                "Confira as linhas; U desfaz, S salva."
            )
        else:
            # Refinamento local: partindo muito longe (> ~1 m), ele encaixa em
            # linhas erradas e para num resultado ainda ruim.
            self.status_message = (
                f"Ajuste automatico: {before_cm:.0f} -> {after_cm:.0f} cm, AINDA LONGE. "
                "Aproxime os cantos (erro de ate ~1 m) e aperte A de novo; U desfaz."
            )
        print(f"[*] {self.status_message}")
        self.dirty = True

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
        has_orig_key = "pontos_original" in output_data
        has_src_key = "src_homo" in output_data

        orig_list = output_data.get("pontos_original") or output_data.get("src_homo") or []
        targ_list = output_data.get("pontos_target") or output_data.get("dst_homo") or []

        original_records = {
            int(record["id"]): record for record in orig_list
        }
        target_records = {
            int(record["id"]): record for record in targ_list
        }
        new_orig = []
        new_targ = []
        for point_id, source, target in zip(
            self.point_ids, self.source_points, self.target_points
        ):
            original_record = copy.deepcopy(
                original_records.get(point_id, {"id": point_id})
            )
            original_record["x"] = float(source[0])
            original_record["y"] = float(source[1])
            new_orig.append(original_record)

            target_record = copy.deepcopy(target_records.get(point_id, {"id": point_id}))
            target_record["x"] = float(target[0])
            target_record["y"] = float(target[1])
            new_targ.append(target_record)

        if has_orig_key or not has_src_key:
            output_data["pontos_original"] = new_orig
            output_data["pontos_target"] = new_targ
        if has_src_key:
            output_data["src_homo"] = new_orig
            output_data["dst_homo"] = new_targ

        output_data["target_size"] = [self.background.shape[1], self.background.shape[0]]
        if self.meters_per_px is not None and self.meters_per_px[0] == self.meters_per_px[1]:
            output_data["pixels_per_meter"] = 1.0 / self.meters_per_px[0]
        output_data["homography_matrix"] = self.homography.tolist()
        output_data["inliers"] = self.inliers.astype(int).tolist()
        output_data["mean_reprojection_error"] = self.mean_error
        output_data["mean_inlier_reprojection_error"] = self.mean_inlier_error
        output_data["projection_editor"] = {
            "target_anchors": self.target_anchors.astype(float).tolist(),
            "camera_anchors": self.camera_anchors.astype(float).tolist(),
        }
        # Grava a imagem e o vídeo desta sessão (não os do JSON de partida),
        # com caminhos relativos ao repositório.
        output_data["imagem_original"] = portable_path(self.image_path)
        output_data["imagem_target"] = portable_path(self.background_path)
        if "metadata" in output_data:
            output_data["metadata"]["source_image"] = output_data["imagem_original"]
            output_data["metadata"]["target_template"] = output_data["imagem_target"]
        if self.video_path is not None:
            output_data["video_original"] = portable_path(self.video_path)
        if self.line_fit is not None:
            output_data["line_fit"] = self.line_fit.summary()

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
        if self.line_fit is not None:
            summary = self.line_fit.summary()
            median = summary["median_m"]
            print(
                "[*] Encaixe nas linhas: "
                + (f"mediana {median * 100:.1f} cm" if median is not None else "sem linhas")
                + f", linhas achadas {summary['found_fraction']:.0%} [{summary['verdict']}]"
            )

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
            elif key in (ord("a"), ord("A")):
                self.auto_fit()
            elif key == ord("1"):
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
            elif key in (ord("k"), ord("K")):
                self.snap_points_to_lines()

            if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                break

        cv2.destroyWindow(WINDOW_NAME)


def main() -> int:
    args = parse_args()
    # Parsear --court-size se fornecido
    court_size_m: tuple[float, float] | None = None
    if args.court_size is not None:
        try:
            parts = [float(v.strip()) for v in args.court_size.replace("x", ",").split(",")]
            if len(parts) != 2 or any(v <= 0 for v in parts):
                raise ValueError("Formato inválido.")
            court_size_m = (parts[0], parts[1])
        except ValueError:
            print(
                f"[AVISO] --court-size inválido: '{args.court_size}'. "
                "Use o formato 'LARGURA,ALTURA' em metros (ex: 15.0,11.0). Ignorando.",
                file=sys.stderr,
            )

    try:
        image_path, output_path, points_path = resolve_session_paths(args)
        tuner = HomographyTuner(
            image_path=image_path,
            background_path=Path(args.background),
            points_path=points_path,
            output_path=output_path,
            court_size_m=court_size_m,
            video_path=Path(args.video) if args.video else None,
            pixels_per_meter=args.pixels_per_meter,
            ignore_bottom_fraction=args.ignore_bottom,
        )
        print(f"[*] Imagem: {tuner.image_path}")
        print(f"[*] Salvando em: {tuner.output_path}")
        print(f"[*] Background: {tuner.background_path}")
        print(f"[*] Target: {tuner.background.shape[1]}x{tuner.background.shape[0]}")
        print(f"[*] Pontos: {len(tuner.point_ids)}")
        print(f"[*] Template: {tuner.background_path} (escala: {tuner.scale_source})")
        if tuner.meters_per_px is None:
            print("[AVISO] Sem escala: o erro aparece só em pixels.")
        print(
            "[*] Atalhos: A=Ajuste automatico  M=Projeção  P=Pontos  K=Snap  N=Novo  D=Deletar  "
            "S=Salvar  U=Desfazer  R=Reset  O=Overlay  L=Layout  ESC=Sair"
        )
        tuner.run()
    except (OSError, ValueError, RuntimeError, json.JSONDecodeError, cv2.error) as error:
        print(f"[ERROR] {error}", file=sys.stderr)
        return 1
    return 0



if __name__ == "__main__":
    raise SystemExit(main())
