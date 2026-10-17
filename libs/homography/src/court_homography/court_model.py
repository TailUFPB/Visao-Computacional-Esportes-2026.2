import json
from pathlib import Path
from typing import Dict, List, Tuple, Union

import cv2
import numpy as np

TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"
# Nome curto -> arquivo dentro de templates/
BUILTIN_TEMPLATES = {
    "half": "court_3x3_half.json",  # meia quadra de 5x5 (15 x 14 m), usada nos vídeos da LPB
    "fiba": "court_3x3_fiba.json",  # quadra oficial FIBA 3x3 (15 x 11 m)
}


def resolve_template(template: Union[str, Path]) -> Path:
    """Aceita "half"/"fiba", um caminho existente ou um caminho antigo (assets/court_3x3_*.json).

    Os JSONs de calibração antigos guardam "assets/court_3x3_fiba.json"; como os
    templates agora vivem dentro da biblioteca, o nome do arquivo basta para achá-los.
    """
    name = str(template)
    if name in BUILTIN_TEMPLATES:
        return TEMPLATES_DIR / BUILTIN_TEMPLATES[name]
    path = Path(template)
    if path.is_file():
        return path
    builtin = TEMPLATES_DIR / path.name
    if path.name in BUILTIN_TEMPLATES.values() and builtin.is_file():
        return builtin
    raise FileNotFoundError(f"Template de quadra não encontrado: {template}")


class HalfCourtModel:
    """Modelo métrico da meia quadra usada no 3x3 (templates/court_3x3_half.json).

    Guarda keypoints, linhas e arcos em metros e converte para "pixels táticos"
    (minimapa) com uma escala fixa `px_per_m`, de forma que 1 m = px_per_m
    pixels no minimapa, nas estatísticas e nos heatmaps.
    """

    def __init__(self, template_path: Union[str, Path] = "half", px_per_m: float = 20.0):
        with open(resolve_template(template_path), "r", encoding="utf-8") as f:
            data = json.load(f)

        self.px_per_m = float(px_per_m)
        self.width_m = float(data["width"])
        self.length_m = float(data["length"])
        self.basket_m = (float(data["basket"]["x"]), float(data["basket"]["y"]))

        self.keypoints_m: Dict[int, Tuple[float, float]] = {
            int(p["id"]): (float(p["x"]), float(p["y"])) for p in data["keypoints"]
        }
        self.keypoint_names: Dict[int, str] = {
            int(p["id"]): p.get("name", str(p["id"])) for p in data["keypoints"]
        }
        # nome -> (p1, p2) em metros; a restrição usa a reta infinita que passa pelos dois
        self.lines_m: Dict[str, Tuple[Tuple[float, float], Tuple[float, float]]] = {
            l["name"]: (tuple(l["p1"]), tuple(l["p2"])) for l in data.get("lines", [])
        }
        # nome -> (centro, raio, ângulo inicial/final do desenho em graus)
        self.arcs_m: Dict[str, Tuple[Tuple[float, float], float, float, float]] = {
            a["name"]: (tuple(a["center"]), float(a["radius"]), float(a["draw_from_deg"]), float(a["draw_to_deg"]))
            for a in data.get("arcs", [])
        }

    # ------------------------------------------------------------------
    # Conversões
    # ------------------------------------------------------------------
    @property
    def size_px(self) -> Tuple[int, int]:
        """(largura, altura) do minimapa em pixels."""
        return int(round(self.width_m * self.px_per_m)), int(round(self.length_m * self.px_per_m))

    def to_px(self, x_m: float, y_m: float) -> Tuple[float, float]:
        return x_m * self.px_per_m, y_m * self.px_per_m

    def template_points_px(self) -> Dict[int, Tuple[float, float]]:
        return {kp_id: self.to_px(x, y) for kp_id, (x, y) in self.keypoints_m.items()}

    def play_area_px(self, margin_m: float = 0.0, depth_m: float = None) -> np.ndarray:
        """Polígono (4x2) da área de jogo em pixels táticos, com margem opcional.

        depth_m limita a profundidade a partir da linha de fundo (quadra oficial
        de 3x3 = 11 m); por padrão usa a meia quadra inteira.
        """
        m = margin_m
        depth = self.length_m if depth_m is None else depth_m
        corners_m = [(-m, -m), (self.width_m + m, -m), (self.width_m + m, depth + m), (-m, depth + m)]
        return np.array([self.to_px(x, y) for x, y in corners_m], dtype=np.float32)

    # ------------------------------------------------------------------
    # Geometria das linhas (em metros)
    # ------------------------------------------------------------------
    def line_polyline_m(self, name: str) -> np.ndarray:
        p1, p2 = self.lines_m[name]
        return np.array([p1, p2], dtype=np.float32)

    def arc_polyline_m(self, name: str, samples: int = 40) -> np.ndarray:
        (cx, cy), r, a0, a1 = self.arcs_m[name]
        angles = np.radians(np.linspace(a0, a1, samples))
        return np.stack([cx + r * np.cos(angles), cy + r * np.sin(angles)], axis=1).astype(np.float32)

    def court_lines_m(self) -> List[np.ndarray]:
        """Todas as linhas pintadas da meia quadra como polilinhas em metros."""
        return [self.line_polyline_m(n) for n in self.lines_m] + [self.arc_polyline_m(n) for n in self.arcs_m]

    def draw_minimap(self) -> np.ndarray:
        """Desenha a meia quadra em pixels táticos (fundo do minimapa)."""
        w_px, h_px = self.size_px
        img = np.full((h_px + 1, w_px + 1, 3), (200, 150, 100), dtype=np.uint8)

        lane_l, lane_r = self.keypoints_m[2][0], self.keypoints_m[3][0]
        ft_y = self.keypoints_m[6][1]
        p1 = tuple(int(v) for v in self.to_px(lane_l, 0))
        p2 = tuple(int(v) for v in self.to_px(lane_r, ft_y))
        cv2.rectangle(img, p1, p2, (150, 90, 40), -1)

        for line in self.court_lines_m():
            pts = (line * self.px_per_m).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(img, [pts], False, (255, 255, 255), 2, cv2.LINE_AA)

        bx, by = self.to_px(*self.basket_m)
        cv2.circle(img, (int(bx), int(by)), max(2, int(0.225 * self.px_per_m)), (0, 100, 255), 2)
        return img


# Nome genérico para quem usa a biblioteca fora do basquete 3x3
CourtModel = HalfCourtModel
