"""Gera o template de meia quadra 3x3 (vista de cima, em escala) e o JSON de
pontos de referência usado para marcar a homografia.

Medidas oficiais FIBA 3x3, em metros:
  - quadra: 15.0 (largura) x 11.0 (profundidade)
  - cesta: no eixo central, a 1.575 da linha de fundo
  - linha de 3: arco de 6.75 a partir do centro da cesta, com dois trechos
    retos a 0.90 das linhas laterais
  - garrafão: 4.90 (largura) x 5.80 (profundidade a partir do fundo)
  - semicírculo de lance livre: raio 1.80
  - semicírculo de não-carga: raio 1.25 a partir do centro da cesta

Origem das coordenadas em metros: canto esquerdo da linha de fundo.
  x cresce para a direita, y cresce da linha de fundo em direção à câmera.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

COURT_WIDTH = 15.0
COURT_DEPTH = 11.0
BASKET_X = COURT_WIDTH / 2
BASKET_Y = 1.575
THREE_POINT_RADIUS = 6.75
THREE_POINT_INSET = 0.90
KEY_WIDTH = 4.90
FREE_THROW_DISTANCE = 5.80
FREE_THROW_RADIUS = 1.80
NO_CHARGE_RADIUS = 1.25

LINE_COLOR = (255, 255, 255)


def build_reference_points() -> dict:
    """Pontos de referência do chão, em metros, para marcar a homografia."""
    key_left = BASKET_X - KEY_WIDTH / 2
    key_right = BASKET_X + KEY_WIDTH / 2
    # Onde o trecho reto da linha de 3 encontra o arco
    dy = float(np.sqrt(THREE_POINT_RADIUS**2 - (BASKET_X - THREE_POINT_INSET) ** 2))
    arc_join_y = BASKET_Y + dy

    return {
        "baseline_left_corner": (0.0, 0.0),
        "baseline_right_corner": (COURT_WIDTH, 0.0),
        "three_point_baseline_left": (THREE_POINT_INSET, 0.0),
        "three_point_baseline_right": (COURT_WIDTH - THREE_POINT_INSET, 0.0),
        "three_point_arc_join_left": (THREE_POINT_INSET, arc_join_y),
        "three_point_arc_join_right": (COURT_WIDTH - THREE_POINT_INSET, arc_join_y),
        "three_point_arc_top": (BASKET_X, BASKET_Y + THREE_POINT_RADIUS),
        "key_baseline_left": (key_left, 0.0),
        "key_baseline_right": (key_right, 0.0),
        "free_throw_left": (key_left, FREE_THROW_DISTANCE),
        "free_throw_right": (key_right, FREE_THROW_DISTANCE),
        "free_throw_center": (BASKET_X, FREE_THROW_DISTANCE),
        "far_left_corner": (0.0, COURT_DEPTH),
        "far_right_corner": (COURT_WIDTH, COURT_DEPTH),
        "far_center": (BASKET_X, COURT_DEPTH),
        "basket_center_on_floor": (BASKET_X, BASKET_Y),
    }


def draw_template(pixels_per_meter: float, margin_px: int) -> np.ndarray:
    def px(x_m: float, y_m: float) -> tuple:
        return (
            int(round(margin_px + x_m * pixels_per_meter)),
            int(round(margin_px + y_m * pixels_per_meter)),
        )

    width = int(round(COURT_WIDTH * pixels_per_meter)) + 2 * margin_px
    height = int(round(COURT_DEPTH * pixels_per_meter)) + 2 * margin_px
    img = np.zeros((height, width, 3), dtype=np.uint8)
    radius_px = lambda r_m: int(round(r_m * pixels_per_meter))

    # Limites da quadra
    cv2.rectangle(img, px(0, 0), px(COURT_WIDTH, COURT_DEPTH), LINE_COLOR, 1)

    # Garrafão e linha de lance livre
    key_left = BASKET_X - KEY_WIDTH / 2
    key_right = BASKET_X + KEY_WIDTH / 2
    cv2.rectangle(img, px(key_left, 0), px(key_right, FREE_THROW_DISTANCE), LINE_COLOR, 1)

    # Semicírculo de lance livre (lado oposto ao fundo)
    cv2.ellipse(img, px(BASKET_X, FREE_THROW_DISTANCE), (radius_px(FREE_THROW_RADIUS),) * 2,
                0, 0, 180, LINE_COLOR, 1)

    # Semicírculo de não-carga
    cv2.ellipse(img, px(BASKET_X, BASKET_Y), (radius_px(NO_CHARGE_RADIUS),) * 2,
                0, 0, 180, LINE_COLOR, 1)

    # Linha de 3: trechos retos + arco
    dy = float(np.sqrt(THREE_POINT_RADIUS**2 - (BASKET_X - THREE_POINT_INSET) ** 2))
    arc_join_y = BASKET_Y + dy
    cv2.line(img, px(THREE_POINT_INSET, 0), px(THREE_POINT_INSET, arc_join_y), LINE_COLOR, 1)
    cv2.line(img, px(COURT_WIDTH - THREE_POINT_INSET, 0),
             px(COURT_WIDTH - THREE_POINT_INSET, arc_join_y), LINE_COLOR, 1)
    start_angle = float(np.degrees(np.arctan2(dy, -(BASKET_X - THREE_POINT_INSET))))
    cv2.ellipse(img, px(BASKET_X, BASKET_Y), (radius_px(THREE_POINT_RADIUS),) * 2,
                0, start_angle, 180 - start_angle, LINE_COLOR, 1)

    # Centro da cesta projetado no chão (só referência visual, não é ponto do chão)
    cv2.circle(img, px(BASKET_X, BASKET_Y), 2, (0, 0, 255), -1)
    return img


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pixels-per-meter", type=float, default=30.0)
    p.add_argument("--margin", type=int, default=20, help="Margem em pixels ao redor da quadra")
    p.add_argument("--output-image", default="assets/court_3x3_template.png")
    p.add_argument("--output-json", default="assets/dst_homo_3x3.json")
    args = p.parse_args()

    img = draw_template(args.pixels_per_meter, args.margin)
    cv2.imwrite(args.output_image, img)

    points = []
    for point_id, (name, (x_m, y_m)) in enumerate(build_reference_points().items(), start=1):
        points.append({
            "id": point_id,
            "name": name,
            "x": round(args.margin + x_m * args.pixels_per_meter, 2),
            "y": round(args.margin + y_m * args.pixels_per_meter, 2),
            "x_meters": x_m,
            "y_meters": y_m,
        })

    # A chave "dst_homo" mantém o formato de assets/dst_homo.json, entendido pelo
    # HomographyStep e pelo show_homography_points.py. Os campos extras (nome do
    # ponto e coordenadas em metros) são ignorados por eles.
    data = {
        "template_image": args.output_image,
        "pixels_per_meter": args.pixels_per_meter,
        "margin_px": args.margin,
        "court_width_meters": COURT_WIDTH,
        "court_depth_meters": COURT_DEPTH,
        "dst_homo": points,
    }
    Path(args.output_json).write_text(json.dumps(data, indent=4, ensure_ascii=False), encoding="utf-8")

    print(f"Template salvo em {args.output_image} ({img.shape[1]}x{img.shape[0]}px, "
          f"{args.pixels_per_meter} px/m)")
    print(f"Pontos de referência salvos em {args.output_json}")
    for pt in points:
        print(f"  {pt['id']:2d} {pt['name']:28s} ({pt['x']:7.1f}, {pt['y']:6.1f}) px"
              f"   ({pt['x_meters']:5.2f}, {pt['y_meters']:5.2f}) m")


if __name__ == "__main__":
    main()
