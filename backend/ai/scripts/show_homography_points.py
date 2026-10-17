"""Mostra os pontos de um JSON sobre uma imagem, atualizando em tempo real
quando o JSON muda. Serve tanto para o template quanto para o frame do vídeo.

Formatos aceitos:
  - {"dst_homo": [{"id", "x", "y"}, ...]}            (template)
  - {"pontos_original": [...], "pontos_target": [...]}  (prepare_homography_points.py)

Exemplos:
    python scripts/show_homography_points.py --image assets/court_3x3_template.png --points assets/dst_homo_3x3.json
    python scripts/show_homography_points.py --image videos/IMG_0106_frame_5s.png --points assets/pontos_3x3_drive.json --field pontos_original
"""

import argparse
import json
import os

import cv2
import numpy as np

REFRESH_INTERVAL_MS = 50
MARGIN_PX = 40


def read_image(path: str):
    """cv2.imread falha com caminhos com acento no Windows; lê via NumPy."""
    data = np.fromfile(path, dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def load_points(path: str, field: str):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if field == "auto":
        field = "dst_homo" if "dst_homo" in data else "pontos_original"

    pts = {}
    for index, p in enumerate(data.get(field, []), start=1):
        try:
            pid = int(p.get("id", index))
            pts[pid] = (float(p["x"]), float(p["y"]))
        except (KeyError, TypeError, ValueError):
            continue
    return pts


def draw_points(img, points, circle_color=(0, 255, 0), text_color=(0, 0, 255), offset=(0, 0)):
    off_x, off_y = offset
    for pid, (x, y) in points.items():
        cx, cy = int(round(x + off_x)), int(round(y + off_y))
        cv2.circle(img, (cx, cy), 6, circle_color, -1)
        cv2.putText(img, str(pid), (cx + 8, cy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.6, text_color, 2, cv2.LINE_AA)


def show_image_with_points(image_path: str, points_path: str, field: str, window_name: str):
    img = read_image(image_path)
    if img is None:
        raise FileNotFoundError(f"Imagem não encontrada: {image_path}")

    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    last_mtime = None
    while True:
        try:
            mtime = os.path.getmtime(points_path)
        except FileNotFoundError:
            mtime = None

        if mtime != last_mtime:
            last_mtime = mtime
            points = load_points(points_path, field) if mtime is not None else {}
            img_copy = cv2.copyMakeBorder(
                img, MARGIN_PX, MARGIN_PX, MARGIN_PX, MARGIN_PX,
                cv2.BORDER_CONSTANT, value=(0, 0, 0),
            )
            draw_points(img_copy, points, offset=(MARGIN_PX, MARGIN_PX))
            cv2.imshow(window_name, img_copy)

        key = cv2.waitKey(REFRESH_INTERVAL_MS)
        if key != -1:
            break


def main():
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--image", default=os.path.join(root, "assets", "court_3x3_template.png"))
    p.add_argument("--points", default=os.path.join(root, "assets", "dst_homo_3x3.json"))
    p.add_argument("--field", default="auto",
                   choices=["auto", "dst_homo", "pontos_original", "pontos_target"],
                   help="Qual lista de pontos do JSON desenhar")
    args = p.parse_args()

    print("Mostrando a janela — atualizando em tempo real. Pressione qualquer tecla para fechar...")
    show_image_with_points(args.image, args.points, args.field, os.path.basename(args.points))
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
