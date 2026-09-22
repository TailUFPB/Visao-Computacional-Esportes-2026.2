"""Refina uma homografia fixa usando as linhas pintadas inteiras da quadra
(ICP ponto→curva), em vez de só os pontos clicados.

As linhas do template FIBA 3x3 (fundo, laterais, garrafão, lance livre,
semicírculo de LL, arco de 3 com as retas) viram curvas densas no sistema do
`assets/dst_homo_3x3.json` (30 px/m, margem 20). Cada pixel de linha detectado
na imagem de mediana é associado ao ponto mais próximo da curva e a H é
reajustada, com limiar decrescente. Serve para:

  - Calibrar um jogo a partir de pontos clicados no prepare_homography_points.py
    (`--points`, com `pontos_target` já nas coordenadas canônicas do template).
  - Recalibrar outro jogo da mesma câmera a partir da H de um jogo já
    calibrado (`--init-h`), sem clicar nada.

Saídas: <prefixo>_H.json (matriz + metadados), <prefixo>_overlay.png (linhas
do template projetadas no frame, pixels usados em magenta) e
<prefixo>_topview.png (frame visto de cima com o template por cima).

Exemplos:
    python scripts/refine_homography_lines.py --image videos/Jogo11_mediana.png --points assets/pontos_3x3_lpb_jogo11.json --output outputs/homografia/jogo11
    python scripts/refine_homography_lines.py --image videos/Jogo12_mediana.png --init-h assets/H_lpb_jogo11.json --compare-h assets/H_lpb_jogo11.json --output outputs/homografia/jogo12
"""

import argparse
import json
import os

import cv2
import numpy as np

PPM, MARGIN = 30.0, 20.0                     # mesma escala e margem do dst_homo_3x3.json
COURT_WIDTH, COURT_DEPTH = 15.0, 11.0
BASKET_X, BASKET_Y = 7.5, 1.575
KEY_LEFT, KEY_RIGHT, FT_DIST, FT_RADIUS = 5.05, 9.95, 5.8, 1.8
THREE_R, THREE_INSET = 6.75, 0.90
SIDELINE_EXTENT = 14.0                       # a lateral continua além dos 11 m (quadra 5x5)


def read_image(path):
    """cv2.imread falha com acento no caminho no Windows; lê via NumPy."""
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)


def to_template(x_m, y_m):
    return MARGIN + x_m * PPM, MARGIN + y_m * PPM


def build_curves(step_m=0.02):
    """Amostra as linhas do template a cada `step_m`; devolve (pontos px, rótulos)."""
    def seg(x0, y0, x1, y1, tag):
        n = max(2, int(np.hypot(x1 - x0, y1 - y0) / step_m))
        return [(x0 + (x1 - x0) * t, y0 + (y1 - y0) * t, tag) for t in np.linspace(0, 1, n)]

    def arc(cx, cy, r, a0, a1, tag):
        n = max(2, int(r * abs(a1 - a0) / step_m))
        return [(cx + r * np.cos(a), cy + r * np.sin(a), tag) for a in np.linspace(a0, a1, n)]

    dy = np.sqrt(THREE_R**2 - (BASKET_X - THREE_INSET) ** 2)
    a_join = np.arctan2(dy, -(BASKET_X - THREE_INSET))
    curves = []
    curves += seg(0, 0, COURT_WIDTH, 0, "fundo")
    curves += seg(0, 0, 0, SIDELINE_EXTENT, "lateral_esq")
    curves += seg(COURT_WIDTH, 0, COURT_WIDTH, SIDELINE_EXTENT, "lateral_dir")
    curves += seg(KEY_LEFT, 0, KEY_LEFT, FT_DIST, "garrafao") + seg(KEY_RIGHT, 0, KEY_RIGHT, FT_DIST, "garrafao")
    curves += seg(KEY_LEFT, FT_DIST, KEY_RIGHT, FT_DIST, "lance_livre")
    curves += arc(BASKET_X, FT_DIST, FT_RADIUS, 0, np.pi, "semicirc_LL")
    curves += seg(THREE_INSET, 0, THREE_INSET, BASKET_Y + dy, "3pt_reta")
    curves += seg(COURT_WIDTH - THREE_INSET, 0, COURT_WIDTH - THREE_INSET, BASKET_Y + dy, "3pt_reta")
    curves += arc(BASKET_X, BASKET_Y, THREE_R, np.pi - a_join, a_join, "3pt_arco")
    pts = np.float32([to_template(x, y) for x, y, _ in curves])
    tags = np.array([t for _, _, t in curves])
    return pts, tags


def line_pixels(img, ignore_below=None, contrast=18):
    """Pixels mais claros que a vizinhança (linhas pintadas), sem o placar."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(int)
    background = cv2.medianBlur(gray.astype(np.uint8), 15).astype(int)
    mask = (gray - background) > contrast
    if ignore_below is not None:
        mask[ignore_below:, :] = False
    ys, xs = np.where(mask)
    return np.float32(np.c_[xs, ys])


def nearest_on_curves(points, curves):
    idx = np.empty(len(points), int)
    dist = np.empty(len(points))
    for i in range(0, len(points), 2000):
        q = points[i:i + 2000]
        d2 = ((q[:, None, :] - curves[None, :, :]) ** 2).sum(-1)
        idx[i:i + 2000] = d2.argmin(1)
        dist[i:i + 2000] = np.sqrt(d2.min(1))
    return idx, dist


def refine(H, pixels, curves, src_click, dst_click, thresholds, click_weight=30):
    for thr_m in thresholds:
        projected = cv2.perspectiveTransform(pixels[:, None], H)[:, 0]
        inside = ((projected[:, 0] > MARGIN - PPM) & (projected[:, 0] < MARGIN + (COURT_WIDTH + 1) * PPM)
                  & (projected[:, 1] > MARGIN - PPM) & (projected[:, 1] < MARGIN + (SIDELINE_EXTENT + 0.5) * PPM))
        idx, dist = nearest_on_curves(projected, curves)
        keep = inside & (dist < thr_m * PPM)
        src = [pixels[keep]] + [src_click] * click_weight
        dst = [curves[idx[keep]]] + [dst_click] * click_weight
        H, _ = cv2.findHomography(np.vstack(src), np.vstack(dst), cv2.RANSAC, 0.5 * thr_m * PPM, maxIters=5000)
    return H


def report_lines(H, pixels, curves, tags, window_m=0.10):
    projected = cv2.perspectiveTransform(pixels[:, None], H)[:, 0]
    idx, dist = nearest_on_curves(projected, curves)
    keep = dist < window_m * PPM
    print(f"pixels de linha a menos de {window_m*100:.0f} cm de alguma linha do template: {keep.sum()} de {len(pixels)}")
    print("resíduo por linha (mediana | p90), em cm:")
    for tag in np.unique(tags):
        sel = keep & (tags[idx] == tag)
        if sel.sum() < 20:
            print(f"  {tag:14s}: sem pixels suficientes ({sel.sum()})")
            continue
        r = dist[sel] / PPM * 100
        print(f"  {tag:14s}: {np.median(r):5.1f} | {np.percentile(r, 90):5.1f}   (n={sel.sum()})")
    return keep


def report_arc_radius(H, pixels):
    """Raio mediano dos pixels do arco de 3 por setor — checagem independente do ICP."""
    P = cv2.perspectiveTransform(pixels[:, None], H)[:, 0]
    X, Y = (P[:, 0] - MARGIN) / PPM, (P[:, 1] - MARGIN) / PPM
    R = np.hypot(X - BASKET_X, Y - BASKET_Y)
    on_arc = (R > 6.0) & (R < 7.6) & (Y > 3.0)
    print("arco de 3 (raio mediano dos pixels, FIBA = 6.75 m):")
    for name, cond in (("esquerda", X < 5), ("centro", (X >= 5) & (X <= 10)), ("direita", X > 10)):
        sel = on_arc & cond
        if sel.sum():
            print(f"  {name:9s}: {np.median(R[sel]):.2f} m  (n={sel.sum()})")


def compare(H, H_ref):
    """Deslocamento, em cm, entre duas H numa grade da quadra (projeção frame→template)."""
    xs = np.arange(0.5, COURT_WIDTH, 1.0)
    ys = np.arange(0.5, COURT_DEPTH, 1.0)
    grid = np.float32([to_template(x, y) for y in ys for x in xs])
    frame_pts = cv2.perspectiveTransform(grid[:, None], np.linalg.inv(H_ref))[:, 0]
    back = cv2.perspectiveTransform(frame_pts[:, None], H)[:, 0]
    d = np.linalg.norm(back - grid, axis=1) / PPM * 100
    print(f"diferença para a H de referência (grade 1 m): mediana {np.median(d):.0f} cm | p90 {np.percentile(d, 90):.0f} cm | máx {d.max():.0f} cm")


def coverage(H, w, h):
    xs = np.arange(0.25, COURT_WIDTH, 0.5)
    ys = np.arange(0.25, COURT_DEPTH, 0.5)
    grid = np.float32([to_template(x, y) for y in ys for x in xs])
    f = cv2.perspectiveTransform(grid[:, None], np.linalg.inv(H))[:, 0]
    inside = (f[:, 0] >= 0) & (f[:, 0] < w) & (f[:, 1] >= 0) & (f[:, 1] < h)
    print(f"cobertura da quadra 15x11 no frame: {100 * inside.mean():.0f}%")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--image", required=True, help="Frame de mediana (make_median_frame.py)")
    p.add_argument("--points", help="JSON do prepare_homography_points.py com pontos_target canônicos")
    p.add_argument("--init-h", help="JSON com H inicial (saída deste script para outro jogo)")
    p.add_argument("--compare-h", help="JSON com H de referência para medir a diferença")
    p.add_argument("--template", default="assets/court_3x3_template.png")
    p.add_argument("--ignore-below", type=int, default=330, help="Linha do frame a partir da qual ignorar (placar)")
    p.add_argument("--output", required=True, help="Prefixo dos arquivos de saída")
    args = p.parse_args()
    if not args.points and not args.init_h:
        p.error("informe --points ou --init-h")

    img = read_image(args.image)
    h, w = img.shape[:2]
    curves, tags = build_curves()
    pixels = line_pixels(img, ignore_below=args.ignore_below)

    src_click = np.zeros((0, 2), np.float32)
    dst_click = np.zeros((0, 2), np.float32)
    if args.points:
        data = json.load(open(args.points, encoding="utf-8"))
        src_click = np.float32([[q["x"], q["y"]] for q in data["pontos_original"]])
        dst_click = np.float32([[q["x"], q["y"]] for q in data["pontos_target"]])

    if args.init_h:
        H = np.array(json.load(open(args.init_h))["H"], dtype=np.float64)
        thresholds = (0.40, 0.30, 0.20, 0.15, 0.12, 0.10, 0.10)
    else:
        H, _ = cv2.findHomography(src_click, dst_click, cv2.RANSAC, 5.0)
        thresholds = (0.60, 0.45, 0.35, 0.25, 0.20, 0.15, 0.12, 0.10, 0.10)

    H = refine(H, pixels, curves, src_click, dst_click, thresholds)

    keep = report_lines(H, pixels, curves, tags)
    report_arc_radius(H, pixels)
    if len(src_click):
        proj = cv2.perspectiveTransform(src_click[:, None], H)[:, 0]
        err = np.linalg.norm(proj - dst_click, axis=1) / PPM * 100
        print("pontos clicados (erro em cm): " + ", ".join(f"{e:.0f}" for e in err))
    print(f"det parte afim: {np.linalg.det(H[:2, :2]):+.3f} (positivo = sem flip)")
    coverage(H, w, h)
    if args.compare_h:
        compare(H, np.array(json.load(open(args.compare_h))["H"], dtype=np.float64))

    # saídas
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    Hi = np.linalg.inv(H)
    template = read_image(args.template)
    lines = cv2.warpPerspective(template, Hi, (w, h)).max(axis=2) > 128
    overlay = img.copy()
    overlay[lines] = (0, 255, 255)
    used = pixels[keep].astype(int)
    overlay[used[:, 1], used[:, 0]] = (255, 0, 255)
    cv2.imencode(".png", overlay)[1].tofile(args.output + "_overlay.png")

    scale = np.diag([3.0, 3.0, 1.0])
    top = cv2.warpPerspective(img, (scale @ H).astype(np.float64), (template.shape[1] * 3, template.shape[0] * 3))
    tl = cv2.resize(template, (template.shape[1] * 3, template.shape[0] * 3), interpolation=cv2.INTER_NEAREST).max(axis=2) > 128
    top[tl] = (0, 255, 255)
    cv2.imencode(".png", top)[1].tofile(args.output + "_topview.png")

    json.dump({
        "H": H.tolist(),
        "imagem": args.image,
        "template": args.template,
        "template_points": "assets/dst_homo_3x3.json",
        "pixels_per_meter": PPM,
        "margin_px": MARGIN,
        "resolucao_origem": [w, h],
    }, open(args.output + "_H.json", "w", encoding="utf-8"), indent=2)
    print(f"salvo: {args.output}_H.json, _overlay.png, _topview.png")


if __name__ == "__main__":
    main()
