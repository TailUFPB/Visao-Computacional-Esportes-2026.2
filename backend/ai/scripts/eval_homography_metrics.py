"""Avalia a qualidade de uma homografia manual em metros reais (FIBA 3x3).

Carrega um JSON de pontos salvo por ``scripts/homography_tuner.py`` (ou
``scripts/prepare_homography_points.py``), calcula a homografia H via RANSAC ou
getPerspectiveTransform e reporta o erro de reproj convertido de pixels para metros.

Dimensões de referência padrão (FIBA 3x3):
  Quadra de jogo: 15 m (comprimento) × 11 m (largura)

A conversão pixel→metro assume que o background representa a quadra completa.
Use ``--court-width`` e ``--court-height`` para ajustar caso contrário.

Uso:
    env PYTHONPATH=.:src uv run python scripts/eval_homography_metrics.py \\
        --points-json assets/homografia_lpb.json \\
        --background assets/Background_2.png

    # Com dimensões customizadas:
    env PYTHONPATH=.:src uv run python scripts/eval_homography_metrics.py \\
        --points-json assets/homografia_outdoor.json \\
        --background assets/Background_2.png \\
        --court-width 15.0 --court-height 11.0

    # Salvar relatório JSON:
    env PYTHONPATH=.:src uv run python scripts/eval_homography_metrics.py \\
        --points-json assets/homografia_lpb.json \\
        --background assets/Background_2.png \\
        --output-json outputs/metrics_lpb.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# Constantes FIBA 3×3
# ---------------------------------------------------------------------------
FIBA_3X3_WIDTH_M = 15.0   # comprimento da quadra em metros
FIBA_3X3_HEIGHT_M = 11.0  # largura da quadra em metros

# Critérios de aceite (em metros)
THRESHOLD_EXCELLENT_M = 0.20   # < 20 cm → excelente
THRESHOLD_ACCEPTABLE_M = 0.40  # < 40 cm → aceitável


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Avalia qualidade de homografia manual em metros reais (FIBA 3x3). "
            "Carrega um JSON de pontos e reporta erro de reproj convertido de px→m."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--points-json",
        required=True,
        metavar="JSON",
        help="JSON salvo por homography_tuner.py ou prepare_homography_points.py.",
    )
    parser.add_argument(
        "--background",
        required=True,
        metavar="IMG",
        help="Imagem do background/template da quadra (para obter dimensões em px).",
    )
    parser.add_argument(
        "--court-width",
        type=float,
        default=FIBA_3X3_WIDTH_M,
        metavar="M",
        help=f"Comprimento real da quadra em metros (padrão: {FIBA_3X3_WIDTH_M} m).",
    )
    parser.add_argument(
        "--court-height",
        type=float,
        default=FIBA_3X3_HEIGHT_M,
        metavar="M",
        help=f"Largura real da quadra em metros (padrão: {FIBA_3X3_HEIGHT_M} m).",
    )
    parser.add_argument(
        "--output-json",
        metavar="OUT",
        help="Caminho para salvar o relatório de métricas em JSON (opcional).",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Exibir janela interativa com visualização gráfica da homografia e reprojeção.",
    )
    parser.add_argument(
        "--output-image",
        metavar="IMG",
        help="Caminho para salvar a imagem de visualização comparativa (opcional).",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Exibir erro de cada ponto individualmente.",
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Carregamento e cálculo
# ---------------------------------------------------------------------------

def load_points(json_path: Path) -> tuple[np.ndarray, np.ndarray, list[int], str | None]:
    """Carrega pontos src/dst do JSON e retorna (source_pts, target_pts, point_ids, img_path)."""
    with json_path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)

    raw_src = data.get("pontos_original") or data.get("src_homo")
    raw_dst = data.get("pontos_target") or data.get("dst_homo")
    if raw_src is None or raw_dst is None:
        raise ValueError("JSON não contém 'pontos_original'/'pontos_target' ou 'src_homo'/'dst_homo'.")

    img_original = data.get("imagem_original") or data.get("metadata", {}).get("source_image")

    src_by_id = {int(p["id"]): p for p in raw_src}
    dst_by_id = {int(p["id"]): p for p in raw_dst}

    if set(src_by_id) != set(dst_by_id):
        raise ValueError(
            "Os IDs de 'pontos_original' e 'pontos_target' não coincidem. "
            f"Apenas em src: {sorted(set(src_by_id) - set(dst_by_id))}. "
            f"Apenas em dst: {sorted(set(dst_by_id) - set(src_by_id))}."
        )

    point_ids = sorted(src_by_id)
    if len(point_ids) < 4:
        raise ValueError(
            f"São necessárias ao menos 4 correspondências; encontradas: {len(point_ids)}."
        )

    source_pts = np.array(
        [[src_by_id[i]["x"], src_by_id[i]["y"]] for i in point_ids], dtype=np.float32
    )
    target_pts = np.array(
        [[dst_by_id[i]["x"], dst_by_id[i]["y"]] for i in point_ids], dtype=np.float32
    )
    return source_pts, target_pts, point_ids, img_original


def compute_homography(
    source_pts: np.ndarray,
    target_pts: np.ndarray,
    json_data: dict | None = None,
) -> np.ndarray:
    """Calcula H usando RANSAC (ou pega do JSON se disponível)."""
    # Prioriza a matriz salva no JSON (mais fiel à calibração final do tuner)
    if json_data is not None:
        saved = json_data.get("homography_matrix")
        if saved is not None:
            H = np.asarray(saved, dtype=np.float64)
            if H.shape == (3, 3) and np.isfinite(H).all():
                return H / H[2, 2]

    # Fallback: recalcula pelos pontos
    if len(source_pts) == 4:
        H = cv2.getPerspectiveTransform(source_pts, target_pts)
    else:
        H, _ = cv2.findHomography(source_pts, target_pts, cv2.RANSAC, 5.0)
    if H is None:
        raise ValueError("Não foi possível calcular uma homografia válida pelos pontos.")
    return H


def compute_reprojection_errors(
    source_pts: np.ndarray,
    target_pts: np.ndarray,
    H: np.ndarray,
) -> np.ndarray:
    """Projeta source→target via H e retorna erros em pixels por ponto."""
    projected = cv2.perspectiveTransform(
        source_pts.reshape(-1, 1, 2), H
    ).reshape(-1, 2)
    errors_px = np.linalg.norm(projected - target_pts, axis=1)
    return errors_px, projected


def px_to_meters(
    errors_px: np.ndarray,
    projected: np.ndarray,
    target_pts: np.ndarray,
    bg_width_px: int,
    bg_height_px: int,
    court_width_m: float,
    court_height_m: float,
) -> np.ndarray:
    """Converte erros de pixels para metros usando escala do background."""
    scale_x = court_width_m / bg_width_px    # m/px eixo X (comprimento)
    scale_y = court_height_m / bg_height_px  # m/px eixo Y (largura)

    diff = projected - target_pts  # (N, 2) diferença por ponto
    errors_m = np.sqrt(
        (diff[:, 0] * scale_x) ** 2 + (diff[:, 1] * scale_y) ** 2
    )
    return errors_m


# ---------------------------------------------------------------------------
# Relatório
# ---------------------------------------------------------------------------

ANSI_GREEN  = "\033[92m"
ANSI_YELLOW = "\033[93m"
ANSI_RED    = "\033[91m"
ANSI_CYAN   = "\033[96m"
ANSI_RESET  = "\033[0m"
ANSI_BOLD   = "\033[1m"


def _color_for_error(error_m: float) -> str:
    if error_m < THRESHOLD_EXCELLENT_M:
        return ANSI_GREEN
    if error_m < THRESHOLD_ACCEPTABLE_M:
        return ANSI_YELLOW
    return ANSI_RED


def render_visual_evaluation(
    camera_img_path: str | Path | None,
    background_img: np.ndarray,
    source_pts: np.ndarray,
    target_pts: np.ndarray,
    projected_pts: np.ndarray,
    point_ids: list[int],
    H: np.ndarray,
    mean_m: float,
    inliers: np.ndarray,
) -> np.ndarray:
    """Renderiza visualização gráfica lado a lado da homografia e pontos."""
    cam_img = None
    if camera_img_path and Path(camera_img_path).exists():
        cam_img = cv2.imread(str(camera_img_path))
    if cam_img is None:
        cam_img = np.zeros((720, 1280, 3), dtype=np.uint8)
        cv2.putText(cam_img, "Camera Image Not Found", (50, 360), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)

    h_cam, w_cam = cam_img.shape[:2]
    h_bg, w_bg = background_img.shape[:2]

    # Projeta linhas da quadra na imagem da camera
    gray_bg = cv2.cvtColor(background_img, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray_bg, 50, 150)
    cam_vis = cam_img.copy()
    try:
        H_inv = np.linalg.inv(H)
        projected_edges = cv2.warpPerspective(edges, H_inv, (w_cam, h_cam))
        cam_vis[projected_edges > 0] = [0, 255, 255]
    except Exception:
        pass

    # Desenha pontos na camera
    for pid, pt, inl in zip(point_ids, source_pts, inliers):
        px, py = int(round(pt[0])), int(round(pt[1]))
        color = (0, 255, 0) if inl else (0, 0, 255)
        cv2.circle(cam_vis, (px, py), max(4, int(w_cam / 200)), color, -1)
        cv2.circle(cam_vis, (px, py), max(6, int(w_cam / 150)), (0, 0, 0), 2)
        cv2.putText(cam_vis, str(pid), (px + 10, py - 5), cv2.FONT_HERSHEY_SIMPLEX, max(0.5, w_cam / 1500), (0, 255, 255), 2)

    # Painel da direita: Quadra 2D com correspondencias e erro
    court_vis = background_img.copy()
    for pid, target_pt, proj_pt, inl in zip(point_ids, target_pts, projected_pts, inliers):
        tx, ty = int(round(target_pt[0])), int(round(target_pt[1]))
        px, py = int(round(proj_pt[0])), int(round(proj_pt[1]))
        cv2.line(court_vis, (tx, ty), (px, py), (0, 0, 255), 2)
        cv2.circle(court_vis, (tx, ty), 6, (0, 255, 0), -1)
        cv2.circle(court_vis, (px, py), 4, (0, 255, 255), -1)
        cv2.putText(court_vis, str(pid), (tx + 8, ty - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    TARGET_H = 600
    scale_cam = TARGET_H / h_cam
    w_cam_scaled = int(w_cam * scale_cam)
    cam_resized = cv2.resize(cam_vis, (w_cam_scaled, TARGET_H))

    scale_bg = TARGET_H / h_bg
    w_bg_scaled = int(w_bg * scale_bg)
    court_resized = cv2.resize(court_vis, (w_bg_scaled, TARGET_H))

    combined = np.hstack([cam_resized, court_resized])
    banner = np.zeros((60, combined.shape[1], 3), dtype=np.uint8)

    status_str = "EXCELENTE" if mean_m < 0.20 else ("ACEITAVEL" if mean_m < 0.40 else "REVISAR")
    status_color = (0, 255, 0) if mean_m < 0.20 else ((0, 255, 255) if mean_m < 0.40 else (0, 0, 255))
    title = f"AVALIACAO HOMOGRAFIA | Erro Medio: {mean_m*100:.1f} cm ({mean_m:.3f} m) | Inliers: {int(inliers.sum())}/{len(point_ids)} | Status: {status_str}"
    cv2.putText(banner, title, (20, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.65, status_color, 2, cv2.LINE_AA)

    return np.vstack([banner, combined])


def _verdict(mean_m: float) -> str:
    if mean_m < THRESHOLD_EXCELLENT_M:
        return f"{ANSI_GREEN}✅ EXCELENTE{ANSI_RESET}"
    if mean_m < THRESHOLD_ACCEPTABLE_M:
        return f"{ANSI_YELLOW}⚠️  ACEITÁVEL{ANSI_RESET}"
    return f"{ANSI_RED}❌ REVISAR{ANSI_RESET}"


def print_report(
    point_ids: list[int],
    errors_px: np.ndarray,
    errors_m: np.ndarray,
    inliers: np.ndarray,
    court_width_m: float,
    court_height_m: float,
    verbose: bool,
) -> None:
    n = len(point_ids)
    mean_m = float(errors_m.mean())
    max_m = float(errors_m.max())
    min_m = float(errors_m.min())
    worst_idx = int(np.argmax(errors_m))
    worst_id = point_ids[worst_idx]
    n_inliers = int(inliers.sum())

    print(f"\n{ANSI_CYAN}{ANSI_BOLD}{'─'*52}{ANSI_RESET}")
    print(f"{ANSI_BOLD}  MÉTRICAS DE HOMOGRAFIA — Erro de Reproj.{ANSI_RESET}")
    print(f"{ANSI_CYAN}{'─'*52}{ANSI_RESET}")
    print(f"  Quadra de referência : {court_width_m:.1f} m × {court_height_m:.1f} m")
    print(f"  Pontos carregados    : {n}")
    print(f"  Inliers (≤5px)       : {n_inliers}/{n}  ({n_inliers/n:.0%})")
    print()
    print(f"  Erro médio   : {_color_for_error(mean_m)}{mean_m:.3f} m  ({mean_m*100:.1f} cm){ANSI_RESET}")
    print(f"  Erro mínimo  : {_color_for_error(min_m)}{min_m:.3f} m  ({min_m*100:.1f} cm){ANSI_RESET}")
    print(f"  Erro máximo  : {_color_for_error(max_m)}{max_m:.3f} m  ({max_m*100:.1f} cm) — ponto #{worst_id}{ANSI_RESET}")
    print()
    print(f"  Veredicto    : {_verdict(mean_m)}")
    print(f"{ANSI_CYAN}{'─'*52}{ANSI_RESET}")

    if verbose:
        print(f"\n  {'ID':>4}  {'Erro(px)':>9}  {'Erro(m)':>8}  {'Status'}")
        print(f"  {'─'*4}  {'─'*9}  {'─'*8}  {'─'*10}")
        for pid, epx, em, inl in zip(point_ids, errors_px, errors_m, inliers):
            c = _color_for_error(em)
            status = "inlier" if inl else "outlier"
            print(f"  {pid:>4}  {epx:>9.3f}  {c}{em:>7.3f}m{ANSI_RESET}  {status}")
        print()

    # Critérios de aceite
    print("  CRITÉRIOS:")
    print(f"    {ANSI_GREEN}✅ < 20 cm → Excelente{ANSI_RESET}")
    print(f"    {ANSI_YELLOW}⚠️  20–40 cm → Aceitável, revisar pontos problemáticos{ANSI_RESET}")
    print(f"    {ANSI_RED}❌ > 40 cm → Re-calibrar{ANSI_RESET}")
    print(f"{ANSI_CYAN}{'─'*52}{ANSI_RESET}\n")


# ---------------------------------------------------------------------------
# Saída JSON
# ---------------------------------------------------------------------------

def build_report_dict(
    json_path: Path,
    background_path: Path,
    point_ids: list[int],
    errors_px: np.ndarray,
    errors_m: np.ndarray,
    inliers: np.ndarray,
    court_width_m: float,
    court_height_m: float,
) -> dict:
    return {
        "source_json": str(json_path.resolve()),
        "background": str(background_path.resolve()),
        "court_real_m": {"width": court_width_m, "height": court_height_m},
        "n_points": len(point_ids),
        "n_inliers": int(inliers.sum()),
        "inlier_ratio": float(inliers.sum() / len(point_ids)),
        "mean_error_m": float(errors_m.mean()),
        "min_error_m": float(errors_m.min()),
        "max_error_m": float(errors_m.max()),
        "mean_error_px": float(errors_px.mean()),
        "verdict": (
            "excellent" if errors_m.mean() < THRESHOLD_EXCELLENT_M
            else "acceptable" if errors_m.mean() < THRESHOLD_ACCEPTABLE_M
            else "poor"
        ),
        "per_point": [
            {
                "id": pid,
                "error_px": float(epx),
                "error_m": float(em),
                "is_inlier": bool(inl),
            }
            for pid, epx, em, inl in zip(point_ids, errors_px, errors_m, inliers)
        ],
    }


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main() -> int:
    args = parse_args()

    json_path = Path(args.points_json)
    bg_path = Path(args.background)

    if not json_path.is_file():
        print(f"[ERRO] JSON não encontrado: {json_path}", file=sys.stderr)
        return 1
    if not bg_path.is_file():
        print(f"[ERRO] Background não encontrado: {bg_path}", file=sys.stderr)
        return 1

    # Carregar background apenas para obter dimensões
    bg = cv2.imread(str(bg_path))
    if bg is None:
        print(f"[ERRO] Não foi possível ler o background: {bg_path}", file=sys.stderr)
        return 1
    bg_h, bg_w = bg.shape[:2]

    # Carregar JSON
    with json_path.open("r", encoding="utf-8") as fh:
        json_data = json.load(fh)

    try:
        source_pts, target_pts, point_ids, img_path = load_points(json_path)
    except (ValueError, KeyError) as exc:
        print(f"[ERRO] {exc}", file=sys.stderr)
        return 1

    # Calcular homografia
    try:
        H = compute_homography(source_pts, target_pts, json_data)
    except ValueError as exc:
        print(f"[ERRO] {exc}", file=sys.stderr)
        return 1

    # Erros em pixels
    errors_px, projected = compute_reprojection_errors(source_pts, target_pts, H)

    # Erros em metros
    errors_m = px_to_meters(
        errors_px,
        projected,
        target_pts,
        bg_w,
        bg_h,
        args.court_width,
        args.court_height,
    )

    # Inliers: erros ≤ 5px no espaço do background
    inliers = errors_px <= 5.0

    # Exibir relatório
    print_report(
        point_ids,
        errors_px,
        errors_m,
        inliers,
        args.court_width,
        args.court_height,
        args.verbose,
    )

    # Salvar JSON se solicitado
    if args.output_json:
        out_path = Path(args.output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        report = build_report_dict(
            json_path,
            bg_path,
            point_ids,
            errors_px,
            errors_m,
            inliers,
            args.court_width,
            args.court_height,
        )
        with out_path.open("w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2, ensure_ascii=False)
        print(f"[✓] Relatório salvo em: {out_path}")

    # Visualização gráfica
    if args.show or args.output_image:
        vis_img = render_visual_evaluation(
            camera_img_path=img_path,
            background_img=bg,
            source_pts=source_pts,
            target_pts=target_pts,
            projected_pts=projected,
            point_ids=point_ids,
            H=H,
            mean_m=float(errors_m.mean()),
            inliers=inliers,
        )
        if args.output_image:
            out_img_path = Path(args.output_image)
            out_img_path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out_img_path), vis_img)
            print(f"[✓] Imagem de validação salva em: {out_img_path}")

        if args.show:
            win_name = "Avaliacao da Homografia (Pressione qualquer tecla ou ESC para fechar)"
            cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
            cv2.imshow(win_name, vis_img)
            cv2.waitKey(0)
            cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
