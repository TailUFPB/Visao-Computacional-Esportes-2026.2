"""Calibração manual da homografia para vídeos 3x3 com câmera fixa.

A ideia: dizer ao programa onde a quadra está no vídeo. Você pode usar:
  - PONTOS (bolinhas numeradas): cruzamentos de linhas, com posição exata.
  - LINHAS e ARCOS: clique em QUALQUER lugar ao longo da linha pintada.
    Serve para quando as pontas/cantos estão fora da imagem.

A partir de dados suficientes, as linhas da quadra aparecem em amarelo por
cima do vídeo, ao vivo. A calibração está boa quando elas ficam em cima das
linhas pintadas da quadra.

Como usar:
    1. No minimapa (direita), clique num ponto, linha ou arco que você enxerga no vídeo.
    2. No vídeo (esquerda), clique onde ele está.
       - Ponto: um clique (clicar de novo move o ponto).
       - Linha/arco: 2 a 4 cliques espalhados ao longo dela.
    3. Continue com outros elementos até as linhas amarelas aparecerem e encaixarem.
       Mínimo: 4 pontos, ou por exemplo 2 pontos + 2 linhas, ou 4 linhas.
    4. O elemento em VERMELHO é o mais suspeito: selecione-o e aperte 'd' para
       apagar e marcar de novo.
    5. Quando a barra ficar verde, aperte Enter para salvar.
    6. Opcional: aperte 'a' e clique na borda esquerda e na direita do aro.
       Sem o aro, o pipeline não diz se o arremesso foi cesta (result fica null).

Teclas:
    a          marca o aro (2 cliques: borda esquerda e borda direita)
    d          apaga as marcações do elemento selecionado
    z          desfaz o último clique
    Enter      salva
    Esc        sai sem salvar

Uso:
    python scripts/calibrate_3x3_court.py --video videos/jogo.mp4             (quadra sem jogadores)
    python scripts/calibrate_3x3_court.py --video videos/jogo.mp4 --frame 300 (um frame específico)
    python scripts/calibrate_3x3_court.py --video videos/jogo.mp4 --load assets/calibration/jogo.json
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from court_homography.calibration import CalibrationObservations, solve_homography  # noqa: E402
from court_homography.court_model import HalfCourtModel  # noqa: E402

WINDOW = "Calibracao 3x3"
MAX_DISPLAY_WIDTH = 1280
MINIMAP_MAX_WIDTH = 420
TOP_BAR = 56
BOTTOM_BAR = 26
GOOD_ERROR_M = 0.3
SUSPECT_ERROR_M = 0.5

MAGENTA = (255, 0, 255)
ORANGE = (0, 140, 255)
GREEN = (0, 200, 0)
RED = (0, 0, 255)
GRAY = (90, 90, 90)
KIND_LABEL = {"point": "PONTO", "line": "LINHA", "arc": "ARCO"}


def read_frame(video_path: str, frame_idx: int) -> np.ndarray:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise SystemExit(f"Não foi possível abrir o vídeo: {video_path}")
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise SystemExit(f"Não foi possível ler o frame {frame_idx} de {video_path}")
    return frame


def read_clean_court(video_path: str, n_samples: int = 31) -> np.ndarray:
    """Imagem da quadra sem jogadores: mediana de frames espalhados pelo vídeo.

    Com a câmera fixa, a quadra fica parada e os jogadores (que se movem)
    somem na mediana, deixando as linhas pintadas inteiras visíveis.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise SystemExit(f"Não foi possível abrir o vídeo: {video_path}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = []
    for idx in np.linspace(total * 0.05, total * 0.95, n_samples).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, frame = cap.read()
        if ok:
            frames.append(frame)
    cap.release()
    if not frames:
        raise SystemExit(f"Não foi possível ler frames de {video_path}")
    return np.median(np.stack(frames), axis=0).astype(np.uint8)


def draw_court_on_image(image: np.ndarray, H: np.ndarray, court: HalfCourtModel) -> np.ndarray:
    """Projeta as linhas da meia quadra (metros -> px táticos -> imagem) sobre o frame."""
    out = image.copy()
    H_inv = np.linalg.inv(H)
    for line in court.court_lines_m():
        # Subamostra retas para a projeção acompanhar a perspectiva
        if len(line) == 2:
            line = np.linspace(line[0], line[1], 20).astype(np.float32)
        pts_px = (line * court.px_per_m).reshape(-1, 1, 2).astype(np.float32)
        pts_img = cv2.perspectiveTransform(pts_px, H_inv)
        if not np.all(np.isfinite(pts_img)) or np.abs(pts_img).max() > 1e5:
            continue
        cv2.polylines(out, [pts_img.astype(np.int32)], False, (0, 255, 255), 2, cv2.LINE_AA)
    return out


def _dist_to_polyline(p, poly) -> float:
    best = float("inf")
    for a, b in zip(poly[:-1], poly[1:]):
        ab, ap = b - a, p - a
        t = np.clip(np.dot(ap, ab) / max(np.dot(ab, ab), 1e-9), 0, 1)
        best = min(best, float(np.linalg.norm(ap - t * ab)))
    return best


class Calibrator:
    def __init__(self, frame: np.ndarray, court: HalfCourtModel):
        self.frame = frame
        self.court = court
        self.obs = CalibrationObservations()
        self.history = []  # (kind, key) de cada clique, para o 'z'
        self.selected = ("point", sorted(court.keypoints_m)[0])

        self.scale = min(1.0, MAX_DISPLAY_WIDTH / frame.shape[1])
        self.view_w = int(frame.shape[1] * self.scale)
        self.view_h = int(frame.shape[0] * self.scale)

        base = court.draw_minimap()
        pad = int(1.5 * court.px_per_m)
        base = cv2.copyMakeBorder(base, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(60, 60, 60))
        self.mini_pad = pad
        self.mini_scale = min(MINIMAP_MAX_WIDTH / base.shape[1], self.view_h / base.shape[0])
        mini = cv2.resize(base, (int(base.shape[1] * self.mini_scale), int(base.shape[0] * self.mini_scale)))
        self.minimap = np.full((self.view_h, mini.shape[1], 3), 60, dtype=np.uint8)
        self.mini_oy = (self.view_h - mini.shape[0]) // 2
        self.minimap[self.mini_oy:self.mini_oy + mini.shape[0]] = mini

        self.result = None
        self.error_msg = None
        self.rim = None         # {x, y, width, source} em px do frame original
        self.rim_clicks = None  # bordas já clicadas enquanto marca o aro ('a')

    # ------------------------------------------------------------------
    # Coordenadas do minimapa
    # ------------------------------------------------------------------
    def _m_to_mini(self, pts_m: np.ndarray) -> np.ndarray:
        """Metros -> coordenadas locais do minimapa."""
        pts_m = np.asarray(pts_m, dtype=np.float64).reshape(-1, 2)
        x = (pts_m[:, 0] * self.court.px_per_m + self.mini_pad) * self.mini_scale
        y = (pts_m[:, 1] * self.court.px_per_m + self.mini_pad) * self.mini_scale + self.mini_oy
        return np.stack([x, y], axis=1)

    def _feature_poly_mini(self, kind, key) -> np.ndarray:
        if kind == "line":
            return self._m_to_mini(self.court.line_polyline_m(key))
        return self._m_to_mini(self.court.arc_polyline_m(key))

    def _pick_on_minimap(self, x, y):
        p = np.array([x, y], dtype=np.float64)
        # Pontos têm prioridade quando o clique está perto deles
        kp_ids = sorted(self.court.keypoints_m)
        kp_pos = self._m_to_mini([self.court.keypoints_m[k] for k in kp_ids])
        d = np.linalg.norm(kp_pos - p, axis=1)
        if d.min() < 12:
            return ("point", kp_ids[int(d.argmin())])
        candidates = [("line", n) for n in self.court.lines_m] + [("arc", n) for n in self.court.arcs_m]
        dists = [_dist_to_polyline(p, self._feature_poly_mini(*f)) for f in candidates]
        if min(dists) < 10:
            return candidates[int(np.argmin(dists))]
        return None

    # ------------------------------------------------------------------
    # Estado
    # ------------------------------------------------------------------
    def _store(self, kind):
        return {"point": self.obs.points, "line": self.obs.lines, "arc": self.obs.arcs}[kind]

    def recompute(self):
        self.result, self.error_msg = None, None
        if self.obs.constraint_count() < 8:
            return
        try:
            self.result = solve_homography(self.obs, self.court)
        except (ValueError, np.linalg.LinAlgError) as e:
            self.error_msg = str(e)

    def on_mouse(self, event, x, y, flags, param):
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        y -= TOP_BAR
        if not 0 <= y < self.view_h:
            return
        if x >= self.view_w:
            picked = self._pick_on_minimap(x - self.view_w, y)
            if picked:
                self.selected = picked
            return

        kind, key = self.selected
        uv = (x / self.scale, y / self.scale)
        if self.rim_clicks is not None:
            self.rim_clicks.append(uv)
            if len(self.rim_clicks) == 2:
                (x1, y1), (x2, y2) = self.rim_clicks
                self.rim = {"x": (x1 + x2) / 2, "y": (y1 + y2) / 2,
                            "width": float(np.hypot(x2 - x1, y2 - y1)), "source": "manual"}
                self.rim_clicks = None
            return
        if kind == "point":
            self.obs.points[key] = uv
        else:
            self._store(kind).setdefault(key, []).append(uv)
        self.history.append(self.selected)
        self.recompute()

    def delete_selected(self):
        kind, key = self.selected
        self._store(kind).pop(key, None)
        self.history = [h for h in self.history if h != self.selected]
        self.recompute()

    def undo(self):
        if not self.history:
            return
        kind, key = self.history.pop()
        store = self._store(kind)
        if kind == "point":
            store.pop(key, None)
        elif store.get(key):
            store[key].pop()
            if not store[key]:
                store.pop(key)
        self.recompute()

    # ------------------------------------------------------------------
    # Desenho
    # ------------------------------------------------------------------
    def _feature_color(self, kind, key):
        if key not in self._store(kind):
            return GRAY
        if self.result is None:
            return GREEN
        return RED if self.result.errors_m.get((kind, key), 0.0) > SUSPECT_ERROR_M else GREEN

    def render(self) -> np.ndarray:
        base = draw_court_on_image(self.frame, self.result.H, self.court) if self.result else self.frame
        view = cv2.resize(base, (self.view_w, self.view_h))

        # Marcações no vídeo
        for kind in ("line", "arc"):
            for key, pixels in self._store(kind).items():
                color = MAGENTA if self.selected == (kind, key) else self._feature_color(kind, key)
                for u, v in pixels:
                    p = (int(u * self.scale), int(v * self.scale))
                    cv2.drawMarker(view, p, color, cv2.MARKER_TILTED_CROSS, 12, 2)
        for kp_id, (u, v) in self.obs.points.items():
            p = (int(u * self.scale), int(v * self.scale))
            if self.selected == ("point", kp_id):
                cv2.circle(view, p, 11, MAGENTA, 2)
            cv2.circle(view, p, 6, self._feature_color("point", kp_id), -1)
            cv2.circle(view, p, 6, (0, 0, 0), 1)
            cv2.putText(view, str(kp_id), (p[0] + 8, p[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3)
            cv2.putText(view, str(kp_id), (p[0] + 8, p[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

        if self.rim:
            c = (int(self.rim["x"] * self.scale), int(self.rim["y"] * self.scale))
            cv2.circle(view, c, max(int(self.rim["width"] * self.scale / 2), 3), ORANGE, 2)
        for u, v in self.rim_clicks or []:
            cv2.drawMarker(view, (int(u * self.scale), int(v * self.scale)), ORANGE, cv2.MARKER_CROSS, 12, 2)

        # Minimapa: linhas/arcos coloridos por estado, depois os pontos
        mini = self.minimap.copy()
        for kind, names in (("line", self.court.lines_m), ("arc", self.court.arcs_m)):
            for key in names:
                selected = self.selected == (kind, key)
                color = MAGENTA if selected else self._feature_color(kind, key)
                if color == GRAY:
                    continue
                poly = self._feature_poly_mini(kind, key).astype(np.int32).reshape(-1, 1, 2)
                cv2.polylines(mini, [poly], False, color, 5 if selected else 3, cv2.LINE_AA)
        for kp_id, pos in zip(sorted(self.court.keypoints_m),
                              self._m_to_mini([self.court.keypoints_m[k] for k in sorted(self.court.keypoints_m)])):
            x, y = int(pos[0]), int(pos[1])
            if self.selected == ("point", kp_id):
                cv2.circle(mini, (x, y), 13, MAGENTA, 3)
            cv2.circle(mini, (x, y), 6, self._feature_color("point", kp_id), -1)
            cv2.circle(mini, (x, y), 6, (0, 0, 0), 1)
            cv2.putText(mini, str(kp_id), (x + 8, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 2)
            cv2.putText(mini, str(kp_id), (x + 8, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        top_y = int(self._m_to_mini([(0, 0)])[0, 1])
        bottom_y = int(self._m_to_mini([(0, self.court.length_m)])[0, 1])
        cv2.putText(mini, "LINHA DE FUNDO (cesta)", (10, top_y - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        far_line = "LINHA CENTRAL" if "linha central" in self.court.lines_m else "LINHA DE CIMA"
        cv2.putText(mini, far_line, (10, bottom_y + 34), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        content = np.hstack([view, mini])
        canvas = np.zeros((TOP_BAR + content.shape[0] + BOTTOM_BAR, content.shape[1], 3), dtype=np.uint8)
        canvas[TOP_BAR:TOP_BAR + content.shape[0]] = content

        # Barra de instruções
        kind, key = self.selected
        name = self.court.keypoint_names[key] if kind == "point" else key
        how = "clique onde ele esta no video" if kind == "point" else "clique 2-4 vezes AO LONGO dela no video"
        label = f"{KIND_LABEL[kind]} [{key}]" if kind == "point" else KIND_LABEL[kind]
        line1 = f"Selecionado: {label} {name} -> {how}"
        if self.rim_clicks is not None:
            line1 = "ARO: clique na borda " + ("ESQUERDA" if not self.rim_clicks else "DIREITA") + " do aro no video"
        if self.error_msg:
            line2, color2 = self.error_msg, RED
        elif self.result is None:
            falta = 8 - self.obs.constraint_count()
            line2 = f"Faltam dados ({falta} restricoes). Ponto = 2, cada clique numa linha = 1 (max 2 por linha)."
            color2 = (255, 255, 255)
        else:
            ok = self.result.rms_m <= GOOD_ERROR_M
            verdict = "BOM - aperte Enter para salvar" if ok else "RUIM - corrija o que esta em vermelho"
            line2 = f"{self.obs.total()} marcacoes | erro {self.result.rms_m:.2f} m | {verdict}"
            color2 = (0, 255, 0) if ok else (0, 128, 255)
        cv2.putText(canvas, line1, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, MAGENTA, 1, cv2.LINE_AA)
        cv2.putText(canvas, line2, (8, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color2, 1, cv2.LINE_AA)
        help_txt = ("minimapa: escolher ponto/linha/arco | video: marcar | a: aro | d: apagar selecionado | "
                    "z: desfazer | Enter: salvar | Esc: sair")
        cv2.putText(canvas, help_txt, (8, canvas.shape[0] - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)
        return canvas


def main():
    parser = argparse.ArgumentParser(description="Calibração manual da homografia (3x3, câmera fixa)")
    parser.add_argument("--video", required=True, help="Vídeo do jogo")
    parser.add_argument("--frame", type=int, default=None,
                        help="Calibra sobre este frame. Sem ele, usa a quadra sem jogadores (mediana do vídeo)")
    parser.add_argument("--court", default="assets/court_3x3_half.json",
                        help="Modelo da quadra: court_3x3_half.json (meia quadra de 5x5) ou "
                             "court_3x3_fiba.json (quadra oficial 3x3, 15 x 11 m)")
    parser.add_argument("--out", default=None, help="JSON de saída (padrão: assets/calibration/<video>.json)")
    parser.add_argument("--load", default=None, help="Calibração existente para continuar editando")
    args = parser.parse_args()

    out_path = Path(args.out) if args.out else Path("assets/calibration") / f"{Path(args.video).stem}.json"
    court = HalfCourtModel(args.court)
    if args.frame is None:
        print("Montando a imagem da quadra sem jogadores (mediana de 31 frames)...")
        frame = read_clean_court(args.video)
    else:
        frame = read_frame(args.video, args.frame)
    calib = Calibrator(frame, court)

    if args.load:
        with open(args.load, "r", encoding="utf-8") as f:
            loaded = json.load(f)
        calib.obs = CalibrationObservations.from_json(loaded)
        calib.rim = loaded.get("rim")
        calib.recompute()

    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(WINDOW, calib.on_mouse)

    while True:
        cv2.imshow(WINDOW, calib.render())
        key = cv2.waitKey(30) & 0xFF
        if key == 27 or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            cv2.destroyAllWindows()
            print("Saiu sem salvar.")
            return
        if key == ord("a"):
            calib.rim_clicks = []
        elif key == ord("d"):
            calib.delete_selected()
        elif key == ord("z"):
            if calib.rim_clicks is not None:  # marcando o aro: desfaz só o clique do aro
                if calib.rim_clicks:
                    calib.rim_clicks.pop()
                else:
                    calib.rim_clicks = None  # nenhum clique ainda: sai do modo aro
            else:
                calib.undo()
        elif key == 13:
            if calib.result is not None:
                break
            print("Ainda não há dados suficientes para salvar.")
    cv2.destroyAllWindows()

    result = calib.result
    check = draw_court_on_image(frame, result.H, court)
    cv2.putText(check, f"erro: {result.rms_m:.2f} m ({calib.obs.total()} marcacoes)", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2, cv2.LINE_AA)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "video": str(args.video),
        "frame": args.frame if args.frame is not None else "mediana",
        "court_template": args.court,
        "image_size": [int(frame.shape[1]), int(frame.shape[0])],
        "reprojection_error_m": round(result.rms_m, 4),
        **calib.obs.to_json(),
    }
    if calib.rim:
        data["rim"] = calib.rim
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=4)
    check_path = out_path.with_suffix(".png")
    cv2.imwrite(str(check_path), check)
    print(f"Erro: {result.rms_m:.2f} m com {calib.obs.total()} marcações.")
    if result.rms_m > GOOD_ERROR_M:
        print(f"ATENÇÃO: erro acima de {GOOD_ERROR_M} m. Rode de novo com --load {out_path} para corrigir.")
    if not calib.rim:
        print("Sem o aro marcado ('a'): o pipeline não vai dizer se os arremessos foram cesta.")
    print(f"Calibração salva em {out_path} (conferência: {check_path})")


if __name__ == "__main__":
    main()
