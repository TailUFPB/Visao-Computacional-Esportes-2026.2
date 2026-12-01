"""Vídeo que mostra a homografia automática se calculando, com os tempos reais.

1. `gravar`: lê o arquivo no ritmo do relógio e roda o detector e o motor do projeto, sem nada pronto antes.
   Guarda tudo o que aconteceu e quando (candidatas, notas, estados) num JSON.
2. `desenhar`: monta o vídeo a partir desse registro. Nada é recalculado: cada desenho só aparece no
   instante em que o motor o produziu.

    python scripts/demo_auto_homography.py gravar --video videos/jogo.mp4 --seconds 30 --log outputs/demo/jogo.json
    python scripts/demo_auto_homography.py desenhar --log outputs/demo/jogo.json --title "LPB 3" --out outputs/demo/jogo.mp4
"""
import argparse
import json
import multiprocessing as mp
import os
import queue
import subprocess
import sys
import threading
import time
from bisect import bisect_right
from pathlib import Path

for var in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(var, "1")

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


DETECT_EVERY_S = 0.25  # a mesma cadência do benchmark

# ------------------------------------------------------------------------ gravar
def gravar(args):
    from court_homography.auto import AutoHomographyEngine, EngineConfig
    from src.core.live_source import LiveSource
    from src.detectors.players.rfdetr_detector import RFDETRDetector
    from src.homography.auto_homography_step import make_executor, observations

    detector = RFDETRDetector(args.detector, confidence=0.5)
    detector.raw_rim_confidence = 0.3
    progress = mp.get_context("spawn").Queue()
    log = {"video": str(Path(args.video).resolve()), "inicio_s": args.start, "frames": [], "deteccoes": [], "busca": []}
    with make_executor(args.workers, progress) as pool:
        list(pool.map(_warm, range(args.workers)))  # processos prontos antes do relógio começar
        source = LiveSource(args.video, start_s=args.start)
        detector.detect(np.zeros((source.size[1], source.size[0], 3), np.uint8))
        log.update(fps=source.fps, tamanho=list(source.size))
        engine = AutoHomographyEngine(EngineConfig(), pool)
        latest, ready, stop = {}, [], threading.Event()

        def detect_loop():
            last, next_t = -1, 0.0
            while not stop.is_set():
                f = latest.get("f")
                if f is None or f.frame_id == last or f.timestamp < next_t:
                    time.sleep(0.005)
                    continue
                last, next_t = f.frame_id, f.timestamp + DETECT_EVERY_S
                detector.detect(f.image)
                ready.append((f.frame_id, list(detector.last_raw)))

        threading.Thread(target=detect_loop, daemon=True).start()
        source.start()
        while (frame := source.read()) is not None and frame.timestamp <= args.seconds:
            latest["f"] = frame
            new = ready.pop() if ready else None
            ready.clear()
            obs = None if new is None else observations(new[1], source.size)
            out = engine.observe(frame.image, obs, frame.timestamp)
            now = time.monotonic() - source._t0
            q = out.quality
            log["frames"].append({
                "id": frame.frame_id, "t": now, "estado": out.state.value, "motivo": out.reason, "versao": out.version,
                "camera": None if out.camera is None else out.camera.params.tolist(),
                "ajustando": None if engine.anchor is None or out.camera is not None else engine.anchor.params.tolist(),
                "emite": out.homography is not None, "qualidade": None if q is None else q.to_dict(), "evento": out.event,
                "busca_ligada": engine.search_job is not None, "trabalho": [1280, round(1280 * source.size[1] / source.size[0])]})
            if new is not None:
                log["deteccoes"].append({"id": new[0], "t": now, "caixas": new[1]})
            while True:
                try:
                    log["busca"].append({"t": now, **progress.get_nowait()})
                except queue.Empty:
                    break
        stop.set()
        log["descartados"], log["eventos"] = source.dropped, engine.events
        source.close()
        pool.shutdown(wait=False, cancel_futures=True)
    Path(args.log).parent.mkdir(parents=True, exist_ok=True)
    Path(args.log).write_text(json.dumps(log))
    emit = [f["t"] for f in log["frames"] if f["emite"]]
    print(f"{len(log['frames'])} frames ({log['descartados']} descartados), {len(log['deteccoes'])} detecções, "
          f"{len(log['busca'])} levas; 1ª homografia {emit[0] if emit else None}")
    for e in log["eventos"]:
        print("  ", e["t"], e["estado"], e["motivo"], e["nota"])


def _warm(_):
    from court_homography.auto import search_camera  # noqa: F401
    time.sleep(0.5)


# ---------------------------------------------------------------------- desenhar
W, H, HEAD, VW, VH = 1920, 1080, 70, 1440, 810
BG, CARD, INK, MUTED, GRID = (14, 17, 22), (22, 27, 34), (240, 243, 246), (148, 158, 170), (48, 56, 66)
BLUE, YELLOW, GREEN, ORANGE, RED = (96, 165, 250), (250, 204, 21), (52, 211, 120), (251, 146, 60), (248, 80, 80)
STATE_COLOR = {"PROCURANDO": BLUE, "AJUSTANDO": YELLOW, "TRAVADA": GREEN, "SUSPEITA": ORANGE, "INDISPONIVEL": RED}
STAGES = [("PROCURANDO", "Procura as marcas e testa posições"), ("AJUSTANDO", "Ajusta e confere a melhor"),
          ("TRAVADA", "Usa e continua se testando")]


def num(v, d=2):
    return f"{v:.{d}f}".replace(".", ",")


class Painter:
    def __init__(self, log, title, subtitle, reference):
        from court_homography.auto import Camera, court
        from src.homography.panel import _font
        self.log, self.title, self.subtitle, self.ref = log, title, subtitle, reference
        self.Camera, self.court, self.font_of, self.fonts = Camera, court, _font, {}
        self.size = tuple(log["frames"][0]["trabalho"])
        self.times = [f["t"] for f in log["frames"]]
        self.det_times = [d["t"] for d in log["deteccoes"]]
        self.search, self.slow = log["busca"], 1
        self.total = self.times[-1]
        # as notas de busca feitas com a homografia travada são desafios
        states = log["frames"]
        for m in self.search:
            m["desafio"] = states[max(0, bisect_right(self.times, m["t"]) - 1)]["estado"] == "TRAVADA"

    def font(self, size):
        return self.fonts.setdefault(size, self.font_of(size))

    def text(self, d, xy, s, size, fill=INK, anchor="la"):
        d.text(xy, s, font=self.font(size), fill=fill, anchor=anchor)

    def wrap(self, d, s, size, width):
        lines, cur = [], ""
        for w in s.split():
            if d.textlength((cur + " " + w).strip(), font=self.font(size)) > width and cur:
                lines.append(cur)
                cur = w
            else:
                cur = (cur + " " + w).strip()
        return lines + [cur] if cur else lines

    def court_lines(self, image, params, color, thick, alpha=1.0, rim=False):
        cam = self.Camera(np.array(params), self.size)
        s, layer = VW / self.size[0], image if alpha >= 1 else image.copy()
        for pts, _, _ in self.court.ELEMENTS.values():
            uv = cam.project(np.c_[pts, np.zeros(len(pts))]) * s
            ok, run = np.isfinite(uv).all(1) & (np.abs(uv) < 6000).all(1), []
            for p, good in zip(np.r_[uv, [[0, 0]]], np.r_[ok, False]):
                if good:
                    run.append(p)
                    continue
                if len(run) > 1:
                    cv2.polylines(layer, [np.int32(np.round(np.array(run) * 8))], False, color, thick, cv2.LINE_AA, 3)
                run = []
        if rim:
            uv, px = cam.rim()
            if np.isfinite(uv).all() and 0 < px < 2000:
                cv2.ellipse(layer, tuple(int(v) for v in np.clip(uv * s, -2000, 9000)),
                            (max(5, int(.225 * px * s)), max(3, int(.09 * px * s))), 0, 0, 360, color, thick, cv2.LINE_AA)
        if alpha < 1:
            cv2.addWeighted(layer, alpha, image, 1 - alpha, 0, image)

    def video(self, frame, t, f):
        v = cv2.cvtColor(cv2.resize(frame, (VW, VH), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        if f["camera"] is None and f["ajustando"] is None and f["busca_ligada"]:
            live = [m for m in self.search if m["tipo"] == "busca" and m["t"] <= t and m["t"] >= self.search_started(t)]
            marks = [m for m in live if m["etapa"] == "marcas"]
            if marks:
                layer, s = v.copy(), VW / self.size[0]
                for x1, y1, x2, y2 in marks[-1]["segmentos"]:
                    cv2.line(layer, (int(x1 * s), int(y1 * s)), (int(x2 * s), int(y2 * s)), (90, 220, 255), 2, cv2.LINE_AA)
                cv2.addWeighted(layer, .75, v, .25, 0, v)
            last = {m["rodada"]: m for m in live if m["candidatas"]}
            for m in last.values():
                for score, params in m["candidatas"][1:3]:
                    self.court_lines(v, params, ORANGE, 1, .45)
            best = max((m["candidatas"][0] for m in last.values()), key=lambda c: c[0], default=None)
            if best is not None:
                self.court_lines(v, best[1], ORANGE, 2)
        elif f["ajustando"] is not None and f["estado"] == "AJUSTANDO":
            self.court_lines(v, f["ajustando"], YELLOW, 2, rim=True)
        elif f["camera"] is not None:
            self.court_lines(v, f["camera"], STATE_COLOR[f["estado"]], 2, rim=True)
            if self.ref is not None and t > self.total - self.ref["mostrar_s"]:
                s = VW / self.size[0]
                for x, y in self.ref["pontos"]:
                    p = (int(x * s), int(y * s))
                    cv2.drawMarker(v, p, (0, 0, 0), cv2.MARKER_TILTED_CROSS, 18, 5, cv2.LINE_AA)
                    cv2.drawMarker(v, p, (255, 255, 255), cv2.MARKER_TILTED_CROSS, 16, 2, cv2.LINE_AA)
        return v

    def search_started(self, t):
        """Início da busca atual: última vez em que ela foi ligada."""
        i = bisect_right(self.times, t) - 1
        while i > 0 and self.log["frames"][i - 1]["busca_ligada"]:
            i -= 1
        return self.times[max(i, 0)] - 1e-6

    def side(self, d, t, f):
        x, y, w = VW + 28, HEAD + 26, W - VW - 56
        color = STATE_COLOR[f["estado"]]
        self.text(d, (x, y), {"INDISPONIVEL": "INDISPONÍVEL"}.get(f["estado"], f["estado"]), 40, color)
        y += 54
        for line in self.wrap(d, "" if f["motivo"] == "início" else f["motivo"], 20, w)[:2]:
            self.text(d, (x, y), line, 20, MUTED)
            y += 27
        y = HEAD + 150
        order = [s for s, _ in STAGES]
        here = order.index(f["estado"]) if f["estado"] in order else -1
        for i, (_, label) in enumerate(STAGES):
            on = here == i
            d.ellipse((x, y + 4, x + 14, y + 18), fill=STATE_COLOR[order[i]] if here >= i else GRID)
            self.text(d, (x + 26, y), label, 19, INK if on else MUTED)
            y += 32
        y += 14
        tested = sum(m.get("testadas", 0) for m in self.search if m["t"] <= t and m["tipo"] == "busca")
        self.text(d, (x, y), "Posições de câmera testadas", 18, MUTED)
        self.text(d, (x, y + 22), f"{tested:,}".replace(",", "."), 38)
        y += 84
        self.text(d, (x, y), "Nota do encaixe" if f["camera"] or f["ajustando"] else "Melhor nota até agora", 18, MUTED)
        q = f["qualidade"]
        score = q["score"] if q else self.best(t) if f["busca_ligada"] else None
        self.text(d, (x, y + 22), "—" if score is None else num(score), 38, color if score is not None else MUTED)
        self.text(d, (x + w, y + 36), f"versão {f['versao']}" if f["emite"] else "não emite metros", 18,
                  INK if f["emite"] else MUTED, "ra")
        y += 80
        rows = []
        if q:
            rows.append(("Elementos da quadra confirmados", str(q["supported"])))
            rim = q["rim_error_m"]
            rows.append(("Aro previsto × aro visto", "sem aro visto" if rim is None else num(rim) + " m"))
            rows.append(("Pés dentro da quadra", "—" if q["feet_inside"] is None else f"{q['feet_inside'] * 100:.0f}%"))
        for label, value in rows:
            self.text(d, (x, y), label, 18, MUTED)
            self.text(d, (x + w, y), value, 18, INK, "ra")
            y += 27

    def best(self, t):
        start = self.search_started(t)
        return max((m["candidatas"][0][0] for m in self.search
                    if m["tipo"] == "busca" and m["candidatas"] and start <= m["t"] <= t), default=None)

    def minimap(self, d, t, f):
        x0, y0, k = VW + 28, HEAD + 560, 22.5  # px por metro; 15 x 11 m
        mw, mh = 15 * k, 11 * k
        x0 += (W - VW - 56 - mw) / 2
        self.text(d, (VW + 28, y0 - 32), "Jogadores em metros", 18, MUTED)
        on = f["emite"]
        d.rectangle((x0, y0, x0 + mw, y0 + mh), outline=MUTED if on else GRID, fill=CARD)
        for pts, _, _ in self.court.ELEMENTS.values():
            p = [(x0 + a * k, y0 + b * k) for a, b in pts if -.01 <= a <= 15.01 and -.01 <= b <= 11.01]
            if len(p) > 1:
                d.line(p, fill=(120, 130, 142) if on else GRID, width=2)
        if not on:
            self.text(d, (x0 + mw / 2, y0 + mh / 2), "sem homografia", 20, MUTED, "mm")
            return
        i = bisect_right(self.det_times, t) - 1
        if i < 0:
            return
        G = self.Camera(np.array(f["camera"]), self.size).homography_for(tuple(self.log["tamanho"]))
        for b in self.log["deteccoes"][i]["caixas"]:
            if int(b[5]) not in PEOPLE or b[4] < .5:
                continue
            z = G @ np.array([(b[0] + b[2]) / 2, b[3], 1])
            a, c = z[:2] / z[2]
            if -.3 <= a <= 15.3 and -.3 <= c <= 11:
                d.ellipse((x0 + a * k - 7, y0 + c * k - 7, x0 + a * k + 7, y0 + c * k + 7), fill=GREEN)

    def chart(self, d, t):
        x0, y0, x1, y1 = 70, HEAD + VH + 46, W - 40, H - 34
        span, top = max(self.total, 10), 1.35
        X, Y = (lambda s: x0 + (x1 - x0) * s / span), (lambda v: y1 - (y1 - y0) * min(max(v, 0), top) / top)
        self.text(d, (x0, y0 - 34), "Nota do encaixe ao longo do tempo", 18, MUTED)
        lx = x0 + 330
        for c, label in ((ORANGE, "candidata da busca"), (YELLOW, "em ajuste"), (GREEN, "em uso"), (MUTED, "rival testada com a homografia em uso")):
            d.ellipse((lx, y0 - 28, lx + 10, y0 - 18), fill=c)
            self.text(d, (lx + 18, y0 - 34), label, 18, MUTED)
            lx += 46 + d.textlength(label, font=self.font(18))
        for v in (0, .5, 1):
            d.line((x0, Y(v), x1, Y(v)), fill=GRID, width=1)
            self.text(d, (x0 - 12, Y(v)), num(v, 1), 16, MUTED, "rm")
        for s in range(0, int(span) + 1, 5):
            self.text(d, (X(s), y1 + 8), f"{s} s", 16, MUTED, "ma")
        for m in self.search:
            if m["t"] > t or m["tipo"] != "busca" or not m["candidatas"]:
                continue
            c, r = (MUTED, 3) if m["desafio"] else (ORANGE, 4)
            for score, _ in m["candidatas"][:3]:
                if score > 0:
                    d.ellipse((X(m["t"]) - r, Y(score) - r, X(m["t"]) + r, Y(score) + r), fill=c)
        prev = None
        for f in self.log["frames"]:
            if f["t"] > t:
                break
            q = f["qualidade"]
            p = (X(f["t"]), Y(q["score"])) if q and (f["emite"] or f["estado"] == "AJUSTANDO") else None
            if p and prev:
                d.line((prev, p), fill=STATE_COLOR[f["estado"]], width=4)
            prev = p
        d.line((X(t), y0, X(t), y1), fill=(90, 100, 112), width=1)

    def caption(self, d, t, f):
        """Uma frase simples sobre o vídeo: o que está acontecendo agora."""
        s = f["estado"]
        if self.ref is not None and f["emite"] and t > self.total - self.ref["mostrar_s"]:
            text = self.ref["texto"]
        elif s == "PROCURANDO" and not f["busca_ligada"]:
            text = "Nada marcado. Junta alguns frames para apagar os jogadores da imagem"
        elif s == "PROCURANDO" and not any(self.search_started(t) <= m["t"] <= t for m in self.search):
            text = "Procura as linhas da quadra na imagem"
        elif s == "PROCURANDO":
            text = "Azul: linhas achadas na imagem. Laranja: quadras testadas"
        elif s == "AJUSTANDO":
            text = "Melhor candidata: ajusta e confere em outros frames antes de usar"
        elif s == "TRAVADA":
            text = "Homografia em uso. O sistema continua procurando uma melhor"
            since = [m for m in self.search if m["desafio"] and m["tipo"] == "busca" and m["candidatas"] and t - 1.5 < m["t"] <= t]
            if since:
                text = "Desafio: busca do zero de novo para ver se existe encaixe melhor"
        else:
            text = f["motivo"][0].upper() + f["motivo"][1:]
        if text:
            w = d.textlength(text, font=self.font(24))
            d.rounded_rectangle((24, HEAD + VH - 66, 24 + w + 36, HEAD + VH - 18), 8, fill=(14, 17, 22))
            self.text(d, (42, HEAD + VH - 42), text, 24, INK, "lm")

    def frame(self, image, t):
        from PIL import Image, ImageDraw
        f = self.log["frames"][max(0, bisect_right(self.times, t) - 1)] if self.times[0] <= t else \
            {"estado": "PROCURANDO", "motivo": "início", "camera": None, "ajustando": None, "emite": False,
             "qualidade": None, "versao": 0, "busca_ligada": False}
        canvas = Image.new("RGB", (W, H), BG)
        canvas.paste(Image.fromarray(self.video(image, t, f)), (0, HEAD))
        d = ImageDraw.Draw(canvas)
        self.text(d, (28, HEAD // 2), self.title, 28, INK, "lm")
        self.text(d, (44 + d.textlength(self.title, font=self.font(28)), HEAD // 2 + 2), self.subtitle, 20, MUTED, "lm")
        self.text(d, (W - 28, HEAD // 2), f"{num(t, 1)} s", 30, INK, "rm")
        self.text(d, (W - 150, HEAD // 2 + 2), "tempo real" if self.slow == 1 else f"câmera lenta {self.slow}x", 20, MUTED if self.slow == 1 else YELLOW, "rm")
        self.caption(d, t, f)
        self.side(d, t, f)
        self.minimap(d, t, f)
        self.chart(d, t)
        return np.array(canvas)


PEOPLE = set()


def reference(path, kind_item, log, show_s):
    """Referência independente (não entra no ajuste), comparada com a última homografia deste registro."""
    if path is None:
        return None
    from scripts.bench_auto_homography import reference_errors
    from court_homography.auto import Camera
    item = next(i for i in json.loads(Path(path).read_text(encoding="utf-8"))["videos"] if i["nome"] == kind_item)
    ref, size = item["referencia"], tuple(log["tamanho"])
    last = next(f for f in reversed(log["frames"]) if f["camera"] is not None)
    cam = Camera(np.array(last["camera"]), tuple(last["trabalho"]))
    e = reference_errors(ref, cam, size)
    data = json.loads((ROOT / ref["arquivo"]).read_text(encoding="utf-8"))
    if ref["tipo"] == "conferencia":
        k = 1280 / data["image_size"][0]
        pts = [p for group in (data.get("lines", []), data.get("arcs", [])) for g in group for p in g.get("pixels", g.get("points", []))]
        pts += [p.get("pixel", p.get("image")) for p in data.get("points", [])]
        pts = [(p[0] * k, p[1] * k) for p in pts if p]
        what = "marcas feitas à parte por uma pessoa"
    else:
        k = 1280 / data["imagem"][0]
        pts = [(p["u"] * k, p["v"] * k) for p in data["pontos"]]
        what = "pontos marcados por pessoas (TrackID3x3)"
    text = f"Conferência com {len(e)} {what}: 95% dos erros até {num(np.percentile(e, 95))} m, máximo {num(e.max())} m"
    print(text)
    return {"pontos": pts, "texto": text, "mostrar_s": show_s}


def desenhar(args):
    from src.homography.auto_homography_step import PERSON_IDS
    PEOPLE.update(PERSON_IDS)
    log = json.loads(Path(args.log).read_text())
    ref = reference(args.manifest, args.ref, log, 6.0) if args.ref else None
    p = Painter(log, args.title, args.subtitle, ref)
    cap, fps = cv2.VideoCapture(log["video"]), log["fps"]
    cap.set(cv2.CAP_PROP_POS_MSEC, log["inicio_s"] * 1000)
    step = max(1, round(fps / 30))
    ff = None if args.still is not None else subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", f"{fps / step}",
         "-i", "-", "-r", "30", "-c:v", "libx264", "-crf", "19", "-preset", "fast", "-pix_fmt", "yuv420p", args.out], stdin=subprocess.PIPE)
    begin, end = args.span or (0, p.total)
    p.slow = args.slow
    if args.span:
        cap.set(cv2.CAP_PROP_POS_MSEC, (log["inicio_s"] + begin) * 1000)
    for i in range(round(begin * fps), int(min(end, p.total) * fps)):
        ok, image = cap.read()
        if not ok:
            break
        if args.still is not None:
            if any(abs(i / fps - s) < .5 / fps for s in args.still):
                cv2.imwrite(args.out.replace(".mp4", f"_{i / fps:.1f}.jpg"), cv2.cvtColor(p.frame(image, i / fps), cv2.COLOR_RGB2BGR))
        elif i % step == 0:
            for k in range(args.slow):  # em câmera lenta o painel continua no instante certo, entre um frame e outro
                ff.stdin.write(p.frame(image, (i + k / args.slow) / fps).tobytes())
    if ff is not None:
        ff.stdin.close()
        ff.wait()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gravar")
    g.add_argument("--video", required=True)
    g.add_argument("--start", type=float, default=0.0)
    g.add_argument("--seconds", type=float, default=30.0)
    g.add_argument("--workers", type=int, default=4)
    g.add_argument("--detector", default="models/detector/rfdetr-m-basketball.pth")
    g.add_argument("--log", required=True)
    r = sub.add_parser("desenhar")
    r.add_argument("--log", required=True)
    r.add_argument("--title", default="")
    r.add_argument("--subtitle", default="")
    r.add_argument("--manifest", default="assets/homography_auto/manifesto.json")
    r.add_argument("--ref", default=None, help="nome do vídeo no manifesto que tem referência independente")
    r.add_argument("--still", type=float, nargs="*", default=None, help="só quadros nestes segundos (para revisar)")
    r.add_argument("--span", type=float, nargs=2, default=None, help="só este trecho (s)")
    r.add_argument("--slow", type=int, default=1, help="câmera lenta: repete cada frame N vezes")
    r.add_argument("--out", required=True)
    args = ap.parse_args()
    {"gravar": gravar, "desenhar": desenhar}[args.cmd](args)


if __name__ == "__main__":
    main()
