"""Benchmark da homografia automática: roda o motor em vídeos e mede contra referências independentes.

As referências nunca entram no ajuste: são os cliques de conferência
(assets/calibration/conferencia) e os pontos humanos do dataset TrackID3x3.
Vídeo sem referência sai como "não medido" — o script não inventa anotação.

    python scripts/bench_auto_homography.py --manifest assets/homography_auto/manifesto.json --split teste
    python scripts/bench_auto_homography.py --video videos/jogo.mp4 --start 60 --seconds 60

O relógio é simulado por padrão: cada busca e cada verificação ficam prontas
depois de uma duração fixa (medida em máquina livre), então o resultado não
depende da carga do computador. Com --realtime o vídeo corre no relógio de verdade.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

for var in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(var, "1")

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from court_homography import CalibrationObservations, HalfCourtModel
from court_homography.auto import AutoHomographyEngine, EngineConfig
from court_homography.calibration import _residuals

from src.homography.auto_homography_step import HomographyInfo, make_executor, observations
from src.homography.panel import HomographyPanelStep

SEARCH_S, CHECK_S = 4.5, 0.8


class SimulatedFuture:
    def __init__(self, future, clock, due):
        self.future, self.clock, self.due, self._cancelled = future, clock, due, False

    def done(self):
        return self._cancelled or self.clock[0] >= self.due

    def cancelled(self):
        return self._cancelled

    def cancel(self):
        if self.done():
            return False
        self._cancelled = True
        return self.future.cancel()

    def exception(self):
        return self.future.exception()

    def result(self):
        return self.future.result()


class SimulatedExecutor:
    def __init__(self, pool, workers):
        self.pool, self.clock, self.workers, self.busy = pool, [0.0], workers, []

    def submit(self, fn, *args):
        now = self.clock[0]
        self.busy = sorted(b for b in self.busy if b > now)
        search = fn.__name__ == "job_search"
        start = now if not search or len(self.busy) < self.workers else self.busy[-self.workers]
        due = start + (SEARCH_S if search else CHECK_S)
        if search:
            self.busy.append(due)
        return SimulatedFuture(self.pool.submit(fn, *args), self.clock, due)


def reference_errors(ref: dict, camera, frame_size) -> np.ndarray:
    G = camera.homography_for(frame_size)
    if ref["tipo"] == "conferencia":
        data = json.loads((ROOT / ref["arquivo"]).read_text(encoding="utf-8"))
        court = HalfCourtModel(data["court_template"])
        sx, sy = frame_size[0] / data["image_size"][0], frame_size[1] / data["image_size"][1]
        skip = set(ref.get("ignorar", []))
        data["lines"] = [l for l in data["lines"] if l["name"] not in skip]
        data["arcs"] = [a for a in data["arcs"] if a["name"] not in skip]
        r, _ = _residuals(G @ np.diag([sx, sy, 1.0]), CalibrationObservations.from_json(data), court)
        return np.abs(r)
    data = json.loads((ROOT / ref["arquivo"]).read_text(encoding="utf-8"))
    s = frame_size[0] / data["imagem"][0]
    P = np.array([[p["u"] * s, p["v"] * s, 1] for p in data["pontos"]])
    T = np.array([[p["x_m"], p["y_m"]] for p in data["pontos"]])
    z = P @ G.T
    return np.linalg.norm(z[:, :2] / z[:, 2:] - T, axis=1)


class Detections:
    """Detecção do vídeo inteiro uma vez só (o detector é o mesmo do pipeline), com cache em disco."""

    def __init__(self, weights, cache_dir, every_s=0.25):
        self.weights, self.cache, self.every_s, self.detector = weights, Path(cache_dir), every_s, None

    def load(self, video: str, start: float, seconds: float) -> dict:
        path = self.cache / f"{Path(video).stem}_{start:g}_{seconds:g}.json"
        if path.exists():
            return json.loads(path.read_text())
        if self.detector is None:
            from src.detectors.players.rfdetr_detector import RFDETRDetector
            self.detector = RFDETRDetector(self.weights, confidence=0.5)
            self.detector.raw_rim_confidence = 0.3
        cap = cv2.VideoCapture(video)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        cap.set(cv2.CAP_PROP_POS_MSEC, start * 1000)
        step, out, i = max(1, round(fps * self.every_s)), {}, 0
        while i < seconds * fps:
            ok, frame = cap.read()
            if not ok:
                break
            if i % step == 0:
                self.detector.detect(frame)
                out[i] = self.detector.last_raw
            i += 1
        data = {"fps": fps, "n": i, "det": out}
        self.cache.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data))
        return data


def run(item: dict, pool, detections: Detections, out_dir: Path, realtime: bool, write: bool) -> dict:
    start, seconds = item.get("inicio_s", 0.0), item.get("duracao_s", 60.0)
    d = detections.load(item["video"], start, seconds)
    det = {int(k): v for k, v in d["det"].items()}
    cap = cv2.VideoCapture(item["video"])
    cap.set(cv2.CAP_PROP_POS_MSEC, start * 1000)
    executor = pool if realtime else SimulatedExecutor(pool, 4)
    engine, panel = AutoHomographyEngine(EngineConfig(), executor), HomographyPanelStep()
    rows, lat, writer, next_w, t0 = [], [], None, 0.0, time.monotonic()
    size = last_camera = None
    for i in range(d["n"]):
        ok, frame = cap.read()
        if not ok:
            break
        t, size = i / d["fps"], (frame.shape[1], frame.shape[0])
        if realtime:
            late = time.monotonic() - t0 - t
            if late < 0:
                time.sleep(-late)
            elif late > 1.5 / d["fps"] and i not in det:
                continue
        else:
            if d["fps"] > 40 and i % 2 and i not in det:
                continue
            executor.clock[0] = t
        obs = observations(det[i], size) if i in det else None
        a = time.perf_counter()
        out = engine.observe(frame, obs, t)
        lat.append(time.perf_counter() - a)
        last_camera = out.camera or last_camera
        rows.append({"t": round(t, 3), "estado": out.state.value, "emite": out.homography is not None,
                     "versao": out.version, "segmento": out.segment})
        if write:
            shown = cv2.resize(frame, (1280, int(round(1280 * size[1] / size[0]))))
            q = out.quality
            class D:  # o painel só lê estes campos
                timestamp = t
                image, homography_info = shown, HomographyInfo(
                    out.state.value, out.reason, out.version, out.segment, None if q is None else q.score, None,
                    None if q is None or not np.isfinite(q.rim_error_m) else q.rim_error_m,
                    max(0.0, t - out.verified_at) if out.verified_at > -1e8 else float("inf"), None, out.camera, out.event)
            panel.process(D)
            if writer is None:
                out_dir.mkdir(parents=True, exist_ok=True)
                writer = cv2.VideoWriter(str(out_dir / f"{item['nome']}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 15,
                                         (shown.shape[1], shown.shape[0]))
            if t >= next_w:
                writer.write(shown)
                next_w += 1 / 15
    if writer is not None:
        writer.release()
    first = next((r["t"] for r in rows if r["emite"]), None)
    result = {"nome": item["nome"], "frames": len(rows), "cobertura": round(float(np.mean([r["emite"] for r in rows])), 3),
              "primeira_homografia_s": first, "versoes": engine.version, "segmentos": engine.segment,
              "observe_ms": {"mediana": round(float(np.median(lat)) * 1e3, 1), "p95": round(float(np.percentile(lat, 95)) * 1e3, 1)},
              "eventos": engine.events}
    ref = item.get("referencia")
    if ref is None:
        result["erro_m"] = "não medido (sem referência)"
    elif last_camera is None:
        result["erro_m"] = "não medido (o sistema se absteve)"
    else:
        e = reference_errors(ref, last_camera, size)
        result["erro_m"] = {"mediana": round(float(np.median(e)), 3), "p95": round(float(np.percentile(e, 95)), 3),
                            "max": round(float(e.max()), 3), "n": len(e)}
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--manifest")
    p.add_argument("--split", default=None, help="desenvolvimento, teste_v1 ou teste_final")
    p.add_argument("--video")
    p.add_argument("--start", type=float, default=0.0)
    p.add_argument("--seconds", type=float, default=60.0)
    p.add_argument("--detector", default="models/detector/rfdetr-m-basketball.pth")
    p.add_argument("--cache", default="outputs/homografia_auto/cache")
    p.add_argument("--out", default="outputs/homografia_auto")
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--realtime", action="store_true")
    p.add_argument("--no-video", action="store_true")
    args = p.parse_args()
    if args.video:
        items = [{"nome": Path(args.video).stem, "video": args.video, "inicio_s": args.start, "duracao_s": args.seconds}]
    elif args.manifest:
        items = [i for i in json.loads(Path(args.manifest).read_text(encoding="utf-8"))["videos"]
                 if args.split in (None, i["split"])]
    else:
        p.error("informe --manifest ou --video")
    detections, results, out = Detections(args.detector, args.cache), [], Path(args.out)
    with make_executor(args.workers) as pool:
        for item in items:
            if not Path(item["video"]).exists():
                print(f"{item['nome']}: vídeo ausente ({item.get('fonte', item['video'])})")
                continue
            r = run(item, pool, detections, out, args.realtime, not args.no_video)
            results.append(r)
            print(f"{r['nome']:22} cobertura {r['cobertura']:.0%}  1ª H {r['primeira_homografia_s']}  erro {r['erro_m']}", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    (out / "benchmark.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
