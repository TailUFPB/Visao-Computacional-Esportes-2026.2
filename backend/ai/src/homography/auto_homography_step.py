"""Homografia automática no pipeline 3x3 (opcional: --auto-homography).

Roda DEPOIS do DetectionStep (usa pessoas e aro detectados no próprio frame) e
ANTES do CourtFilterStep. O trabalho pesado fica em outros processos; este
passo só lê a última homografia válida.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import time
from concurrent.futures import Executor, ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Optional

import cv2
import numpy as np
from court_homography import HalfCourtModel
from court_homography.auto import AutoHomographyEngine, Camera, EngineConfig, EngineOutput, SceneObservations, State
from court_homography.auto.camera import RIM_XYZ, camera_from_homography
from court_homography.auto.engine import job_check, job_search, set_progress
from court_homography.auto.evidence import to_work
from court_homography.auto.motion import KeyframeMemory
from court_homography.auto.quality import QualityReport, judge
from court_homography.auto.search import merge_results

from ..core.frame_data import FrameData
from ..core.pipeline_step import PipelineStep
from ..detectors.players.classes import REFEREE, RIM, TEAM_PLAYER_CLASS_IDS

PERSON_IDS = TEAM_PLAYER_CLASS_IDS | {REFEREE}


def make_executor(workers: int = 4, progress=None) -> ProcessPoolExecutor:
    """`progress`: fila (do contexto spawn) que recebe cada leva de candidatas, só para acompanhar a busca."""
    # spawn: o processo principal tem PyTorch carregado e fork quebraria no macOS
    return ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn"), initializer=_init_worker, initargs=(progress,))


def _init_worker(progress=None) -> None:
    cv2.setNumThreads(1)
    if progress is not None:
        set_progress(progress.put)


def observations(detections, frame_size) -> SceneObservations:
    return SceneObservations.from_detections(detections, frame_size, PERSON_IDS, RIM)


@dataclass
class HomographyInfo:
    """O que os passos seguintes (painel, estatísticas) sabem da homografia do frame."""
    state: str
    reason: str
    version: int
    segment: int
    score: Optional[float]
    margin: Optional[float]
    rim_error_m: Optional[float]
    age_s: float                    # tempo desde a última verificação boa
    region_m: Optional[np.ndarray]  # fora dela a posição é extrapolação
    camera: Optional[Camera]
    event: Optional[str]


class AutoHomographyStep(PipelineStep):
    def __init__(self, court: HalfCourtModel, executor: Optional[Executor] = None, config: Optional[EngineConfig] = None,
                 initial: Optional[Camera] = None, memory: Optional[KeyframeMemory] = None,
                 on_cut: Optional[Callable[[], None]] = None, log_path: Optional[str] = None,
                 clock: Optional[Callable[[FrameData], float]] = None):
        self.court, self.own_executor = court, executor is None
        self.executor = executor or make_executor()
        self.engine = AutoHomographyEngine(config, self.executor, initial, memory)
        self.template_points = court.template_points_px()
        self.on_cut, self.log_path = on_cut, log_path
        self.clock = clock or (lambda d: d.timestamp if d.timestamp is not None else d.frame_id / (d.fps or 30.0))
        self.H: Optional[np.ndarray] = None   # metros -> px táticos já aplicado; lido pelo PreTrackFilter
        self.output: Optional[EngineOutput] = None
        self.frames = self.emitted = 0
        self.first_t: Optional[float] = None
        self.first_h_s: Optional[float] = None
        self.latencies: list[float] = []

    def process(self, data: FrameData) -> FrameData:
        t = self.clock(data)
        self.first_t = t if self.first_t is None else self.first_t
        size = (data.image.shape[1], data.image.shape[0])
        started = time.perf_counter()
        epoch = self.engine.epoch
        out = self.engine.observe(data.image, observations(data.detections if data.raw_detections is None else data.raw_detections, size), t)
        self.latencies.append(time.perf_counter() - started)
        if self.engine.epoch != epoch and self.on_cut is not None:
            self.on_cut()
        self.output = out
        s = self.court.px_per_m
        self.H = None if out.homography is None else np.diag([s, s, 1.0]) @ out.homography
        data.homography_matrix, data.template_points = self.H, self.template_points
        data.homography_segment = out.segment
        q = out.quality
        data.homography_info = HomographyInfo(
            out.state.value, out.reason, out.version, out.segment, None if q is None else q.score,
            None if q is None or not np.isfinite(q.margin) else q.margin,
            None if q is None or not np.isfinite(q.rim_error_m) else q.rim_error_m,
            max(0.0, t - out.verified_at) if out.verified_at > -1e8 else float("inf"), out.region_m, out.camera, out.event)
        self.frames += 1
        if self.H is not None:
            self.emitted += 1
            if self.first_h_s is None:
                self.first_h_s = t - self.first_t
        return data

    def summary(self) -> dict:
        lat = np.array(self.latencies or [0.0]) * 1000
        return {"frames": self.frames, "frames_com_homografia": self.emitted,
                "cobertura": round(self.emitted / max(self.frames, 1), 4), "primeira_homografia_s": self.first_h_s,
                "versoes": self.engine.version, "segmentos": self.engine.segment,
                "latencia_ms": {"mediana": round(float(np.median(lat)), 1), "p95": round(float(np.percentile(lat, 95)), 1),
                                "max": round(float(lat.max()), 1)},
                "camera": None if self.engine.anchor is None else self.engine.anchor.describe(),
                "qualidade": None if self.engine.quality is None else self.engine.quality.to_dict(),
                "eventos": self.engine.events}

    def finish(self) -> None:
        if self.log_path:
            Path(self.log_path).parent.mkdir(parents=True, exist_ok=True)
            Path(self.log_path).write_text(json.dumps(self.summary(), ensure_ascii=False, indent=2), encoding="utf-8")
        self.close()

    def close(self) -> None:
        if self.own_executor and isinstance(self.executor, ProcessPoolExecutor):
            self.executor.shutdown(wait=False, cancel_futures=True)


# ---------------------------------------------------------------- arquivo: calibração antes de começar
@dataclass
class ProbeResult:
    camera: Optional[Camera]
    quality: Optional[QualityReport]
    static: bool                  # a mesma vista aparece em quase todas as amostras
    memory: KeyframeMemory
    samples: int = 0


def probe_frames(samples: list[tuple[np.ndarray, SceneObservations]], executor: Executor, rounds: int = 6) -> ProbeResult:
    """Calibra a partir de frames espalhados (arquivo) ou dos primeiros segundos (ao vivo).

    Agrupa as amostras da mesma vista, calibra pelo fundo mediano da maior e
    confirma nas outras. Só devolve câmera se a confirmação passar.
    """
    memory = KeyframeMemory()
    if not samples:
        return ProbeResult(None, None, False, memory)
    work = [(to_work(im), o) for im, o in samples]
    best_group: list[int] = []
    for ref in range(0, len(work), max(1, len(work) // 4)):
        m = KeyframeMemory()
        dummy = Camera(np.array([1000., 7.5, 20, 4, -1.5, .2, 0]), (work[ref][0].shape[1], work[ref][0].shape[0]))
        m.add(work[ref][0], work[ref][1].people, dummy, 0.0)
        group = [ref]
        for i, (im, o) in enumerate(work):
            if i == ref:
                continue
            found = m.match(im, o.people) if m.items else []
            if found and _max_shift(found[0][1], dummy.size) < 4:
                group.append(i)
        if len(group) > len(best_group):
            best_group = group
    static = len(best_group) >= 0.8 * len(work)
    use = best_group if len(best_group) >= 5 else best_group[:1]
    frames = [work[i][0] for i in use[:15]]
    people = np.vstack([work[i][1].people for i in use])
    rims = np.vstack([work[i][1].rims for i in use])
    if len(people) > 60:
        people = people[np.random.default_rng(0).choice(len(people), 60, replace=False)]
    obs = SceneObservations(people, rims[np.argsort(-rims[:, 3])[:4]] if len(rims) else rims)
    results = [f.result() for f in [executor.submit(job_search, frames, obs, s, 1.0) for s in range(rounds)]]
    merged = merge_results([r.search for r in results])
    if merged.camera is None:
        return ProbeResult(None, None, static, memory, len(work))
    quality = judge(next(r.quality for r in results if r.search.camera is merged.camera), merged.margin)
    if not quality.accepted:
        return ProbeResult(None, quality, static, memory, len(work))
    check = executor.submit(job_check, frames, obs, merged.camera, 0.4, 1).result()
    camera = check.camera if check.quality.accepted and check.quality.score >= quality.score else merged.camera
    memory.add(frames[0], work[use[0]][1].people, camera, quality.score)
    return ProbeResult(camera, quality, static, memory, len(work))


def _max_shift(M, size) -> float:
    c = np.float32([[0.2, 0.4], [0.8, 0.4], [0.8, 0.8], [0.2, 0.8]]) * np.float32(size)
    return float(np.linalg.norm(cv2.perspectiveTransform(c[None], M)[0] - c, axis=1).max())


def sample_video(video: str, detector, n: int = 16) -> list[tuple[np.ndarray, SceneObservations]]:
    cap, out = cv2.VideoCapture(video), []
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    for i in np.linspace(total * 0.05, total * 0.95, n).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, frame = cap.read()
        if ok:
            detections = detector.detect(frame)
            if getattr(detector, "raw_rim_confidence", None) is not None:
                detections = detector.last_raw
            out.append((frame, observations(detections, (frame.shape[1], frame.shape[0]))))
    cap.release()
    return out


class ViewHomography:
    """Homografia de um frame avulso, se ele mostra uma vista já calibrada (para separar os times)."""

    def __init__(self, memory: KeyframeMemory, court: HalfCourtModel):
        self.memory, self.court = memory, court

    def __call__(self, frame: np.ndarray, detections: Iterable = ()) -> Optional[np.ndarray]:
        size = (frame.shape[1], frame.shape[0])
        for _, M, camera in self.memory.match(to_work(frame), observations(detections, size).people)[:1]:
            try:
                cam, err = camera_from_homography(camera.image_to_court @ np.linalg.inv(M), camera.size, start=camera.params)
            except (ValueError, np.linalg.LinAlgError):
                return None
            if err < 25:
                return np.diag([self.court.px_per_m, self.court.px_per_m, 1.0]) @ cam.homography_for(size)
        return None


def write_auto_calibration(path: str, camera: Camera, frame_size: tuple[int, int], court_template: str,
                           quality: QualityReport, rims: np.ndarray) -> None:
    """JSON com o aro (para acerto/erro) e a câmera estimada. Não substitui a calibração manual."""
    uv, px_per_m = camera.rim()
    s = frame_size[0] / camera.size[0]
    width, source = 0.45 * px_per_m, "homografia automatica (previsto)"
    if len(rims):
        d = np.linalg.norm(rims[:, :2] - uv, axis=1)
        if d.min() < 0.5 * px_per_m:
            uv, width, source = rims[d.argmin(), :2], rims[d.argmin(), 2], "detector + homografia automatica"
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps({
        "source": "auto", "image_size": list(frame_size), "court_template": court_template,
        "camera": camera.describe(), "params": [float(v) for v in camera.params], "qualidade": quality.to_dict(),
        "homography_image_to_meters": camera.homography_for(frame_size).tolist(), "rim_xyz_m": RIM_XYZ.tolist(),
        "rim": {"x": float(uv[0] * s), "y": float(uv[1] * s), "width": float(width * s), "source": source},
    }, ensure_ascii=False, indent=2), encoding="utf-8")


__all__ = ["AutoHomographyStep", "HomographyInfo", "ProbeResult", "State", "ViewHomography", "make_executor",
           "observations", "probe_frames", "sample_video", "write_auto_calibration"]
