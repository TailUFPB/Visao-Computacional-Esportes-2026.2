import json
import time

import cv2
import numpy as np
import pytest
from court_homography import HalfCourtModel
from court_homography.auto import Camera, EngineConfig, EngineOutput, State
from court_homography.auto.engine import InlineExecutor
from court_homography.auto.motion import KeyframeMemory
from court_homography.auto.quality import QualityReport

from src.core import VideoProcessor
from src.core.frame_data import FrameData
from src.core.live_source import LiveSource, resolve_source
from src.detectors.players.classes import PLAYER, RIM
from src.detectors.players.pre_track_filter import PreTrackFilter
from src.homography.auto_homography_step import (AutoHomographyStep, ViewHomography, observations, probe_frames,
                                                 write_auto_calibration)
from src.homography.panel import HomographyPanelStep
from src.stats.player_heatmap_stats import PlayerHeatmapTracker
from src.stats.stats_step import StatsStep

SIZE = (1280, 720)
CAM = Camera(np.array([950., 16.0, -2.0, 3.4, np.radians(131), np.radians(10), 0.0]), SIZE)


class FakeEngine:
    def __init__(self, outputs):
        self.outputs, self.epoch, self.i = outputs, 0, 0
        self.version, self.segment, self.anchor, self.quality, self.events = 1, 1, CAM, None, []

    def observe(self, image, obs, t):
        out, cut = self.outputs[self.i]
        self.i += 1
        self.epoch += cut
        return out


def output(valid=True, segment=1, state=State.LOCKED):
    return EngineOutput(state, CAM.homography_for(SIZE) if valid else None, 1, segment, 0.0, 0.0, "teste",
                        QualityReport(True, "ok", 0.8, 0.3), CAM if valid else None, np.zeros((0, 2)))


def make_step(outputs, **kw):
    step = AutoHomographyStep(HalfCourtModel("fiba"), InlineExecutor(), EngineConfig(), **kw)
    step.engine = FakeEngine(outputs)
    return step


def frame(i=0):
    return FrameData(frame_id=i, image=np.zeros((720, 1280, 3), np.uint8), fps=30.0)


def test_step_publishes_homography_in_tactical_pixels():
    d = make_step([(output(), 0)]).process(frame())
    uv = CAM.project([[5.05, 5.8, 0]])[0]
    q = d.homography_matrix @ np.r_[uv, 1]
    assert np.allclose(q[:2] / q[2], np.array([5.05, 5.8]) * HalfCourtModel("fiba").px_per_m, atol=1e-6)
    assert d.homography_info.state == "TRAVADA" and d.homography_segment == 1


def test_step_emits_nothing_and_warns_tracker_on_cut(tmp_path):
    cuts = []
    step = make_step([(output(), 0), (output(False, state=State.SUSPECT), 1)], on_cut=lambda: cuts.append(1),
                     log_path=str(tmp_path / "log.json"))
    step.process(frame(0))
    d = step.process(frame(1))
    assert d.homography_matrix is None and step.H is None and cuts == [1]
    step.finish()
    log = json.loads((tmp_path / "log.json").read_text())
    assert log["frames_com_homografia"] == 1 and log["cobertura"] == 0.5


def test_step_prefers_raw_detections():
    seen = []
    step = make_step([(output(), 0)])
    original = step.engine.observe
    step.engine.observe = lambda im, obs, t: (seen.append(obs), original(im, obs, t))[1]
    d = frame()
    d.raw_detections = [[0, 0, 50, 10, .4, RIM]]
    step.process(d)
    assert len(seen[0].rims) == 1


def test_weak_people_and_rims_are_dropped():
    o = observations([[0, 0, 20, 60, .9, PLAYER], [0, 0, 20, 60, .3, PLAYER], [0, 0, 20, 9, .2, RIM]], SIZE)
    assert len(o.people) == 1 and len(o.rims) == 0


# ------------------------------------------------------------------ consumidores
def test_pre_track_filter_follows_changing_homography():
    current = {"H": np.eye(3)}
    f = PreTrackFilter(np.array([[0, 0], [100, 0], [100, 100], [0, 100]]), lambda: current["H"])
    boxes, conf, cls = np.array([[190., 0, 210, 50]]), np.array([.9]), np.array([PLAYER])
    assert not f(boxes, conf, cls)[0]
    current["H"] = np.diag([.25, 1, 1.])
    assert f(boxes, conf, cls)[0]
    current["H"] = None  # sem homografia ninguém é descartado pela posição
    assert f(boxes, conf, cls)[0]


def walk(tracker_step, positions):
    for i, (H, segment, x) in enumerate(positions):
        d = FrameData(frame_id=i, image=np.zeros((10, 10, 3), np.uint8), fps=30.0)
        d.detections = [[x - 5, 0, x + 5, 50, .9, PLAYER, 1]]
        d.team_ids, d.homography_matrix, d.homography_segment = [0], H, segment
        d.template_points = {0: (0, 0), 1: (300, 220)}
        tracker_step.process(d)


def stats_step(tmp_path):
    return StatsStep(tracker=PlayerHeatmapTracker(), output_dir=str(tmp_path), pixels_per_meter=20.0)


def test_stats_do_not_bridge_gap_or_new_segment(tmp_path):
    step = stats_step(tmp_path)
    broken = []
    original = step.tracker.break_continuity
    step.tracker.break_continuity = lambda: (broken.append(1), original())[1]
    H = np.eye(3)
    walk(step, [(H, 1, 50), (H, 1, 52), (None, 1, 60), (H, 1, 200), (H, 2, 100), (H, 2, 101)])
    # início, buraco, volta do buraco e troca de segmento
    assert len(broken) == 4
    assert step.tracker._last_frame[1] == 5


def test_homography_of_4k_frame_is_valid():
    H = np.diag([20., 20, 1]) @ CAM.homography_for((3840, 2160))
    assert PlayerHeatmapTracker()._is_valid_homography(H)
    assert not PlayerHeatmapTracker()._is_valid_homography(np.zeros((3, 3)))


# -------------------------------------------------------------------- calibração inicial
def test_probe_without_court_returns_no_camera():
    blank = np.full((720, 1280, 3), 90, np.uint8)
    probe = probe_frames([(blank, observations([], SIZE))] * 3, InlineExecutor(), rounds=1)
    assert probe.camera is None
    assert probe_frames([], InlineExecutor()).camera is None


def test_view_homography_is_none_for_unknown_view():
    rng = np.random.default_rng(0)
    view = cv2.resize(rng.integers(0, 255, (45, 80, 3), dtype=np.uint8), SIZE, interpolation=cv2.INTER_NEAREST)
    other = cv2.resize(rng.integers(0, 255, (45, 80, 3), dtype=np.uint8), SIZE, interpolation=cv2.INTER_NEAREST)
    memory = KeyframeMemory()
    memory.add(view, (), CAM, 1.0)
    known = ViewHomography(memory, HalfCourtModel("fiba"))
    assert known(view) is not None and known(other) is None


def test_auto_calibration_json_prefers_detected_rim(tmp_path):
    path, (uv, px) = tmp_path / "a.json", CAM.rim()
    q = QualityReport(True, "ok", .8, .3)
    write_auto_calibration(str(path), CAM, (2560, 1440), "fiba", q, np.array([[uv[0] + 3, uv[1], 20, .9]]))
    rim = json.loads(path.read_text())["rim"]
    assert abs(rim["x"] - 2 * (uv[0] + 3)) < 1e-6 and rim["source"].startswith("detector")
    write_auto_calibration(str(path), CAM, (1280, 720), "fiba", q, np.zeros((0, 4)))
    assert abs(json.loads(path.read_text())["rim"]["x"] - uv[0]) < 1e-6


# ------------------------------------------------------------------------- painel
@pytest.mark.parametrize("size", [(1280, 720), (640, 360), (1920, 1080), (200, 80)])
def test_panel_draws_in_any_size(size):
    d = make_step([(output(), 0)]).process(frame())
    d.image = np.zeros((size[1], size[0], 3), np.uint8)
    HomographyPanelStep().process(d)
    assert d.image.any()


def test_panel_hides_lines_without_homography():
    step, panel = make_step([(output(False, state=State.UNAVAILABLE), 0)]), HomographyPanelStep()
    d = panel.process(step.process(frame()))
    assert not d.image[200:].any()
    untouched = panel.process(frame())
    assert not untouched.image.any()


# ------------------------------------------------------------------------- ao vivo
@pytest.fixture
def clip(tmp_path):
    path = str(tmp_path / "v.mp4")
    out = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 30, (160, 90))
    for i in range(45):
        out.write(np.full((90, 160, 3), i * 5, np.uint8))
    out.release()
    return path


def test_live_source_drops_old_frames(clip):
    src = LiveSource(clip).start()
    ids = []
    while (f := src.read()) is not None:
        ids.append(f.frame_id)
        time.sleep(0.15)  # processamento mais lento que o vídeo
    src.close()
    assert ids == sorted(ids) and len(ids) < 25 and src.dropped > 10


def test_run_live_reports_timing(clip, tmp_path):
    class Slow:
        def process(self, data):
            time.sleep(0.05)
            return data
    timing = VideoProcessor([Slow()]).run_live(LiveSource(clip).start(), output_path=str(tmp_path / "o.mp4"))
    assert timing["frames_processados"] > 5 and timing["latencia_p95_s"] < 1.0
    assert cv2.VideoCapture(str(tmp_path / "o.mp4")).get(cv2.CAP_PROP_FRAME_COUNT) > 10


def test_source_kinds(tmp_path):
    assert resolve_source("0") == 0
    assert resolve_source("https://x/y.m3u8?a=1") == "https://x/y.m3u8?a=1"
    with pytest.raises(ValueError):
        LiveSource(str(tmp_path / "nada.mp4"))
