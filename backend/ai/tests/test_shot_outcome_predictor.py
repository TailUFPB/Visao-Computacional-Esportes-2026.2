"""Acerto/erro no pipeline (src/actions/shot_outcome.py) com vídeo sintético, detector e modelo falsos.

Modos de falha cobertos: janela no lugar errado (offset), aro não reescalado
quando o vídeo é maior que o 360p do treino, checagem da bola que não tira o
evento sem bola, e result que não chega ao results.json.
"""

import json

import cv2
import numpy as np
import pytest

from src.actions.shot_dataset.outcome import OUTCOME_FEATURE_NAMES
from src.actions.shot_dataset.rims import RimPosition
from src.actions.shot_outcome import (
    OUTCOME_FRAME_HEIGHT,
    OutcomeParams,
    ShotOutcomePredictor,
    create_shot_outcome_predictor,
)
from src.detectors.players.classes import BALL

FPS = 30
N_FRAMES = 200
SIZE = (1280, 720)
RIM_720P = RimPosition(900.0, 200.0, 40.0, "manual")


@pytest.fixture(scope="module")
def video(tmp_path_factory):
    path = tmp_path_factory.mktemp("video") / "jogo.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, SIZE)
    for i in range(N_FRAMES):
        frame = np.zeros((SIZE[1], SIZE[0], 3), np.uint8)
        frame[:80, :80] = i   # marca o frame no brilho do canto (N_FRAMES < 256; o codec desloca uns níveis)
        writer.write(frame)
    writer.release()
    return path


def corner_brightness(path):
    """Brilho do canto de cada frame, lido em sequência: a referência para conferir o seek."""
    cap, values = cv2.VideoCapture(str(path)), []
    while True:
        ok, frame = cap.read()
        if not ok:
            return values
        values.append(int(round(frame[:20, :20].mean())))


class FallingBall:
    """Bola que cai pelo aro: passa no centro dele `at_frame` frames depois do início da janela."""

    def __init__(self, at_frame: int):
        self.at_frame, self.calls, self.heights = at_frame, 0, set()

    def detect(self, image):
        self.heights.add(image.shape[0])
        scale = image.shape[0] / SIZE[1]
        width = RIM_720P.width * scale
        x = RIM_720P.x * scale
        y = RIM_720P.y * scale + (self.calls - self.at_frame) * 0.5 * width   # meia largura por frame
        self.calls += 1
        r = width / 4
        return [[x - r, y - r, x + r, y + r, 0.9, BALL]]


class NoBall:
    def __init__(self):
        self.frames = []

    def detect(self, image):
        self.frames.append(int(round(image[:20, :20].mean())))
        return []


class FixedModel:
    def __init__(self, p_make):
        self.p_make = p_make

    def predict_proba(self, x):
        assert x.shape == (1, len(OUTCOME_FEATURE_NAMES) + 2)
        return np.array([[1 - self.p_make, self.p_make]])


def predictor(detector, p_make=0.8, max_dist=2.4, offset=6):
    bundle = {"model": FixedModel(p_make), "threshold": 0.5,
              "features": OUTCOME_FEATURE_NAMES + ["net_peak", "flow_peak"]}
    return ShotOutcomePredictor(bundle, RIM_720P, OutcomeParams(offset, max_dist), detector=detector)


def test_window_starts_at_release_minus_pre_window(video):
    detector = NoBall()
    predictor(detector, max_dist=None, offset=6).apply(video, [(50, 7, 1.0, 2.0)], FPS)
    # release = 50 + 6; janela de 56 - 9 (0,3 s) até 56 + 90 (3 s)
    assert detector.frames == corner_brightness(video)[47:56 + 90 + 1]


def test_ball_through_rim_keeps_shot_and_uses_model(video):
    # evento no frame 50, release 56; a janela começa 9 frames antes (0,3 s), a bola chega ao aro 20 frames depois
    detector = FallingBall(at_frame=9 + 20)
    shots = [(50, 7, 1.0, 2.0)]
    kept, results = predictor(detector).apply(video, shots, FPS)
    assert kept == shots
    assert results == ["make"]
    assert detector.heights == {OUTCOME_FRAME_HEIGHT}   # vídeo 720p reduzido ao 360p do treino


def test_low_probability_is_miss(video):
    kept, results = predictor(FallingBall(at_frame=29), p_make=0.2).apply(video, [(50, 7, 1.0, 2.0)], FPS)
    assert results == ["miss"]


def test_ball_check_drops_event_without_ball(video):
    kept, results = predictor(NoBall()).apply(video, [(50, 7, 1.0, 2.0)], FPS)
    assert kept == [] and results == []


def test_without_ball_check_every_event_gets_a_result(video):
    kept, results = predictor(NoBall(), p_make=0.2, max_dist=None).apply(video, [(50, 7, 1.0, 2.0)], FPS)
    assert len(kept) == 1 and results == ["miss"]


def test_ball_far_from_rim_is_dropped(video):
    # passa a 20 frames de meia largura do centro: nunca chega perto do aro na janela
    kept, _ = predictor(FallingBall(at_frame=500)).apply(video, [(50, 7, 1.0, 2.0)], FPS)
    assert kept == []


def test_params_round_trip(tmp_path):
    OutcomeParams(6, 2.4, "models/shooting/shot_gbm.joblib").save(tmp_path / "p.json")
    assert OutcomeParams.load(tmp_path / "p.json") == OutcomeParams(6, 2.4, "models/shooting/shot_gbm.joblib")


def test_factory_explains_what_is_missing(tmp_path):
    calib = tmp_path / "calib.json"
    calib.write_text(json.dumps({"points": {}}))
    predictor_, why = create_shot_outcome_predictor(calib, tmp_path / "m.joblib", tmp_path / "p.json")
    assert predictor_ is None and "aro" in why

    calib.write_text(json.dumps({"rim": {"x": 1, "y": 2, "width": 3, "source": "manual"}}))
    predictor_, why = create_shot_outcome_predictor(calib, tmp_path / "m.joblib", tmp_path / "p.json")
    assert predictor_ is None and "m.joblib" in why
