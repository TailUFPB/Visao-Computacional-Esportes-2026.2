"""Teste do pé na quadra (feet_inside_court), usado pelo CourtFilterStep e pelo measure_court_filter.py."""

import numpy as np

from src.core.court_filter_step import CourtFilterStep, feet_inside_court

AREA = np.array([[0, 0], [100, 0], [100, 50], [0, 50]], dtype=np.float32)   # retângulo em "pixels táticos"
IDENTITY = np.eye(3)


def test_foot_point_decides_not_the_box_center():
    boxes = np.array([
        [40, -80, 60, 20],     # cabeça fora, pé (50, 20) dentro: fica
        [40, 10, 60, 70],      # pé (50, 70) abaixo da área: sai
        [-30, 0, -10, 30],     # pé à esquerda: sai
        [90, 0, 110, 50],      # pé (100, 50) na borda: conta como dentro
    ], dtype=np.float32)
    assert feet_inside_court(boxes, IDENTITY, AREA).tolist() == [True, False, False, True]


def test_homography_is_applied():
    shift = np.array([[1, 0, 200], [0, 1, 0], [0, 0, 1]], dtype=np.float64)   # leva x para x + 200
    box = np.array([[-160, 0, -140, 20]], dtype=np.float32)                    # pé (-150, 20) vira (50, 20)
    assert feet_inside_court(box, shift, AREA).tolist() == [True]
    assert feet_inside_court(box, IDENTITY, AREA).tolist() == [False]
    assert feet_inside_court(np.zeros((0, 4)), IDENTITY, AREA).shape == (0,)


def test_step_keeps_ball_and_drops_people_outside():
    from src.core.frame_data import FrameData

    step = CourtFilterStep(AREA, person_class_ids={1})
    inside_player = [40, 0, 60, 20, 0.9, 1]
    outside_player = [40, 10, 60, 70, 0.9, 1]
    ball_outside = [40, 10, 60, 70, 0.9, 2]
    data = FrameData.__new__(FrameData)
    data.homography_matrix, data.detections = IDENTITY, [inside_player, outside_player, ball_outside]
    assert step.process(data).detections == [inside_player, ball_outside]
    assert step._is_inside(np.array([50, 20], dtype=np.float32), IDENTITY)
