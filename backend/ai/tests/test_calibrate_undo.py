"""Tecla 'z' da calibração: no modo aro ('a') desfaz só o clique do aro, nunca o da quadra."""

import cv2
import numpy as np

from court_homography.court_model import HalfCourtModel
from scripts.calibrate_3x3_court import TOP_BAR, Calibrator


def make_calibrator():
    return Calibrator(np.zeros((360, 640, 3), dtype=np.uint8), HalfCourtModel("half"))


def click(calib, x, y):
    calib.on_mouse(cv2.EVENT_LBUTTONDOWN, x, y + TOP_BAR, None, None)


def test_undo_in_rim_mode_removes_only_the_rim_click():
    calib = make_calibrator()
    click(calib, 100, 100)  # ponto da quadra
    court_points = dict(calib.obs.points)

    calib.rim_clicks = []
    click(calib, 300, 50)  # borda do aro, no lugar errado
    calib.undo()

    assert calib.rim_clicks == []
    assert calib.obs.points == court_points


def test_undo_in_rim_mode_without_clicks_leaves_rim_mode():
    calib = make_calibrator()
    click(calib, 100, 100)
    court_points = dict(calib.obs.points)

    calib.rim_clicks = []
    calib.undo()

    assert calib.rim_clicks is None
    assert calib.obs.points == court_points


def test_undo_outside_rim_mode_removes_last_court_click():
    calib = make_calibrator()
    click(calib, 100, 100)
    calib.undo()

    assert calib.obs.points == {}
