import numpy as np

from scripts.annotation_ui import box_at


def test_box_at_finds_box_under_point():
    boxes = np.array([[0, 0, 10, 10], [20, 0, 30, 10]])
    assert box_at(boxes, 25, 5) == 1
    assert box_at(boxes, 15, 5) is None


def test_box_at_prefers_smallest_overlapping_box():
    boxes = np.array([[0, 0, 100, 100], [40, 40, 60, 60]])
    assert box_at(boxes, 50, 50) == 1
    assert box_at(boxes, 10, 10) == 0


def test_box_at_empty():
    assert box_at(np.zeros((0, 4)), 1, 1) is None
