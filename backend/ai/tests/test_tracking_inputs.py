import numpy as np

from src.core.frame_data import FrameData
from src.detectors.players.classes import BALL, PLAYER, PLAYER_IN_POSSESSION, REFEREE
from src.detectors.players.pre_track_filter import PreTrackFilter
from src.detectors.players.segment_reset_step import SegmentResetStep

# Quadra tática de 100 x 100 px; a homografia identidade deixa pixel = posição na quadra
COURT = np.array([[0, 0], [100, 0], [100, 100], [0, 100]], dtype=np.float32)


def keep(boxes, confidences, class_ids, **kwargs):
    f = PreTrackFilter(play_area_px=COURT, homography=np.eye(3), **kwargs)
    return f(np.array(boxes, dtype=np.float32), np.array(confidences, dtype=np.float32), np.array(class_ids)).tolist()


def test_person_with_feet_outside_the_court_is_dropped_before_tracking():
    # pé = centro da base da caixa: (50, 90) dentro, (50, 150) fora
    assert keep([[40, 10, 60, 90], [40, 70, 60, 150]], [0.9, 0.9], [PLAYER, PLAYER]) == [True, False]


def test_duplicate_boxes_of_the_same_person_keep_only_the_most_confident():
    boxes = [[40, 10, 60, 90], [40, 11, 60, 90], [10, 10, 30, 90]]
    assert keep(boxes, [0.6, 0.9, 0.8], [PLAYER, PLAYER_IN_POSSESSION, REFEREE]) == [False, True, True]


def test_duplicate_labelled_referee_wins_over_a_more_confident_player_label():
    boxes = [[40, 10, 60, 90], [40, 11, 60, 90]]
    assert keep(boxes, [0.9, 0.6], [PLAYER, REFEREE]) == [False, True]


def test_ball_is_kept_even_outside_the_court_and_on_top_of_a_player():
    boxes = [[40, 10, 60, 90], [40, 10, 60, 90], [200, 200, 210, 210]]
    assert keep(boxes, [0.9, 0.5, 0.5], [PLAYER, BALL, BALL]) == [True, True, True]


class FakeDetector:
    def __init__(self):
        self.resets = 0

    def start_new_segment(self):
        self.resets += 1


def test_tracker_restarts_only_on_frames_that_begin_a_segment():
    detector = FakeDetector()
    step = SegmentResetStep(detector, segment_starts=[0, 30, 75])

    seen = []
    for frame_id in (0, 1, 29, 30, 31, 75):
        step.process(FrameData(frame_id=frame_id, image=np.zeros((2, 2, 3), np.uint8)))
        seen.append(detector.resets)

    # O frame 0 não conta: o rastreador já começa vazio
    assert seen == [0, 0, 0, 1, 1, 2]
