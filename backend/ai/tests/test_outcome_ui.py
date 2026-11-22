"""Tela do --outcome: passos tipo → resultado → frame do aro, e o desenho da tela."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from outcome_ui import (  # noqa: E402
    MSG_ADJUST,
    MSG_BEFORE_RELEASE,
    MSG_NEED_TYPE,
    OutcomeChoice,
    OutcomeUI,
    OutcomeView,
    Save,
)
from src.actions.shot_dataset import (  # noqa: E402
    NO_RIM_FRAME,
    OUTCOME_MAKE,
    OUTCOME_MISS,
    OUTCOME_UNSURE,
    SHOT_TYPE_DUNK,
    SHOT_TYPE_LAYUP,
    Clip,
)

RELEASE = 100


def test_type_then_make_on_rim_frame_saves():
    c = OutcomeChoice()
    assert c.press("2", 100, RELEASE, False) is None and c.shot_type == SHOT_TYPE_LAYUP
    assert c.press("m", 100, RELEASE, False) is None and c.marking == OUTCOME_MAKE
    assert c.press("right", 112, RELEASE, False) is None
    assert c.press("m", 112, RELEASE, False) == Save(OUTCOME_MAKE, 112, SHOT_TYPE_LAYUP)


def test_confirm_without_stepping_or_before_release_warns():
    c = OutcomeChoice(shot_type=SHOT_TYPE_LAYUP)
    c.press("e", 100, RELEASE, False)
    assert c.press("e", 100, RELEASE, False) is None and c.warn == MSG_ADJUST
    c.press("left", 95, RELEASE, False)
    assert c.press("e", 95, RELEASE, False) is None and c.warn == MSG_BEFORE_RELEASE


def test_result_before_type_waits_and_type_completes_it():
    c = OutcomeChoice()
    c.press("e", 100, RELEASE, False)
    c.press("right", 120, RELEASE, False)
    assert c.press("e", 120, RELEASE, False) is None and c.warn == MSG_NEED_TYPE
    assert c.press("3", 120, RELEASE, False) == Save(OUTCOME_MISS, 120, SHOT_TYPE_DUNK)


def test_no_rim_and_unsure_have_no_rim_frame():
    c = OutcomeChoice(shot_type=SHOT_TYPE_LAYUP)
    c.press("e", 100, RELEASE, False)
    assert c.press("n", 100, RELEASE, False) == Save(OUTCOME_MISS, NO_RIM_FRAME, SHOT_TYPE_LAYUP)
    assert OutcomeChoice(shot_type=SHOT_TYPE_LAYUP).press("u", 100, RELEASE, False) == \
        Save(OUTCOME_UNSURE, NO_RIM_FRAME, SHOT_TYPE_LAYUP)


def test_same_type_key_clears_and_esc_cancels_marking():
    c = OutcomeChoice()
    c.press("2", 100, RELEASE, False)
    c.press("2", 100, RELEASE, False)
    assert c.shot_type == ""
    c.press("m", 100, RELEASE, False)
    c.press("esc", 100, RELEASE, False)
    assert c.marking == ""


def test_type_review_saves_type_only_and_ignores_result_keys():
    c = OutcomeChoice()
    assert c.press("m", 100, RELEASE, True) is None and c.marking == ""
    assert c.press("1", 100, RELEASE, True) == Save(None, NO_RIM_FRAME, "jump_shot")


class _Target:
    """Só o que a tela usa de ClipTarget."""

    def __init__(self, n):
        self.present = np.array([i % 3 != 0 for i in range(n)])

    def box(self, i):
        return np.array([200.0, 150.0, 260.0, 300.0]) if self.present[i] else None

    def keypoints(self, i):
        return np.full((17, 3), np.nan)


def test_render_draws_full_screen_and_clickable_buttons():
    n = 40
    clip = Clip("G", 7, 109, 79, 139, "rule", label="shot")
    ui = OutcomeUI(width=1400, rim_zoom=lambda frame, size: np.zeros((size, size, 3), np.uint8))
    frame = np.zeros((720, 1280, 3), np.uint8)
    for marking in ("", OUTCOME_MAKE):
        view = OutcomeView(0, 5, clip, 3, list(range(100, 100 + n)), False, 1.0,
                           OutcomeChoice(marking=marking), False, ["G:8:110"], "")
        image = ui.render(frame, _Target(n), view)
        assert image.shape[1] == 1400 and image.dtype == np.uint8
    assert set(ui.buttons) == {"1", "2", "3", "l", "m", "e", "u", "n"}
    x1, y1, x2, y2 = ui.buttons["2"]
    assert ui.button_at((x1 + x2) // 2, (y1 + y2) // 2) == "2"
