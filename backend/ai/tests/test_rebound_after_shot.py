"""--outcome: arremesso seguido de rebote já abre marcando "errou"."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from outcome_ui import OutcomeChoice, Save  # noqa: E402
from src.actions.shot_dataset import (  # noqa: E402
    LABEL_NO_SHOT, LABEL_REBOUND, LABEL_SHOT, OUTCOME_MAKE, OUTCOME_MISS, SHOT_TYPE_JUMP_SHOT, Clip,
)
from src.actions.shot_dataset.rebound import rebound_after_shot  # noqa: E402

FPS = 30.0


def _clip(track_id, frame, label, **kw):
    return Clip(game_id="G", track_id=track_id, center_frame=frame, start_frame=frame - 30,
                end_frame=frame + 30, source="manual", label=label, **kw)


def test_rebound_within_window_belongs_to_shot():
    shot, rebound = _clip(1, 100, LABEL_SHOT), _clip(2, 160, LABEL_REBOUND)
    assert rebound_after_shot([shot, rebound], shot, FPS) is rebound


def test_rebound_after_a_later_shot_belongs_to_the_later_one():
    first, second = _clip(1, 100, LABEL_SHOT), _clip(3, 150, LABEL_SHOT)
    rebound = _clip(2, 200, LABEL_REBOUND)
    clips = [first, second, rebound]
    assert rebound_after_shot(clips, first, FPS) is None
    assert rebound_after_shot(clips, second, FPS) is rebound


def test_no_rebound_far_away_or_no_shot_label():
    shot = _clip(1, 100, LABEL_SHOT)
    far = _clip(2, 100 + int(6 * FPS), LABEL_REBOUND)
    other = _clip(2, 150, LABEL_NO_SHOT)
    assert rebound_after_shot([shot, far, other], shot, FPS) is None


def test_premarked_miss_needs_only_the_rim_frame():
    c = OutcomeChoice(shot_type=SHOT_TYPE_JUMP_SHOT, marking=OUTCOME_MISS)
    assert c.press("right", 130, 100, False) is None
    assert c.press("e", 130, 100, False) == Save(OUTCOME_MISS, 130, SHOT_TYPE_JUMP_SHOT)


def test_esc_undoes_premarked_miss():
    c = OutcomeChoice(shot_type=SHOT_TYPE_JUMP_SHOT, marking=OUTCOME_MISS)
    c.press("esc", 100, 100, False)
    assert c.marking == ""
    c.press("m", 100, 100, False)
    assert c.marking == OUTCOME_MAKE
