"""Aro por trecho de câmera: cortes no vídeo, RimTimeline e o que a anotação pede para conferir."""

import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from annotate_shot_outcomes import _rim_base, take_confirmed  # noqa: E402
from src.actions.shot_dataset import RimPosition, RimTimeline, load_rims, save_rims  # noqa: E402
from src.actions.shot_dataset.camera_cuts import find_camera_cuts, take_bounds  # noqa: E402
from src.actions.shot_dataset.rims import SOURCE_INHERITED  # noqa: E402

WIDE = RimPosition(1006.0, 251.0, 30.0, "manual")
CLOSE = RimPosition(1190.0, 200.0, 45.0, "manual")


def test_timeline_picks_rim_of_each_take():
    timeline = RimTimeline(((0, CLOSE), (540, WIDE)))
    assert timeline.at(0) == CLOSE and timeline.at(539) == CLOSE
    assert timeline.at(540) == WIDE and timeline.at(10_000) == WIDE


def test_with_take_changes_only_that_take_and_keeps_the_rest_unconfirmed():
    timeline = RimTimeline.single(WIDE).with_take(0, 540, CLOSE)
    assert timeline.at(100) == CLOSE
    after = timeline.at(600)
    assert (after.x, after.y, after.source) == (WIDE.x, WIDE.y, SOURCE_INHERITED)
    # confirmar o trecho do meio não mexe no primeiro nem no último
    timeline = timeline.with_take(540, 1080, WIDE)
    assert timeline.at(100) == CLOSE and timeline.at(700) == WIDE
    assert timeline.at(2000).source == SOURCE_INHERITED


def test_old_single_rim_round_trips_as_plain_object(tmp_path):
    path = tmp_path / "rims.json"
    save_rims(path, {"G": RimTimeline.single(WIDE)})
    assert json.loads(path.read_text())["G"]["x"] == WIDE.x
    assert load_rims(path)["G"] == RimTimeline.single(WIDE)


def test_takes_round_trip_as_list(tmp_path):
    path = tmp_path / "rims.json"
    rims = {"G": RimTimeline.single(WIDE).with_take(0, 540, CLOSE)}
    save_rims(path, rims)
    assert [e["from_frame"] for e in json.loads(path.read_text())["G"]] == [0, 540]
    assert load_rims(path) == rims


def test_take_bounds():
    assert take_bounds([540, 1080], 79) == (0, 540)
    assert take_bounds([540, 1080], 540) == (540, 1080)
    assert take_bounds([540, 1080], 5000) == (1080, None)
    assert take_bounds([], 5000) == (0, None)


def test_take_confirmed():
    assert not take_confirmed(None, 0, has_cuts=False)
    assert take_confirmed(RimTimeline.single(WIDE), 0, has_cuts=False)
    # aro antigo, de um ponto só: com troca de câmera, não se sabe em que trecho foi marcado
    assert not take_confirmed(RimTimeline.single(WIDE), 0, has_cuts=True)
    timeline = RimTimeline.single(WIDE).with_take(0, 540, CLOSE)
    assert take_confirmed(timeline, 0, has_cuts=True)
    assert not take_confirmed(timeline, 540, has_cuts=True)


def test_find_camera_cuts_on_synthetic_video(tmp_path):
    path = tmp_path / "v.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (320, 180))
    rng = np.random.default_rng(0)
    scene_a = rng.integers(0, 255, (180, 320, 3), dtype=np.uint8)
    scene_b = rng.integers(0, 255, (180, 320, 3), dtype=np.uint8)
    for i in range(40):
        frame = (scene_a if i < 25 else scene_b).copy()
        cv2.circle(frame, (20 + 5 * i, 150), 8, (255, 255, 255), -1)   # "jogador" se mexendo embaixo
        writer.write(frame)
    writer.release()
    assert find_camera_cuts(path) == [25]


def test_confirming_another_take_does_not_confirm_the_old_single_rim():
    # aro antigo marcado sem saber o trecho; o anotador confirma só o trecho 540-1080
    timeline = _rim_base(RimTimeline.single(WIDE), WIDE, has_cuts=True).with_take(540, 1080, WIDE)
    assert not take_confirmed(timeline, 0, has_cuts=True)
    assert take_confirmed(timeline, 540, has_cuts=True)
    assert timeline.at(0).x == WIDE.x      # continua sendo o melhor palpite
