import numpy as np

from src.actions.shot_dataset import (
    LABEL_SHOT,
    OUTCOME_MAKE,
    OUTCOME_MISS,
    OUTCOME_UNSURE,
    BallDetections,
    Clip,
    RimPosition,
    frames_to_cover,
    shot_window,
)
from src.actions.shot_dataset.outcome import (
    OUTCOME_FEATURE_NAMES,
    TrajectoryRule,
    ball_in_basket_rule,
    ball_track,
    classification_report,
    outcome_clips,
    outcome_features,
    passes_through,
)
from src.detectors.players.classes import BALL, BALL_IN_BASKET

RIM = RimPosition(480.0, 92.0, 20.0, "manual")
HEIGHT, FPS, RELEASE = 360, 30.0, 300
W = HEIGHT / 18                     # largura do aro em px na escala fixa


def shot(outcome=OUTCOME_MAKE, track_id=1, center=RELEASE, game_id="G") -> Clip:
    return Clip(game_id, track_id, center, center - 30, center + 30, "rule", label=LABEL_SHOT, outcome=outcome)


def cache_with(path_points, cls=BALL, conf=0.6) -> BallDetections:
    """Bola nos pontos (frame, dx, dy) em larguras de aro."""
    cache = BallDetections.empty("G", 0.05, "w.pth")
    dets = []
    for frame, dx, dy in path_points:
        x, y = RIM.x + dx * W, RIM.y + dy * W
        dets.append([x - 4, y - 4, x + 4, y + 4, conf, cls, frame])
    cache.extend(range(RELEASE - 9, RELEASE + 91), dets)
    return cache


def test_trajectory_through_the_rim_is_a_make():
    # sobe, passa acima do aro e cai por dentro dele
    points = [(RELEASE + 25, -0.3, -2.0), (RELEASE + 30, 0.0, -0.8), (RELEASE + 33, 0.1, 0.8), (RELEASE + 36, 0.0, 1.6)]
    track = ball_track(shot(), cache_with(points), RIM, HEIGHT, FPS)
    assert passes_through(track, TrajectoryRule())


def test_ball_bouncing_off_to_the_side_is_a_miss():
    points = [(RELEASE + 25, -0.3, -2.0), (RELEASE + 30, 0.2, -0.6), (RELEASE + 33, 1.8, -1.0), (RELEASE + 40, 2.5, 1.0)]
    track = ball_track(shot(), cache_with(points), RIM, HEIGHT, FPS)
    assert not passes_through(track, TrajectoryRule())


def test_detections_before_release_do_not_count():
    points = [(RELEASE - 8, 0.0, -1.0), (RELEASE - 5, 0.0, 1.0)]
    track = ball_track(shot(), cache_with(points), RIM, HEIGHT, FPS)
    assert not passes_through(track, TrajectoryRule())


def test_ball_in_basket_rule_uses_threshold_and_rim_distance():
    near = ball_track(shot(), cache_with([(RELEASE + 30, 0.0, 0.5)], BALL_IN_BASKET, 0.15), RIM, HEIGHT, FPS)
    far = ball_track(shot(), cache_with([(RELEASE + 30, 6.0, 0.5)], BALL_IN_BASKET, 0.9), RIM, HEIGHT, FPS)
    assert ball_in_basket_rule(near, 0.1) and not ball_in_basket_rule(near, 0.2)
    assert not ball_in_basket_rule(far, 0.1)


def test_features_have_fixed_length_with_and_without_ball():
    empty = ball_track(shot(), BallDetections.empty("G", 0.05, "w"), RIM, HEIGHT, FPS)
    full = ball_track(shot(), cache_with([(RELEASE + 30, 0.0, -0.5), (RELEASE + 33, 0.0, 0.8)]), RIM, HEIGHT, FPS)
    for track in (empty, full):
        f = outcome_features(track)
        assert f.shape == (len(OUTCOME_FEATURE_NAMES),) and np.isfinite(f).all()
    assert outcome_features(full)[OUTCOME_FEATURE_NAMES.index("passes_through")] == 1.0


def test_window_and_frames_to_cover():
    window = shot_window(shot(), FPS)
    assert window.start == RELEASE - 9 and window.stop - 1 == RELEASE + 90
    clips = [shot(), shot(track_id=2, center=RELEASE + 10), Clip("G", 3, 900, 870, 930, "rule")]
    assert frames_to_cover(clips, "G", FPS) == set(range(RELEASE - 9, RELEASE + 101))


def test_outcome_clips_drop_unsure_and_twins():
    clips = [shot(), shot(track_id=2, center=RELEASE + 3), shot(OUTCOME_UNSURE, 3, 900), shot(OUTCOME_MISS, 4, 1500),
             shot(OUTCOME_MISS, 5, 2000, game_id="H")]
    assert [c.clip_id for c in outcome_clips(clips, ["G"])] == ["G:1:300", "G:4:1500"]


def test_classification_report():
    r = classification_report(np.array([1, 1, 0, 0, 0]), np.array([1, 0, 1, 0, 0]))
    assert r["confusion"] == [[2, 1], [1, 1]] and r["accuracy"] == 0.6 and r["f1_make"] == 0.5


def test_static_false_ball_under_the_rim_is_ignored():
    # "bola" parada logo abaixo do aro (a rede) em toda a janela: não é a bola passando
    static = [(f, 0.0, 0.5) for f in range(RELEASE, RELEASE + 60)]
    track = ball_track(shot(), cache_with(static, conf=0.3), RIM, HEIGHT, FPS)
    assert not track.has_ball.any()
    assert not passes_through(track, TrajectoryRule(min_conf=0.05))


def test_detect_frames_covers_only_missing_frames(tmp_path):
    import cv2
    from src.actions.shot_dataset.ball import detect_frames

    video = tmp_path / "v.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (64, 48))
    for _ in range(20):
        writer.write(np.zeros((48, 64, 3), np.uint8))
    writer.release()

    class FakeDetector:
        calls = 0

        def detect(self, image):
            FakeDetector.calls += 1
            return [[10.0, 10.0, 14.0, 14.0, 0.3, BALL]]

    cache = BallDetections.empty("G", 0.05, "w")
    assert detect_frames(FakeDetector(), video, [2, 3, 4, 10, 25], cache) == 4      # 25 passa do fim
    assert sorted(cache.covered_frames.tolist()) == [2, 3, 4, 10]
    assert sorted(cache.frame_ids.tolist()) == [2, 3, 4, 10]
    assert detect_frames(FakeDetector(), video, [3, 4, 5], cache) == 1              # só o 5 é novo
    assert FakeDetector.calls == 5
