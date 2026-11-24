import numpy as np
import pytest

from src.actions import (
    PoseFeatureExtractor,
    RuleBasedShootingClassifier,
    ShootingDetectionStep,
    ShootingStateManager,
    WindowFeatureBuilder,
)
from src.actions.shot_dataset import (
    LABEL_NO_SHOT,
    LABEL_SHOT,
    LABEL_UNSURE,
    OUTCOME_MAKE,
    OUTCOME_MISS,
    SHOT_TYPE_FREE_THROW,
    CachedPoseEstimator,
    Clip,
    GameSplit,
    GameTracks,
    MiningConfig,
    ShotEvent,
    TrackRecorderStep,
    detect_events,
    extend_game_split,
    load_clips,
    make_game_split,
    match_events,
    merge_new_clips,
    mine_candidates,
    replay_game,
    save_clips,
    update_clips,
)
from src.core.frame_data import FrameData

from tests.synthetic import (
    contest_sequence,
    idle_sequence,
    make_game_tracks,
    shot_sequence,
)

SHOT_START = 60                      # frame em que o arremesso do track 1 começa
SHOT_RELEASE = SHOT_START + 22       # fim da extensão do cotovelo


def rule_manager(**kw) -> ShootingStateManager:
    return ShootingStateManager(RuleBasedShootingClassifier(), **kw)


@pytest.fixture
def game() -> GameTracks:
    """Track 1 arremessa; track 2 contesta com o braço para cima; track 3 some e volta."""
    rng = np.random.default_rng(1)
    shooter = idle_sequence(SHOT_START, cx=300, rng=rng) + shot_sequence(cx=300) + idle_sequence(60, cx=300, rng=rng)
    contester = idle_sequence(40, cx=600, rng=rng) + contest_sequence(60, cx=600) + idle_sequence(50, cx=600, rng=rng)
    return make_game_tracks("G1", [
        (1, 0, shooter),
        (2, 0, contester),
        (3, 0, idle_sequence(30, cx=900, rng=rng)),
        (3, 120, shot_sequence(cx=900)),      # volta depois de 90 frames: janela zerada
    ], prior_frames=[(1, f) for f in range(SHOT_RELEASE - 4, SHOT_RELEASE + 2)])


# ----- Features da janela -----

def test_window_features_shape_and_invalid_window():
    builder = WindowFeatureBuilder()
    extractor = PoseFeatureExtractor()
    idle = [extractor.extract(k) for k in idle_sequence(24)]
    x = builder.build(idle, [False] * 24)
    assert x.shape == (len(builder.feature_names),)

    invalid = [extractor.extract(None)] * 24
    x_invalid = builder.build(invalid, [False] * 24)
    assert x_invalid.shape == x.shape
    assert x_invalid[builder.feature_names.index("valid_frac")] == 0.0


def test_window_features_separate_shot_from_idle():
    builder = WindowFeatureBuilder()
    extractor = PoseFeatureExtractor()
    names = builder.feature_names
    shot = builder.build([extractor.extract(k) for k in shot_sequence()], [False] * 30)
    idle = builder.build([extractor.extract(k) for k in idle_sequence(30)], [False] * 30)
    for name in ("rule_score", "wrist_rel_max", "release_elbow_max", "hip_rise_max"):
        i = names.index(name)
        assert shot[i] > idle[i] or np.isnan(idle[i]), name


# ----- Cache + replay -----

class _FakePoseEstimator:
    """Devolve a pose sintética do box (simula o YOLO-pose ao vivo)."""

    def __init__(self, game: GameTracks):
        self.by_frame_box = {
            (int(f), tuple(np.round(b, 2).tolist())): k
            for f, b, k in zip(game.frame_ids, game.boxes, game.keypoints)
        }
        self.frame_id = 0

    def estimate_on_crops(self, crops, origins, inner_boxes=None):
        return [self.by_frame_box.get((self.frame_id, tuple(np.round(b, 2).tolist())))
                for b in inner_boxes]


def test_recorder_and_replay_reproduce_live_pipeline(game):
    """Gravar ao vivo e fazer replay do cache dá exatamente os mesmos scores."""
    pose = _FakePoseEstimator(game)
    live_manager = rule_manager()
    step = ShootingDetectionStep(pose, live_manager, min_crop_height_px=0)
    recorder = TrackRecorderStep("G1", "G1.mp4", fps=30.0)
    image = np.zeros((720, 1280, 3), dtype=np.uint8)

    live_scores = {}
    for frame_id, idxs in sorted(game.indices_by_frame().items()):
        pose.frame_id = frame_id
        dets = [[*game.boxes[i].tolist(), 0.9, int(game.class_ids[i]), int(game.track_ids[i])] for i in idxs]
        data = recorder.process(step.process(FrameData(frame_id=frame_id, image=image, detections=dets)))
        for local, i in enumerate(idxs):
            live_scores[(frame_id, int(game.track_ids[i]))] = data.shooting_confidences[local]

    cached = recorder.build()
    replay = replay_game(cached, rule_manager(), min_crop_height_px=0)
    for frame, track, score in zip(cached.frame_ids, cached.track_ids, replay.scores):
        assert score == pytest.approx(live_scores[(int(frame), int(track))])


def test_game_tracks_roundtrip(game, tmp_path):
    path = tmp_path / "G1.npz"
    game.save(path)
    loaded = GameTracks.load(path)
    assert loaded.game_id == "G1" and loaded.fps == 30.0
    np.testing.assert_array_equal(loaded.keypoints, game.keypoints)
    np.testing.assert_array_equal(loaded.track_ids, game.track_ids)


def test_cached_pose_estimator_returns_none_without_pose():
    est = CachedPoseEstimator()
    kpts = np.full((2, 17, 3), np.nan, dtype=np.float32)
    kpts[0] = 1.0
    boxes = np.array([[0, 0, 10, 10], [5, 5, 20, 20]], dtype=np.float32)
    est.set_frame(boxes, kpts)
    out = est.estimate_on_crops([None, None], [(0, 0)] * 2, inner_boxes=list(boxes))
    assert out[0] is not None and out[1] is None


def test_small_players_are_not_evaluated(game):
    replay = replay_game(game, rule_manager(), min_crop_height_px=10_000)
    assert not replay.evaluated.any()
    assert not replay.flags.any()


# ----- Eventos (histerese offline) -----

def test_offline_hysteresis_matches_state_manager(game):
    """detect_events reproduz as bordas de subida do ShootingStateManager."""
    enter, exit_ = 0.5, 0.3
    replay = replay_game(game, rule_manager(enter_score=enter, exit_score=exit_))

    expected = set()
    for track_id in np.unique(game.track_ids):
        idxs = np.flatnonzero(replay.evaluated & (game.track_ids == track_id))
        idxs = idxs[np.argsort(game.frame_ids[idxs])]
        prev = False
        for i in idxs:
            if replay.flags[i] and not prev:
                expected.add((int(track_id), int(game.frame_ids[i])))
            prev = bool(replay.flags[i])

    events = detect_events(game, replay, enter, exit_)
    assert {(e.track_id, e.frame_id) for e in events} == expected
    assert any(e.track_id == 1 and abs(e.frame_id - SHOT_RELEASE) <= 15 for e in events)


def test_match_events_counts():
    clips = [
        Clip("G", 1, 100, 70, 130, "rule", label=LABEL_SHOT),
        Clip("G", 1, 400, 370, 430, "rule", label=LABEL_SHOT),
        Clip("G", 2, 200, 170, 230, "rule", label=LABEL_NO_SHOT),
        Clip("G", 3, 300, 270, 330, "rule", label=LABEL_UNSURE),
    ]
    predicted = [
        ShotEvent("G", 1, 105, 0.9),   # TP
        ShotEvent("G", 1, 110, 0.8),   # duplicado do mesmo arremesso -> FP confirmado
        ShotEvent("G", 2, 195, 0.7),   # no_shot -> FP confirmado
        ShotEvent("G", 3, 300, 0.7),   # unsure -> ignorado
        ShotEvent("G", 4, 500, 0.7),   # sem rótulo -> FP não rotulado
        ShotEvent("G", 2, 100, 0.7),   # track errado no instante do arremesso -> FP não rotulado
    ]
    m = match_events(predicted, clips, tolerance_frames=30)
    assert (m.tp, m.fn, m.fp_confirmed, m.fp_unlabeled, m.ignored) == (1, 1, 2, 2, 1)
    assert m.precision == pytest.approx(1 / 5)
    assert m.recall == pytest.approx(1 / 2)


# ----- Candidatos e rótulos -----

def test_mine_candidates_finds_shot_prior_and_random(game):
    replay = replay_game(game, rule_manager())
    clips = mine_candidates(game, replay, MiningConfig(random_per_minute=10.0))

    shooter = [c for c in clips if c.track_id == 1 and abs(c.center_frame - SHOT_RELEASE) <= 30]
    assert len(shooter) == 1
    assert set(shooter[0].source.split("+")) == {"rule", "prior"}
    assert any(c.source == "random" for c in clips)
    assert all(c.label == "" for c in clips)
    assert all(c.start_frame < c.center_frame < c.end_frame for c in clips)


def test_clips_roundtrip_and_merge(tmp_path):
    path = tmp_path / "clips.csv"
    labeled = Clip("G", 1, 100, 70, 130, "rule", 0.8, label=LABEL_SHOT, annotator="ana")
    save_clips(path, [labeled])
    loaded = load_clips(path)
    assert loaded == [labeled]

    merged = merge_new_clips(loaded, [
        Clip("G", 1, 110, 80, 140, "rule"),    # mesmo arremesso: não duplica nem apaga o rótulo
        Clip("G", 1, 300, 270, 330, "rule"),   # novo
    ], merge_frames=30)
    assert [c.center_frame for c in merged] == [100, 300]
    assert merged[0].label == LABEL_SHOT


def test_update_clips_keeps_rows_written_by_others(tmp_path):
    path = tmp_path / "clips.csv"
    mine = Clip("G", 1, 100, 70, 130, "rule")
    save_clips(path, [mine])
    in_memory = load_clips(path)                         # o anotador abre o arquivo
    save_clips(path, [mine, Clip("H", 2, 50, 20, 80, "rule")])  # `mine` de outro jogo grava depois

    in_memory[0].label, in_memory[0].center_frame = LABEL_SHOT, 105  # release muda o clip_id
    update_clips(path, in_memory)
    on_disk = {c.game_id: c for c in load_clips(path)}
    assert set(on_disk) == {"G", "H"}
    assert on_disk["G"].label == LABEL_SHOT and on_disk["G"].center_frame == 105
    assert len(load_clips(path)) == 2


def test_load_clips_rejects_unknown_label(tmp_path):
    path = tmp_path / "clips.csv"
    save_clips(path, [Clip("G", 1, 100, 70, 130, "rule")])
    path.write_text(path.read_text().replace(",rule,0.0,,", ",rule,0.0,talvez,"))
    with pytest.raises(ValueError):
        load_clips(path)


# ----- Resultado (acerto/erro) -----

def test_load_clips_rejects_outcome_outside_shot(tmp_path):
    path = tmp_path / "clips.csv"
    save_clips(path, [Clip("G", 1, 100, 70, 130, "rule", label=LABEL_NO_SHOT, outcome=OUTCOME_MISS)])
    with pytest.raises(ValueError):
        load_clips(path)


def test_clear_outcome():
    clip = Clip("G", 1, 100, 70, 130, "rule", label=LABEL_SHOT, outcome=OUTCOME_MAKE, rim_frame=120,
                shot_type=SHOT_TYPE_FREE_THROW, outcome_annotator="ana", outcome_at="x")
    clip.clear_outcome()
    assert clip == Clip("G", 1, 100, 70, 130, "rule", label=LABEL_SHOT)


# ----- Split por jogo -----

def test_game_split_is_deterministic_and_disjoint():
    games = [f"G{i}" for i in range(10)]
    split = make_game_split(games, val_fraction=0.3, seed=7)
    assert split == make_game_split(games, val_fraction=0.3, seed=7)
    assert len(split.val) == 3 and not set(split.train) & set(split.val)
    split.check_covers(games)
    with pytest.raises(ValueError):
        split.check_covers(games + ["G_novo"])
    with pytest.raises(ValueError):
        GameSplit(train=["A", "B"], val=["B"])


def test_extend_game_split_keeps_assigned_games():
    old = GameSplit(train=["A", "B"], val=["C"])
    split = extend_game_split(old, ["A", "B", "C", "D", "E", "F"], val_games=["E"])
    assert split == GameSplit(train=["A", "B", "D", "F"], val=["C", "E"])
    with pytest.raises(ValueError):
        extend_game_split(old, ["A", "B", "C", "D"], val_games=["A"])  # já está no treino
    with pytest.raises(ValueError):
        extend_game_split(old, ["A", "B", "C", "D"], val_games=["X"])  # sem cache


def test_test_games_are_held_out_and_survive_round_trip(tmp_path):
    split = GameSplit(train=["A"], val=["B"], test=["T"])
    split.check_covers(["A", "B", "T"])
    assert split.games("test") == ["T"]
    path = tmp_path / "splits.json"
    split.save(path)
    assert GameSplit.load(path) == split
    extended = extend_game_split(split, ["A", "B", "T", "N"])
    assert extended.test == ["T"] and extended.train == ["A", "N"]   # teste não vai para o treino
    with pytest.raises(ValueError):
        GameSplit(train=["A"], val=["B"], test=["A"])


def test_split_without_test_key_loads_and_saves_as_before(tmp_path):
    path = tmp_path / "splits.json"
    path.write_text('{"train": ["A"], "val": ["B"]}')
    split = GameSplit.load(path)
    assert split.test == []
    split.save(path)
    assert "test" not in path.read_text()
def test_extend_game_split_never_moves_test_games():
    old = GameSplit(train=["A"], val=["B"], test=["T"])
    split = extend_game_split(old, ["A", "B", "T", "D"])
    assert split == GameSplit(train=["A", "D"], val=["B"], test=["T"])
    with pytest.raises(ValueError):
        extend_game_split(old, ["A", "B", "T"], val_games=["T"])  # já está no teste


def test_canonical_class_map_translates_rfdetr_ids():
    from src.detectors.players.classes import (
        BALL, PLAYER, PLAYER_IN_POSSESSION, PLAYER_JUMP_SHOT, PLAYER_LAYUP_DUNK, REFEREE, RIM,
        canonical_class_map,
    )
    # class_names do checkpoint models/detector/rfdetr-m-basketball.pth
    rfdetr_names = {1: "ball", 2: "ball-in-basket", 3: "number", 4: "player",
                    5: "player-in-possession", 6: "player-jump-shot", 7: "player-layup-dunk",
                    8: "player-shot-block", 9: "referee", 10: "rim", 11: "desconhecida"}
    mapping = canonical_class_map(rfdetr_names)
    assert mapping[1] == BALL and mapping[4] == PLAYER and mapping[5] == PLAYER_IN_POSSESSION
    assert mapping[6] == PLAYER_JUMP_SHOT and mapping[7] == PLAYER_LAYUP_DUNK
    assert mapping[9] == REFEREE and mapping[10] == RIM
    assert 11 not in mapping


def test_cache_from_windows_has_posix_video_path(tmp_path):
    tracks = make_game_tracks("G", [(1, 0, idle_sequence(5))])
    tracks.video_path = "videos\\Jogo14_A_vs_B.mp4"
    tracks.save(tmp_path / "g.npz")
    assert GameTracks.load(tmp_path / "g.npz").video_path == "videos/Jogo14_A_vs_B.mp4"


def test_take_games_replaces_only_the_listed_games():
    from src.actions.shot_dataset import take_games

    ours = [
        Clip("A", 1, 100, 70, 130, "rule", label=LABEL_NO_SHOT),   # critério antigo: bandeja como "não"
        Clip("A", 2, 300, 270, 330, "rule", label=LABEL_NO_SHOT),
        Clip("B", 1, 100, 70, 130, "manual", label=LABEL_SHOT),
    ]
    theirs = [
        Clip("A", 1, 105, 70, 130, "manual", label=LABEL_SHOT),    # reanotado lá
        Clip("B", 1, 100, 70, 130, "manual", label=LABEL_NO_SHOT),  # B fica o daqui
        Clip("C", 4, 50, 20, 80, "manual", label=LABEL_SHOT),       # jogo só de lá
    ]
    clips, counts = take_games(ours, theirs, ["A", "C"])
    by_game = {g: [(c.track_id, c.label) for c in clips if c.game_id == g] for g in "ABC"}
    assert by_game == {"A": [(1, LABEL_SHOT)], "B": [(1, LABEL_SHOT)], "C": [(4, LABEL_SHOT)]}
    assert counts == {"A": (2, 1), "C": (0, 1)}
    assert clips[-1] is not theirs[-1]   # cópia, não o mesmo objeto


def test_find_video_matches_names_with_accents_in_either_form(tmp_path, monkeypatch):
    from src.actions.shot_dataset import videos

    tracks = make_game_tracks("G", [(1, 0, idle_sequence(5))])
    tracks.video_path = "videos/Jogo8_MANÍACOS_vs_BSL.mp4"      # NFD: I + acento, como no cache
    on_disk = tmp_path / "LPB1" / "Jogo8_MANÍACOS_vs_BSL.mp4"     # NFC: Í, como no disco
    on_disk.parent.mkdir()
    on_disk.write_bytes(b"")
    monkeypatch.setattr(videos, "frame_count", lambda path: 100)
    monkeypatch.chdir(tmp_path)      # senão um videos/ de verdade em backend/ai responde no lugar do tmp
    assert videos.find_video(tracks, tmp_path) == on_disk
