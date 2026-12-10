"""Detector de rebote: marcação da posse, candidatos, janelas, contexto e eventos."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from annotate_shot_clips import label_key  # noqa: E402

from src.actions.shot_dataset import (  # noqa: E402
    LABEL_NO_SHOT,
    LABEL_REBOUND,
    LABEL_SHOT,
    LABEL_UNSURE,
    OUTCOME_MAKE,
    OUTCOME_MISS,
    SHOT_TYPE_DUNK,
    SHOT_TYPE_FREE_THROW,
    SHOT_TYPE_JUMP_SHOT,
    SHOT_TYPE_LAYUP,
    SOURCE_POST_SHOT,
    Clip,
    RimPosition,
    RimTimeline,
    ShotDatasetLayout,
    ShotEvent,
    load_clips,
    match_events,
    merge_labels,
    replay_game,
    save_clips,
)
from src.actions.shot_dataset.rebound import (  # noqa: E402
    CONTEXT_FEATURES,
    ReboundClassifier,
    ReboundContext,
    ReboundContextFactory,
    ReboundHeuristicClassifier,
    ReboundMiningConfig,
    REBOUND_AFTER_MAKE,
    REBOUND_WITHOUT_SHOT,
    games_with_rebounds,
    mine_rebound_candidates,
    rebound_manager,
    suspicious_rebounds,
)
from src.actions.shot_dataset.training import build_window_dataset  # noqa: E402
from src.actions.window_features import WindowFeatureBuilder  # noqa: E402
from src.detectors.players.classes import PLAYER_IN_POSSESSION  # noqa: E402

from tests.synthetic import idle_sequence, make_game_tracks  # noqa: E402

WINDOW = 30


def clip(track_id: int, center: int, label: str, marked: bool = False, game_id: str = "G") -> Clip:
    return Clip(game_id, track_id, center, center - 30, center + 30, "rule", label=label, moment_marked=marked)


def _game(n: int = 300):
    """Três jogadores parados: 1 perto do aro (x=900), 2 longe (x=300), 3 no meio (x=600)."""
    rng = np.random.default_rng(0)
    return make_game_tracks("G", [
        (1, 0, idle_sequence(n, cx=900, rng=rng)),
        (2, 0, idle_sequence(n, cx=300, rng=rng)),
        (3, 0, idle_sequence(n, cx=600, rng=rng)),
    ])


RIM = RimTimeline.single(RimPosition(x=900.0, y=150.0, width=40.0, source="manual"))


# ----- Teclas da anotação -----

@pytest.mark.parametrize("key, marking, expected", [
    ("e", "", (LABEL_REBOUND, None, "")),             # 1º e: arma a marcação da posse
    ("e", LABEL_REBOUND, ("", LABEL_REBOUND, "")),    # 2º e: grava
    ("enter", LABEL_REBOUND, ("", LABEL_REBOUND, "")),
    ("a", "", (LABEL_SHOT, None, "")),
    ("a", LABEL_SHOT, ("", LABEL_SHOT, "")),          # 2º a: grava sem tipo
    ("a", LABEL_REBOUND, (LABEL_SHOT, None, "")),     # troca o instante marcado
    ("e", LABEL_SHOT, (LABEL_REBOUND, None, "")),
    ("n", LABEL_REBOUND, ("", LABEL_NO_SHOT, "")),    # n/u gravam direto, mesmo marcando
    ("u", "", ("", LABEL_UNSURE, "")),
    ("enter", "", ("", None, "")),
    ("x", LABEL_SHOT, (LABEL_SHOT, None, "")),
    # marcando o release, o tipo grava o arremesso já classificado
    ("1", LABEL_SHOT, ("", LABEL_SHOT, SHOT_TYPE_JUMP_SHOT)),
    ("2", LABEL_SHOT, ("", LABEL_SHOT, SHOT_TYPE_LAYUP)),
    ("3", LABEL_SHOT, ("", LABEL_SHOT, SHOT_TYPE_DUNK)),
    ("l", LABEL_SHOT, ("", LABEL_SHOT, SHOT_TYPE_FREE_THROW)),
    # sem release marcado (ou marcando a posse) o tipo é ignorado
    ("2", "", ("", None, "")),
    ("3", LABEL_REBOUND, (LABEL_REBOUND, None, "")),
])
def test_label_key_moment_marking(key, marking, expected):
    assert label_key(key, marking) == expected


# ----- CSV e junção -----

def test_moment_marked_round_trips_and_old_csv_defaults_false(tmp_path):
    path = tmp_path / "clips.csv"
    save_clips(path, [clip(1, 100, LABEL_REBOUND, marked=True), clip(2, 100, LABEL_REBOUND)])
    assert [c.moment_marked for c in load_clips(path)] == [True, False]

    lines = path.read_text(encoding="utf-8").splitlines()
    header = lines[0].split(",")
    col = header.index("moment_marked")
    old = [",".join(f for i, f in enumerate(line.split(",")) if i != col) for line in lines]
    path.write_text("\n".join(old) + "\n", encoding="utf-8")
    assert [c.moment_marked for c in load_clips(path)] == [False, False]


def test_merge_labels_copies_rebound_moment_marked_elsewhere():
    ours = [clip(1, 100, LABEL_REBOUND)]
    theirs = [Clip("G", 1, 112, 70, 130, "rule", label=LABEL_REBOUND, moment_marked=True)]
    report = merge_labels(ours, theirs)
    assert report.refined == ["G:1:112"]
    assert (ours[0].center_frame, ours[0].moment_marked) == (112, True)
    assert merge_labels(ours, theirs).refined == []    # de novo: nada muda


# ----- Candidatos -----

def test_mine_rebound_candidates_closest_players_after_shot():
    tracks = _game()
    clips = [clip(2, 60, LABEL_SHOT)]
    found = mine_rebound_candidates(tracks, clips, RIM, config=ReboundMiningConfig(max_players=1))
    assert [(c.track_id, c.start_frame, c.end_frame, c.source) for c in found] == [(1, 75, 180, SOURCE_POST_SHOT)]

    every = mine_rebound_candidates(tracks, clips, rim=None)
    assert sorted(c.track_id for c in every) == [1, 3]       # sem aro: todos menos o arremessador


def test_mine_rebound_candidates_skips_players_with_clip():
    tracks = _game()
    clips = [clip(2, 60, LABEL_SHOT), clip(1, 120, LABEL_NO_SHOT)]
    assert [c.track_id for c in mine_rebound_candidates(tracks, clips, rim=None)] == [3]


def test_made_shot_does_not_generate_rebound_candidates():
    tracks = _game()
    made = clip(2, 60, LABEL_SHOT)
    made.outcome = OUTCOME_MAKE
    assert mine_rebound_candidates(tracks, [made], rim=None) == []

    missed = clip(2, 60, LABEL_SHOT)
    missed.outcome = OUTCOME_MISS
    assert sorted(c.track_id for c in mine_rebound_candidates(tracks, [missed], rim=None)) == [1, 3]


def test_suspicious_rebounds_after_make_or_without_shot():
    made, missed = clip(2, 100, LABEL_SHOT), clip(2, 400, LABEL_SHOT)
    made.outcome, missed.outcome = OUTCOME_MAKE, OUTCOME_MISS
    after_make = clip(1, 140, LABEL_REBOUND, marked=True)      # 1,3 s depois da cesta
    good = clip(3, 440, LABEL_REBOUND, marked=True)            # depois do erro: certo
    alone = clip(1, 900, LABEL_REBOUND, marked=True)           # nenhum arremesso nos 5 s antes
    own = clip(2, 430, LABEL_REBOUND, marked=True)             # rebote do próprio arremesso: certo

    issues = suspicious_rebounds([made, missed, after_make, good, alone, own], "G", fps=30.0)

    assert [(i.clip, i.reason, i.shot) for i in issues] == [
        (after_make, REBOUND_AFTER_MAKE, made),
        (alone, REBOUND_WITHOUT_SHOT, None),
    ]


# ----- Contexto -----

def test_context_features_and_gate():
    tracks = _game()
    tracks.class_ids[(tracks.track_ids == 1) & (tracks.frame_ids == 150)] = PLAYER_IN_POSSESSION
    ctx = ReboundContext(tracks, [ShotEvent("G", 2, 100, 0.9)], RIM, window_size=WINDOW, gate_s=2.0)
    f = dict(zip(CONTEXT_FEATURES, ctx.features(1, 150)))

    assert f["frames_since_shot"] == 50
    assert f["possession_last"] == 1.0 and f["possession_frac"] == pytest.approx(1 / WINDOW)
    assert f["rim_dist_last"] < dict(zip(CONTEXT_FEATURES, ctx.features(2, 150)))["rim_dist_last"]
    assert f["shooter_dist"] > 0
    assert not ctx.in_gate(2, 150)            # o próprio arremessador não pega rebote do arremesso dele
    assert not ctx.in_gate(1, 90)             # antes do arremesso
    assert not ctx.in_gate(1, 161)            # depois do gate (2 s)
    assert np.isnan(ctx.features(1, 90)[CONTEXT_FEATURES.index("frames_since_shot")])


# ----- Janelas e eventos -----

def test_rebound_windows_positive_at_marked_moment(tmp_path):
    layout = ShotDatasetLayout(tmp_path)
    tracks = _game()
    tracks.save(layout.tracks_path("G"))
    clips = [
        clip(2, 100, LABEL_SHOT),
        clip(1, 150, LABEL_REBOUND, marked=True),
        clip(3, 150, LABEL_REBOUND),               # sem posse marcada: fora do treino
        clip(3, 250, LABEL_NO_SHOT),
    ]
    context = ReboundContextFactory({"G": [ShotEvent("G", 2, 100, 0.9)]}, {"G": RIM}, WINDOW)
    ds = build_window_dataset(layout, clips, ["G"], window_size=WINDOW, positive_label=LABEL_REBOUND,
                              require_moment=True, context=context)

    assert ds.feature_names == WindowFeatureBuilder().feature_names + list(CONTEXT_FEATURES)
    assert set(ds.clip_ids) == {"G:2:100", "G:1:150", "G:3:250"}
    positives = {cid for cid, y in zip(ds.clip_ids, ds.y) if y}
    assert positives == {"G:1:150"} and int(ds.y.sum()) == 7     # ±3 frames da posse


def test_match_events_rebound_requires_moment():
    clips = [clip(1, 100, LABEL_REBOUND, marked=True), clip(2, 100, LABEL_REBOUND), clip(3, 100, LABEL_SHOT)]
    events = [ShotEvent("G", 1, 105, 0.9), ShotEvent("G", 2, 100, 0.9), ShotEvent("G", 3, 100, 0.9)]
    m = match_events(events, clips, tolerance_frames=10, positive_label=LABEL_REBOUND, require_moment=True)
    assert (m.tp, m.fn, m.ignored, m.fp_confirmed) == (1, 0, 1, 1)   # arremesso é FP do rebote


def test_games_with_rebounds_keeps_only_marked_games_in_split_order():
    clips = [
        clip(1, 100, LABEL_REBOUND, marked=True, game_id="C"),
        clip(1, 100, LABEL_REBOUND, marked=False, game_id="B"),   # sem posse marcada: não conta
        clip(1, 100, LABEL_SHOT, game_id="D"),                    # só arremesso: fora
        clip(2, 200, LABEL_REBOUND, marked=True, game_id="A"),
        clip(3, 300, LABEL_REBOUND, marked=True, game_id="Z"),    # fora do split
    ]
    assert games_with_rebounds(clips, ["C", "B", "A", "D"]) == ["C", "A"]


def test_rebound_classifier_runs_in_production_replay():
    tracks = _game()
    tracks.class_ids[(tracks.track_ids == 1) & (tracks.frame_ids >= 140)] = PLAYER_IN_POSSESSION
    ctx = ReboundContext(tracks, [ShotEvent("G", 2, 100, 0.9)], RIM, window_size=WINDOW)

    class Always:
        def predict_proba(self, x):
            assert x.shape == (1, len(WindowFeatureBuilder().feature_names) + len(CONTEXT_FEATURES))
            return np.array([[0.1, 0.9]])

    replay = replay_game(tracks, rebound_manager(ReboundClassifier(Always(), ctx, WINDOW), WINDOW))
    scored = tracks.frame_ids[replay.scores > 0.5]
    assert scored.min() >= 100 and scored.max() <= 100 + ctx.gate_frames    # só dentro do gate
    assert set(tracks.track_ids[replay.scores > 0.5]) == {1, 3}

    base = replay_game(tracks, rebound_manager(ReboundHeuristicClassifier(ctx, WINDOW, tracks.fps), WINDOW))
    assert set(tracks.track_ids[base.scores > 0.5]) == {1}
    assert tracks.frame_ids[base.scores > 0.5].min() == 140


def test_shot_event_cache_fixed_file_serves_any_model(tmp_path, monkeypatch):
    """Eventos de outra fonte (rotulados, pose + aro) valem para qualquer modelo; os do modelo só para ele."""
    import json

    from src.actions.shot_dataset import rebound

    tracks = make_game_tracks("G", [(1, 0, idle_sequence(5))])
    fresh = [ShotEvent("G", 9, 99, 0.5)]
    monkeypatch.setattr(rebound, "shot_model_events", lambda *a, **k: fresh)
    event = {"game_id": "G", "track_id": 1, "frame_id": 3, "score": 1.0}

    (tmp_path / "G.json").write_text(json.dumps({"model": "rotulados", "fixed": True, "events": [event]}))
    assert rebound.load_or_detect_shot_events(tracks, None, tmp_path, "shot_gbm:abc") == [ShotEvent(**event)]

    (tmp_path / "G.json").write_text(json.dumps({"model": "outro", "events": [event]}))
    assert rebound.load_or_detect_shot_events(tracks, None, tmp_path, "shot_gbm:abc") == fresh
