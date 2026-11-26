import cv2
import numpy as np
import pytest

from src.actions.shot_dataset import (
    LABEL_NO_SHOT,
    LABEL_SHOT,
    OUTCOME_MAKE,
    OUTCOME_MISS,
    OUTCOME_UNSURE,
    Clip,
    NetMotionConfig,
    OutcomeFeatures,
    OutcomeMetrics,
    RimPosition,
    best_threshold,
    compute_outcome_features,
    labeled_pairs,
    load_outcome_features,
    net_motion_profile,
    save_outcome_features,
    summarize_profile,
)

RIM = RimPosition(x=100.0, y=40.0, width=20.0, source="manual")   # rede: x 90-110, y 44-66


def clip(center: int, label: str = LABEL_SHOT, outcome: str = OUTCOME_MAKE, track_id: int = 1) -> Clip:
    return Clip("G", track_id, center, center - 30, center + 30, "rule", label=label, outcome=outcome)


def frames_with_net_motion(n: int, moving: range, box=(slice(46, 64), slice(92, 108))) -> list:
    """Fundo parado; nos frames de `moving` a região da rede alterna entre claro e escuro."""
    frames = []
    for i in range(n):
        img = np.full((120, 200, 3), 100, np.uint8)
        if i in moving:
            img[box] = 220 if i % 2 else 20
        frames.append(img)
    return frames


# ----- movimento da rede -----

def test_net_moving_gives_high_peak_and_quiet_control():
    frames = frames_with_net_motion(30, range(10, 20))
    net, control = net_motion_profile(frames, RIM)
    assert len(net) == len(control) == 29
    feat = summarize_profile(clip(0), net, control, len(frames))
    assert feat.net_peak > 50
    assert feat.control_peak == pytest.approx(0.0)
    assert feat.net_active >= 9
    assert 8 <= feat.peak_offset <= 20


def test_static_net_is_zero():
    frames = frames_with_net_motion(30, range(0))
    feat = summarize_profile(clip(0), *net_motion_profile(frames, RIM), len(frames))
    assert feat.net_peak == pytest.approx(0.0) and feat.net_active == 0


def test_motion_beside_the_rim_counts_as_control_not_net():
    # caixa de controle: x 120-140 (1 a 2 larguras à direita do aro)
    frames = frames_with_net_motion(30, range(10, 20), box=(slice(46, 64), slice(122, 138)))
    feat = summarize_profile(clip(0), *net_motion_profile(frames, RIM), len(frames))
    assert feat.net_peak == pytest.approx(0.0)
    assert feat.control_peak > 50


def test_rim_near_the_border_does_not_crash():
    rim = RimPosition(x=195.0, y=110.0, width=20.0, source="manual")
    net, control = net_motion_profile(frames_with_net_motion(5, range(0)), rim)
    assert len(net) == 4 and np.all(np.isfinite(net)) and np.all(control == 0)


def test_compute_reads_the_window_from_the_video(tmp_path):
    path = tmp_path / "jogo.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (200, 120))
    for frame in frames_with_net_motion(60, range(35, 45)):
        writer.write(frame)
    writer.release()
    config = NetMotionConfig(window_s=2.0)   # 21 frames a partir do release
    made = compute_outcome_features(path, clip(30), RIM, fps=10, config=config)
    assert made.n_frames == 21 and made.net_peak > 30
    # janela antes do movimento: rede parada
    early = compute_outcome_features(path, clip(5), RIM, fps=10, config=config)
    assert early.net_peak < 5


# ----- CSV -----

def test_features_round_trip_csv(tmp_path):
    path = tmp_path / "outcome_features.csv"
    feats = {"G:1:100": OutcomeFeatures("G:1:100", "G", 100, 91, 12.5, 9, 1.25, 30),
             "G:2:300": OutcomeFeatures("G:2:300", "G", 300, 91, 3.0, 0, 0.5, 5)}
    save_outcome_features(path, feats)
    assert load_outcome_features(path) == feats
    assert load_outcome_features(tmp_path / "nao_existe.csv") == {}


# ----- regra e métricas -----

def test_best_threshold_separates_makes_and_misses():
    threshold, score = best_threshold([2.0, 3.0, 4.0, 9.0, 12.0], [False, False, False, True, True])
    assert threshold == 9.0 and score == 1.0


def test_best_threshold_needs_both_classes():
    with pytest.raises(ValueError):
        best_threshold([1.0, 2.0], [True, True])


def test_outcome_metrics():
    m = OutcomeMetrics.from_predictions([True, True, False, False, False], [True, False, True, False, False])
    assert (m.tp, m.fn, m.fp, m.tn) == (1, 1, 1, 2)
    assert m.accuracy == pytest.approx(0.6)
    assert m.f1_make == pytest.approx(0.5)
    assert m.fg_real == pytest.approx(0.4) and m.fg_pred == pytest.approx(0.4)


def test_labeled_pairs_keeps_only_current_make_miss_shots():
    made, missed = clip(100), clip(200, outcome=OUTCOME_MISS)
    unsure, no_shot = clip(300, outcome=OUTCOME_UNSURE), clip(400, label=LABEL_NO_SHOT)
    no_feature = clip(500)
    feats = {c.clip_id: OutcomeFeatures(c.clip_id, "G", c.center_frame, 91, 1.0, 0, 0.0, 1)
             for c in (made, missed, unsure, no_shot)}
    clips, pairs, missing = labeled_pairs([made, missed, unsure, no_shot, no_feature], feats)
    assert clips == [made, missed]
    assert [f.clip_id for f in pairs] == [made.clip_id, missed.clip_id]
    assert missing == [no_feature.clip_id]
    assert labeled_pairs([made], feats, games=["outro"])[0] == []


# ----- fluxo óptico na rede -----

def textured_net_frames(n: int, moving: range, shift_px: int = 2) -> list:
    """Rede com textura (listras); nos frames de `moving` ela desce shift_px por frame."""
    rows = np.arange(120)[:, None]
    frames, offset = [], 0
    for i in range(n):
        if i in moving:
            offset += shift_px
        img = np.full((120, 200, 3), 100, np.uint8)
        stripes = (((rows - offset) // 3) % 2 * 120 + 60).astype(np.uint8)
        img[40:70, 85:115] = np.repeat(stripes[40:70], 30, axis=1)[..., None]
        frames.append(img)
    return frames


def test_flow_measures_how_long_the_net_moves():
    from src.actions.shot_dataset import flow_profile
    still = flow_profile(textured_net_frames(30, range(0)), RIM)
    short = summarize_profile(clip(0), np.zeros(29), np.zeros(29), 30,
                              flow=flow_profile(textured_net_frames(30, range(10, 14)), RIM))
    long = summarize_profile(clip(0), np.zeros(29), np.zeros(29), 30,
                             flow=flow_profile(textured_net_frames(30, range(10, 22)), RIM))
    assert len(still) == 29 and still.max() < 0.05
    assert short.flow_peak > 0.5 and long.flow_peak > 0.5
    assert long.flow_active > short.flow_active


def test_rows_without_flow_are_recomputed(tmp_path):
    from src.actions.shot_dataset import needs_update
    path = tmp_path / "outcome_features.csv"
    # CSV da primeira versão: sem as colunas do fluxo
    path.write_text("clip_id,game_id,center_frame,n_frames,net_peak,net_active,control_peak,peak_offset\n"
                    "G:1:100,G,100,91,9.5,12,1.0,30\n")
    old = load_outcome_features(path)["G:1:100"]
    assert not old.has_flow and needs_update(clip(100), old)
    fresh = summarize_profile(clip(100), np.zeros(29), np.zeros(29), 30, flow=np.zeros(29))
    assert fresh.has_flow and not needs_update(clip(100), fresh)
    assert needs_update(clip(105), fresh)          # release mudou
