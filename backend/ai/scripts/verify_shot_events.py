"""Confirma os disparos do detector de arremesso pela bola: ela chega perto do aro depois?

Um arremesso leva a bola até o aro (a não ser air ball e toco); passe,
drible e finta, não. Para cada disparo do detector, mede a menor
distância bola-aro nos 3 s seguintes (cache de bola, completado com o
RF-DETR onde faltar) e descarta os disparos em que ela fica longe.

O corte sai SÓ dos arremessos de treino (mantém 97% deles); o efeito é
medido nos jogos de validação (padrão: v3 e v6, o modelo em produção).

Uso:
    uv run python scripts/verify_shot_events.py
    uv run python scripts/verify_shot_events.py v3 joao_v4 joao_v5

Nomes dos modelos: cada nome vira models/shooting/shot_gbm_<nome>.joblib.
Os modelos do João Sampaio levam o prefixo joao_ (shot_gbm_joao_v4,
shot_gbm_joao_v5) porque o Carlos já usava shot_gbm_v4 e shot_gbm_v5
para modelos diferentes, e um sobrescrevia o outro. O v3 é o mesmo para
os dois.
"""
import sys
from pathlib import Path

# scripts/ esta fora do PYTHONPATH default — adiciona a raiz do projeto.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.core.console import silence_library_noise

silence_library_noise()

import json
import numpy as np
from src.actions.learned_shooting_classifier import ShootingModelBundle
from src.actions.shot_dataset import (LABEL_SHOT, BallDetections, Clip, GameSplit, GameTracks, ShotDatasetLayout,
                                      load_clips, load_rims, shot_window)
from src.actions.shot_dataset.ball import detect_frames
from src.actions.shot_dataset.outcome import OUTCOME_FEATURE_NAMES, ball_track, outcome_features
from src.detectors.players.rfdetr_detector import RFDETRDetector
sys.path.insert(0, str(Path(__file__).resolve().parent))
from predict_shot_outcomes import match, model_events  # noqa: E402

MIN_DIST = OUTCOME_FEATURE_NAMES.index("min_dist")
NEAR_FRAC = OUTCOME_FEATURE_NAMES.index("near_frac")
L = ShotDatasetLayout(); split = GameSplit.load(L.splits_json)
clips = load_clips(L.clips_csv); rims = load_rims(L.rims_json)

# 1. corte pelos arremessos de treino (ancorados no release)
train_d = []
for g in split.train:
    if g not in rims or not L.ball_path(g).exists():
        continue
    meta = GameTracks.load(L.tracks_path(g)); cache = BallDetections.load(L.ball_path(g))
    for c in clips:
        if c.game_id == g and c.label == LABEL_SHOT:
            train_d.append(outcome_features(ball_track(c, cache, rims[g].at(c.center_frame), meta.frame_size[0], meta.fps))[MIN_DIST])
train_d = np.array(train_d)
print(f"treino: {len(train_d)} arremessos, min_dist p50 {np.median(train_d):.1f} p90 {np.percentile(train_d, 90):.1f} "
      f"p95 {np.percentile(train_d, 95):.1f} p97 {np.percentile(train_d, 97):.1f}")
cut = float(np.percentile(train_d, 97))

detector = RFDETRDetector(weights_path="models/detector/rfdetr-m-basketball.pth", confidence=0.05)
out = {"cut_min_dist": cut}
for name in sys.argv[1:] or ["v3", "v6"]:
    model_path = f"models/shooting/shot_gbm_{name}.joblib"
    bundle = ShootingModelBundle.load(Path(model_path))
    refr = 45
    rows = []
    for g in split.val:
        tracks, events = model_events(L, g, Path(model_path), bundle, refr, 64)
        shots = [c for c in clips if c.game_id == g and c.label == LABEL_SHOT]
        m = match(events, shots, int(round(tracks.fps)))
        cache = BallDetections.load(L.ball_path(g))
        pseudo = [Clip(g, e.track_id, e.frame_id, e.frame_id - 30, e.frame_id + 30, source="model", label=LABEL_SHOT)
                  for e in events]
        need = set().union(*(set(shot_window(p, tracks.fps)) for p in pseudo)) if pseudo else set()
        if detect_frames(detector, tracks.video_path, need, cache):
            cache.save(L.ball_path(g))
        for i, p in enumerate(pseudo):
            f = outcome_features(ball_track(p, cache, rims[g], tracks.frame_size[0], tracks.fps))
            rows.append((g, i in m, f[MIN_DIST], f[NEAR_FRAC]))
        print(f"  {name} {g}: {len(events)} eventos, {len(m)} casam, {len(shots)} arremessos")
    n_shots = sum(1 for c in clips if c.game_id in split.val and c.label == LABEL_SHOT)
    tp = np.array([r[1] for r in rows]); d = np.array([r[2] for r in rows])

    def rep(keep):
        TP, FP = int((tp & keep).sum()), int((~tp & keep).sum())
        P = TP / max(TP + FP, 1); R = TP / n_shots
        return dict(tp=TP, fp=FP, precision=round(P, 3), recall=round(R, 3), f1=round(2 * P * R / max(P + R, 1e-9), 3))

    base = rep(np.ones(len(rows), bool)); gated = rep(d <= cut)
    print(f"{name} sem verificação: {base}")
    print(f"{name} com bola <= {cut:.1f} larguras do aro: {gated}")
    print(f"   min_dist dos TP: {np.round(np.sort(d[tp]), 1).tolist()}")
    print(f"   min_dist dos FP: {np.round(np.sort(d[~tp]), 1).tolist()}")
    out[name] = {"base": base, "gated": gated, "tp_min_dist": d[tp].round(2).tolist(), "fp_min_dist": d[~tp].round(2).tolist()}
Path("outputs/shooting/verify_events.json").write_text(json.dumps(out, indent=2) + "\n")
