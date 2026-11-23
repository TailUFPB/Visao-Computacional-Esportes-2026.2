"""Experimentos do modelo temporal (1D-CNN) com o mesmo protocolo do GBM.

Mesmas janelas rotuladas, mesma CV por jogo para escolher o limiar, mesma
avaliação por evento nos jogos de validação que scripts/shooting_experiments.py;
os resultados vão para o mesmo outputs/shooting/experiments.jsonl, então as
tabelas comparam os dois modelos lado a lado.

Pré-requisito: caches de features e de sequências dos jogos
(shooting_experiments.py cache ..., que monta os dois).

Uso:
    uv run python scripts/shooting_temporal.py run cnn cnn_v3games --seeds 3
    uv run python scripts/shooting_temporal.py save cnn_pw1_blend50_v3games models/shooting/shot_gbm_v6.joblib
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.core.console import silence_library_noise

silence_library_noise()

import numpy as np
from sklearn.model_selection import GroupKFold

from shooting_experiments import (
    ALL_TRAIN, NO_ES, SWEEP, V3_GAMES, V9_TRAIN, VAL_GAMES, choose_threshold, event_metrics, games_for, print_row, read_results,
    summarize,
)
from src.actions.shot_dataset import ShotDatasetLayout, load_clips
from src.actions.shot_dataset.feature_cache import GameFeatures, labeled_window_rows, load_game_features
from src.actions.ball_context import BALL_CHANNELS, ball_channels, ball_window_stats
from src.actions.shot_dataset.sequence_cache import GameSequences, load_game_sequences, slot_observations
from src.actions.shot_dataset.tracks import GameTracks
from src.actions.shot_dataset.training import EXIT_TO_ENTER_RATIO, make_gbm
from src.actions.learned_shooting_classifier import ShootingModelBundle
from src.actions.window_features import WindowFeatureBuilder
from src.actions.temporal_shooting_model import BlendedShootingModel, TemporalConfig, TemporalShootingModel

BASE: Dict[str, Any] = dict(train=ALL_TRAIN, cnn={}, blend=0.0, cnn_bag=1, jitter=3, negative_stride=3,
                            threshold="argmax_mid", refractory=45, folds=5, only_scored=False,
                            ball=False, gbm_ball=False)


def cfg(**changes: Any) -> Dict[str, Any]:
    out = dict(BASE)
    for key, value in changes.items():
        out[key] = (out[key] | value) if key == "cnn" else value
    return out


EXPERIMENTS: Dict[str, Dict[str, Any]] = {
    "cnn": cfg(),
    "cnn_v3games": cfg(train=V3_GAMES),
    "cnn_scored": cfg(only_scored=True),
    "cnn_nomirror": cfg(cnn={"mirror": False}),
    "cnn_e50": cfg(cnn={"epochs": 50}),
    "cnn_h128": cfg(cnn={"hidden": 128}),
    "cnn_drop5": cfg(cnn={"dropout": 0.5, "weight_decay": 1e-2}),
    "cnn_pw5": cfg(cnn={"pos_weight": 5.0}),
    "cnn_pw1": cfg(cnn={"pos_weight": 1.0}),
    "cnn_pw1_v3games": cfg(train=V3_GAMES, cnn={"pos_weight": 1.0}),
    "cnn_pw1_blend50": cfg(cnn={"pos_weight": 1.0}, blend=0.5),
    "cnn_pw1_blend50_v3games": cfg(train=V3_GAMES, cnn={"pos_weight": 1.0}, blend=0.5),
    "cnn_pw1_blend50_v9train": cfg(train=V9_TRAIN, cnn={"pos_weight": 1.0}, blend=0.5),
    "cnn_pw1_blend30_v3games": cfg(train=V3_GAMES, cnn={"pos_weight": 1.0}, blend=0.3),
    "cnn_pw1_blend70_v3games": cfg(train=V3_GAMES, cnn={"pos_weight": 1.0}, blend=0.7),
    "cnn3_pw1_blend50_v3games": cfg(train=V3_GAMES, cnn={"pos_weight": 1.0}, blend=0.5, cnn_bag=3),
    "cnn3_pw1_blend50": cfg(cnn={"pos_weight": 1.0}, blend=0.5, cnn_bag=3),
    "blend50_e50_v3games": cfg(train=V3_GAMES, cnn={"pos_weight": 1.0, "epochs": 50}, blend=0.5),
    "blend50_h128_v3games": cfg(train=V3_GAMES, cnn={"pos_weight": 1.0, "hidden": 128}, blend=0.5),
    "blend50_drop5_v3games": cfg(train=V3_GAMES, cnn={"pos_weight": 1.0, "dropout": 0.5, "weight_decay": 1e-2},
                                 blend=0.5),
    "cnn_stride6": cfg(negative_stride=6),
    # contexto da bola (ball_context.py): canais por frame na CNN e/ou estatísticas no GBM
    "ball_pw1_v3games": cfg(train=V3_GAMES, cnn={"pos_weight": 1.0}, ball=True),
    "ball_pw1_blend50_v3games": cfg(train=V3_GAMES, cnn={"pos_weight": 1.0}, blend=0.5, ball=True),
    "ball_gbmball_blend50_v3games": cfg(train=V3_GAMES, cnn={"pos_weight": 1.0}, blend=0.5, ball=True,
                                        gbm_ball=True),
    "gbmball_blend50_v3games": cfg(train=V3_GAMES, cnn={"pos_weight": 1.0}, blend=0.5, gbm_ball=True),
    "ball_pw1_blend50": cfg(cnn={"pos_weight": 1.0}, blend=0.5, ball=True),
    "ball_gbmball_blend50": cfg(cnn={"pos_weight": 1.0}, blend=0.5, ball=True, gbm_ball=True),
    # média das probabilidades com o GBM (sem early stopping)
    "cnn_blend50": cfg(blend=0.5),
    "cnn_blend50_v3games": cfg(train=V3_GAMES, blend=0.5),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset-dir", type=Path, default=ShotDatasetLayout().root)
    parser.add_argument("--window", type=int, default=30)
    parser.add_argument("--min-crop-height", type=int, default=64)
    parser.add_argument("--tolerance", type=float, default=1.0)
    parser.add_argument("--output", type=Path, default=Path("outputs/shooting/experiments.jsonl"))
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list")
    run = sub.add_parser("run")
    run.add_argument("names", nargs="+")
    run.add_argument("--seeds", type=int, default=3)
    run.add_argument("--force", action="store_true")
    save = sub.add_parser("save", help="Treina um experimento com blend (uma seed) e salva o bundle.")
    save.add_argument("name")
    save.add_argument("output", type=Path)
    save.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def gbm_features(gf: GameFeatures, gs: GameSequences, ks: np.ndarray, gbm_ball: bool) -> np.ndarray:
    """Features do GBM das janelas `ks`; com gbm_ball, + estatísticas da bola na janela."""
    if not gbm_ball:
        return gf.X[ks]
    return np.concatenate([gf.X[ks], ball_window_stats(gs.ball[gs.windows[ks]])], axis=1)


class Scorer:
    """Pontua um jogo inteiro (só as janelas que passam nos guards) com CNN e, opcionalmente, GBM."""

    def __init__(self, cnn: TemporalShootingModel, gbm=None, blend: float = 0.0, gbm_ball: bool = False,
                 chunk: int = 8192):
        self.cnn, self.gbm, self.blend, self.gbm_ball, self.chunk = cnn, gbm, blend, gbm_ball, chunk

    def __call__(self, gf: GameFeatures, gs: GameSequences):
        def predict(ks: np.ndarray) -> np.ndarray:
            probs = np.concatenate([self.cnn.predict_proba(gs.tensors(ks[i:i + self.chunk]))[:, 1]
                                    for i in range(0, len(ks), self.chunk)])
            if self.gbm is not None and self.blend > 0:
                Xg = gbm_features(gf, gs, ks, self.gbm_ball)
                probs = (1 - self.blend) * probs + self.blend * self.gbm.predict_proba(Xg)[:, 1]
            return probs
        return gf.score_with(predict)


class CnnEnsemble:
    """Média de várias CNNs treinadas com seeds diferentes."""

    def __init__(self, models: List[TemporalShootingModel]):
        self.models = models
        self.history = models[0].history

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return np.mean([m.predict_proba(X) for m in self.models], axis=0)


class LazySequences:
    """Lê o cache de sequências de um jogo a cada acesso, sem guardar: um jogo na memória por vez.

    `ball` (por jogo, canais da bola por slot) fica em memória: é pequeno.
    `use_ball` liga os canais da bola no tensor da CNN.
    """

    def __init__(self, layout: ShotDatasetLayout, window: int, min_crop_height: int,
                 ball: Dict[str, np.ndarray]):
        self.layout, self.window, self.min_crop_height, self.ball = layout, window, min_crop_height, ball
        self.use_ball = False

    def __getitem__(self, game_id: str) -> GameSequences:
        gs = load_game_sequences(self.layout, game_id, self.window, self.min_crop_height, build=False)
        gs.ball = self.ball[game_id]
        if self.use_ball:
            gs.extra = gs.ball
        return gs


def load_ball(layout: ShotDatasetLayout, feats: Dict[str, GameFeatures]) -> Dict[str, np.ndarray]:
    """Canais da bola por slot do cache de sequências, para cada jogo (um GameTracks por vez)."""
    out = {}
    for game_id, gf in feats.items():
        t = GameTracks.load(layout.tracks_path(game_id))
        channels = ball_channels(t.frame_ids, t.boxes, t.confidences, t.class_ids, t.keypoints)
        out[game_id] = channels[slot_observations(t.frame_ids, gf.evaluated)]
        del t
    return out


def run_seed(config: Dict[str, Any], seed: int, feats: Dict[str, GameFeatures], seqs: LazySequences,
             clips, args: argparse.Namespace, return_scorer: bool = False):
    seqs.use_ball = config["ball"]
    gbm_ball = config["gbm_ball"]
    labeled = labeled_window_rows(feats, clips, config["train"], args.window, config["jitter"],
                                  config["negative_stride"], config["only_scored"])
    X = np.concatenate([seqs[g].tensors(labeled.rows[labeled.groups == g]) for g in config["train"]
                        if (labeled.groups == g).any()])
    Xg = np.concatenate([gbm_features(feats[g], seqs[g], labeled.rows[labeled.groups == g], gbm_ball)
                         for g in config["train"] if (labeled.groups == g).any()])
    games = [g for g in config["train"] if (labeled.groups == g).any()]
    groups = np.concatenate([labeled.groups[labeled.groups == g] for g in games])
    y = np.concatenate([labeled.y[labeled.groups == g] for g in games])
    cnn_cfg = TemporalConfig(**config["cnn"], extra_channels=list(BALL_CHANNELS) if config["ball"] else [])
    blend, refractory = config["blend"], config["refractory"]

    def fit(idx):
        n = config.get("cnn_bag", 1)
        cnns = [TemporalShootingModel(cnn_cfg).fit(X[idx], y[idx], seed=seed * 100 + j) for j in range(n)]
        cnn = cnns[0] if n == 1 else CnnEnsemble(cnns)
        gbm = make_gbm(seed, **NO_ES).fit(Xg[idx], y[idx]) if blend > 0 else None
        return Scorer(cnn, gbm, blend, gbm_ball)

    oof = []
    for train_idx, test_idx in GroupKFold(n_splits=min(config["folds"], len(games))).split(X, y, groups):
        scorer = fit(train_idx)
        for g in np.unique(groups[test_idx]):
            oof.append((feats[g], scorer(feats[g], seqs[g])))
    cv_sweep = [event_metrics(oof, clips, float(e), float(e * EXIT_TO_ENTER_RATIO), args.tolerance, refractory)
                for e in SWEEP]
    i = choose_threshold(np.array([m.f1 for m in cv_sweep]), config["threshold"])
    enter = float(SWEEP[i])
    exit_ = round(enter * EXIT_TO_ENTER_RATIO, 4)

    scorer = fit(np.arange(len(y)))
    val_scored = [(feats[g], scorer(feats[g], seqs[g])) for g in VAL_GAMES]
    val = event_metrics(val_scored, clips, enter, exit_, args.tolerance, refractory)
    val_sweep = [event_metrics(val_scored, clips, float(e), float(e * EXIT_TO_ENTER_RATIO), args.tolerance,
                               refractory) for e in SWEEP]
    result = {"seed": seed, "enter": enter, "cv": cv_sweep[i].as_dict(), "val": val.as_dict(),
              "val_best_f1": max(m.f1 for m in val_sweep), "n_windows": int(len(y)), "n_positive": int(y.sum()),
              "loss": [round(h, 4) for h in scorer.cnn.history]}
    return (result, scorer) if return_scorer else result


def save_bundle(name: str, config: Dict[str, Any], result: Dict[str, Any], scorer: Scorer,
                args: argparse.Namespace) -> None:
    if scorer.gbm is None or config.get("cnn_bag", 1) != 1:
        raise SystemExit("save: só experimentos com blend > 0 e uma CNN (cnn_bag=1)")
    enter = result["enter"]
    metadata = {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "kind": "cnn+gbm",
        "experiment": name,
        "seed": args.seed,
        "blend_gbm": config["blend"],
        "cnn": vars(scorer.cnn.config),
        "gbm": "make_gbm(seed, early_stopping=False)",
        "train_games": list(config["train"]),
        "val_games": list(VAL_GAMES),
        "n_windows": result["n_windows"],
        "n_positive": result["n_positive"],
        "cv_events": result["cv"],
        "val_events_cache": result["val"],
        "threshold_rule": config["threshold"],
    }
    ShootingModelBundle(
        model=BlendedShootingModel(gbm=scorer.gbm, cnn=scorer.cnn, blend=config["blend"]),
        feature_names=list(WindowFeatureBuilder().feature_names),
        window_size=args.window,
        enter_score=enter,
        exit_score=round(enter * EXIT_TO_ENTER_RATIO, 4),
        metadata=metadata,
        refractory_frames=config["refractory"],
    ).save(args.output)
    args.output.with_suffix(".json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n")
    print(f"modelo salvo em {args.output} (+ {args.output.with_suffix('.json').name})")


def main() -> int:
    args = parse_args()
    layout = ShotDatasetLayout(args.dataset_dir)
    done = read_results(args.output)
    if args.command == "list":
        for name in EXPERIMENTS:
            print_row(done[name]) if name in done else print(f"{name:<22} (não rodado)")
        return 0
    names = [args.name] if args.command == "save" else args.names
    unknown = set(names) - set(EXPERIMENTS)
    if unknown:
        print(f"ERROR: experimentos desconhecidos: {sorted(unknown)}", file=sys.stderr)
        return 1

    clips = load_clips(layout.clips_csv)
    games = games_for(EXPERIMENTS[n] for n in names)
    feats = {g: load_game_features(layout, g, args.window, args.min_crop_height, build=False) for g in games}
    seqs = LazySequences(layout, args.window, args.min_crop_height, load_ball(layout, feats))
    if args.command == "save":
        result, scorer = run_seed(EXPERIMENTS[args.name], args.seed, feats, seqs, clips, args, return_scorer=True)
        print(f"   {args.name} seed {args.seed}: CV F1 {result['cv']['f1']:.3f}  val F1 {result['val']['f1']:.3f} "
              f"enter {result['enter']}", flush=True)
        save_bundle(args.name, EXPERIMENTS[args.name], result, scorer, args)
        return 0
    for name in args.names:
        if name in done and not args.force:
            print_row(done[name])
            continue
        t0 = time.time()
        runs: List[Dict[str, Any]] = []
        for seed in range(args.seeds):
            runs.append(run_seed(EXPERIMENTS[name], seed, feats, seqs, clips, args))
            r = runs[-1]
            print(f"   {name} seed {seed}: CV F1 {r['cv']['f1']:.3f}  val F1 {r['val']['f1']:.3f} "
                  f"(teto {r['val_best_f1']:.3f}) enter {r['enter']}", flush=True)
        result = summarize(name, EXPERIMENTS[name], runs) | {"model": "cnn"}
        with args.output.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(result, ensure_ascii=False) + "\n")
        print_row(result)
        print(f"{'':<22} [{time.time() - t0:.0f} s]", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
