"""Experimentos do modelo de arremesso sobre o cache de features (rápidos).

Cada experimento é uma configuração (jogos de treino, hiperparâmetros do GBM,
amostragem de janelas, escolha do limiar), rodada com várias seeds. Para
cada seed:

- CV por jogo nos jogos de TREINO (GroupKFold, como train_shooting_model.py):
  cada jogo é pontuado inteiro pelo modelo do fold que não o viu, o limiar
  é escolhido pelo F1 por evento desses jogos. É a métrica de SELEÇÃO.
- Modelo final em todos os jogos de treino, avaliado nos jogos de VALIDAÇÃO
  no limiar escolhido. Só para conferir: não entra na escolha.

Média e desvio entre seeds vão para outputs/shooting/experiments.jsonl (uma
linha por experimento, gravada ao terminar).

Uso:
    uv run python scripts/shooting_experiments.py cache LPB1_Jogo1        # features + sequências (v6), um jogo por processo
    uv run python scripts/shooting_experiments.py list
    uv run python scripts/shooting_experiments.py run base no_es
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Sequence, Tuple

# scripts/ esta fora do PYTHONPATH default — adiciona a raiz do projeto.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.core.console import silence_library_noise

silence_library_noise()

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from src.actions.shot_dataset import EventMetrics, ShotDatasetLayout, detect_events, load_clips, match_events
from src.actions.shot_dataset.feature_cache import GameFeatures, load_game_features, window_dataset_from_cache
from src.actions.shot_dataset.sequence_cache import load_game_sequences
from src.actions.shot_dataset.training import EVENT_SWEEP, EXIT_TO_ENTER_RATIO, make_gbm

# A faixa do treino para em 0,95; com class_weight=balanced o ótimo pode ficar acima.
SWEEP = np.concatenate([EVENT_SWEEP, [0.97, 0.98, 0.99]])

V3_GAMES = ["LPB1_Jogo1", "LPB1_Jogo2", "LPB1_Jogo3", "LPB1_Jogo13", "LPB1_Jogo15", "LPB3_Jogo1"]
NEW_GAMES = ["LPB1_Jogo5", "LPB1_Jogo7", "LPB1_Jogo8", "LPB1_Jogo9"]
ALL_TRAIN = V3_GAMES + NEW_GAMES
# Treino do splits.json do dataset v9 (Drive, 04/11); NEW_GAMES não existem nele.
V9_TRAIN = ["LPB1_Jogo1", "LPB1_Jogo2", "LPB1_Jogo3", "LPB1_Jogo13", "LPB1_Jogo14", "LPB1_Jogo15", "LPB3_Jogo1",
            "LPB3_Jogo5a", "LPB3_Jogo5b", "LPB3_Jogo6a", "LPB3_Jogo8"]
VAL_GAMES = ["LPB1_Jogo4", "LPB1_Jogo11", "LPB1_Jogo12", "LPB1_Jogo16"]

BASE: Dict[str, Any] = dict(train=ALL_TRAIN, gbm={}, jitter=3, negative_stride=3, threshold="argmax_mid",
                            refractory=45, folds=5, only_scored=False)


def cfg(**changes: Any) -> Dict[str, Any]:
    out = dict(BASE)
    for key, value in changes.items():
        out[key] = (out[key] | value) if key == "gbm" else value
    return out


NO_ES = {"early_stopping": False}
EXPERIMENTS: Dict[str, Dict[str, Any]] = {
    # 1. estabilidade e dados
    "base": cfg(),
    "base_v3games": cfg(train=V3_GAMES),
    "no_es": cfg(gbm=NO_ES),
    "no_es_v3games": cfg(train=V3_GAMES, gbm=NO_ES),
    # 2. limiar
    "no_es_smooth": cfg(gbm=NO_ES, threshold="smooth"),
    # 3. hiperparâmetros (sem early stopping)
    "no_es_iter150": cfg(gbm=NO_ES | {"max_iter": 150}),
    "no_es_iter600_lr03": cfg(gbm=NO_ES | {"max_iter": 600, "learning_rate": 0.03}),
    "no_es_leaf7": cfg(gbm=NO_ES | {"max_leaf_nodes": 7}),
    "no_es_leaf31": cfg(gbm=NO_ES | {"max_leaf_nodes": 31}),
    "no_es_l2_5": cfg(gbm=NO_ES | {"l2_regularization": 5.0}),
    "no_es_minleaf40": cfg(gbm=NO_ES | {"min_samples_leaf": 40}),
    "no_es_noweight": cfg(gbm=NO_ES | {"class_weight": None}),
    "no_es_stride6": cfg(gbm=NO_ES, negative_stride=6),
    "no_es_jitter5": cfg(gbm=NO_ES, jitter=5),
    # 4. treinar só com as janelas que o classificador pontua (guards da inferência)
    "scored": cfg(gbm=NO_ES, only_scored=True),
    "scored_v3games": cfg(train=V3_GAMES, gbm=NO_ES, only_scored=True),
    "scored_smooth": cfg(gbm=NO_ES, only_scored=True, threshold="smooth"),
    "scored_leaf7": cfg(gbm=NO_ES | {"max_leaf_nodes": 7}, only_scored=True),
    "scored_leaf31": cfg(gbm=NO_ES | {"max_leaf_nodes": 31}, only_scored=True),
    "scored_l2_5": cfg(gbm=NO_ES | {"l2_regularization": 5.0}, only_scored=True),
    "scored_minleaf40": cfg(gbm=NO_ES | {"min_samples_leaf": 40}, only_scored=True),
    "scored_iter600_lr03": cfg(gbm=NO_ES | {"max_iter": 600, "learning_rate": 0.03}, only_scored=True),
    "scored_noweight": cfg(gbm=NO_ES | {"class_weight": None}, only_scored=True),
    "scored_jitter5": cfg(gbm=NO_ES, jitter=5, only_scored=True),
    "scored_stride6": cfg(gbm=NO_ES, negative_stride=6, only_scored=True),
    # 5. pós-processamento temporal e bagging
    "smooth3": cfg(gbm=NO_ES, smooth=3),
    "smooth5": cfg(gbm=NO_ES, smooth=5),
    "smooth9": cfg(gbm=NO_ES, smooth=9),
    "smooth5_v3games": cfg(train=V3_GAMES, gbm=NO_ES, smooth=5),
    "bag5": cfg(bag=5),
    "bag5_v3games": cfg(train=V3_GAMES, bag=5),
    "bag5_smooth5": cfg(bag=5, smooth=5),
    # 6. qual jogo novo atrapalha: v3 + um jogo de cada vez
    **{f"v3_plus_{g.split('_')[1].lower()}": cfg(train=V3_GAMES + [g], gbm=NO_ES) for g in NEW_GAMES},
    "v3_plus_5_7": cfg(train=V3_GAMES + ["LPB1_Jogo5", "LPB1_Jogo7"], gbm=NO_ES),
    "v3_plus_8_9": cfg(train=V3_GAMES + ["LPB1_Jogo8", "LPB1_Jogo9"], gbm=NO_ES),
}


def games_for(configs) -> List[str]:
    """Jogos de treino dos experimentos pedidos mais os de validação: só eles precisam de cache.

    Carregar todos os jogos conhecidos obrigava a ter o cache de jogos que o experimento nem usa.
    """
    return list(dict.fromkeys([g for c in configs for g in c["train"]] + VAL_GAMES))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset-dir", type=Path, default=ShotDatasetLayout().root)
    parser.add_argument("--window", type=int, default=30)
    parser.add_argument("--min-crop-height", type=int, default=64)
    parser.add_argument("--tolerance", type=float, default=1.0)
    parser.add_argument("--output", type=Path, default=Path("outputs/shooting/experiments.jsonl"))
    sub = parser.add_subparsers(dest="command", required=True)
    cache = sub.add_parser("cache", help="monta o cache de features (um replay por jogo)")
    cache.add_argument("games", nargs="+")
    sub.add_parser("list", help="lista os experimentos e os resultados já gravados")
    run = sub.add_parser("run", help="roda experimentos (pula os já gravados, a menos de --force)")
    run.add_argument("names", nargs="+")
    run.add_argument("--seeds", type=int, default=5)
    run.add_argument("--force", action="store_true")
    return parser.parse_args()


def event_metrics(scored: Sequence[Tuple[GameFeatures, Any]], clips, enter: float, exit_: float,
                  tolerance_s: float, refractory: int) -> EventMetrics:
    total = EventMetrics()
    for gf, replay in scored:
        m = match_events(detect_events(gf, replay, enter, exit_, refractory_frames=refractory),
                         [c for c in clips if c.game_id == gf.game_id],
                         tolerance_frames=int(round(tolerance_s * gf.fps)))
        total.tp, total.fn = total.tp + m.tp, total.fn + m.fn
        total.fp_confirmed += m.fp_confirmed
        total.fp_unlabeled += m.fp_unlabeled
        total.ignored += m.ignored
    return total


def choose_threshold(f1s: np.ndarray, how: str) -> int:
    """Índice do limiar em SWEEP.

    argmax_mid: o de tune_event_threshold (meio da faixa empatada no máximo).
    smooth: máximo do F1 suavizado (média com os vizinhos), menos sensível a
    um pico isolado da curva.
    """
    if how == "smooth":
        f1s = np.convolve(np.pad(f1s, 1, mode="edge"), np.ones(3) / 3, mode="valid")
    best = np.flatnonzero(f1s >= f1s.max() - 1e-9)
    return int(best[len(best) // 2])


class BaggedGBM:
    """Média de `n` GBMs com seeds diferentes (cada um com seu sorteio de early stopping)."""

    def __init__(self, n: int, seed: int, **params: Any):
        self.models = [make_gbm(seed * 100 + j, **params) for j in range(n)]

    def fit(self, X: np.ndarray, y: np.ndarray) -> "BaggedGBM":
        for m in self.models:
            m.fit(X, y)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return np.mean([m.predict_proba(X) for m in self.models], axis=0)


def fit_model(config: Dict[str, Any], seed: int, X: np.ndarray, y: np.ndarray):
    bag = config.get("bag", 1)
    model = BaggedGBM(bag, seed, **config["gbm"]) if bag > 1 else make_gbm(seed, **config["gbm"])
    return model.fit(X, y)


def score_game(gf: GameFeatures, model, smooth: int = 1):
    """Scores do jogo; smooth > 1 = média dos últimos `smooth` scores avaliados do track (causal)."""
    replay = gf.score(model)
    if smooth > 1:
        idx = np.flatnonzero(replay.evaluated)
        df = pd.DataFrame({"i": idx, "t": gf.track_ids[idx], "f": gf.frame_ids[idx], "s": replay.scores[idx]})
        df = df.sort_values(["t", "f"], kind="stable")
        df["s"] = df.groupby("t")["s"].transform(lambda x: x.rolling(smooth, min_periods=1).mean())
        replay.scores[df["i"].to_numpy()] = df["s"].to_numpy(dtype=np.float32)
    return replay


def run_seed(config: Dict[str, Any], seed: int, cache: Dict[str, GameFeatures], clips,
             args: argparse.Namespace) -> Dict[str, Any]:
    ds = window_dataset_from_cache(cache, clips, config["train"], args.window,
                                   jitter_frames=config["jitter"], negative_stride=config["negative_stride"],
                                   only_scored=config.get("only_scored", False))
    refractory = config["refractory"]
    smooth = config.get("smooth", 1)

    # CV por jogo: cada jogo de treino pontuado pelo modelo que não o viu
    oof_scored = []
    for train_idx, test_idx in GroupKFold(n_splits=min(config["folds"], len(set(ds.groups)))).split(
            ds.X, ds.y, ds.groups):
        model = fit_model(config, seed, ds.X[train_idx], ds.y[train_idx])
        for game in np.unique(ds.groups[test_idx]):
            oof_scored.append((cache[game], score_game(cache[game], model, smooth)))
    cv_sweep = [event_metrics(oof_scored, clips, float(e), float(e * EXIT_TO_ENTER_RATIO),
                              args.tolerance, refractory) for e in SWEEP]
    i = choose_threshold(np.array([m.f1 for m in cv_sweep]), config["threshold"])
    enter = float(SWEEP[i])
    exit_ = round(enter * EXIT_TO_ENTER_RATIO, 4)

    model = fit_model(config, seed, ds.X, ds.y)
    val_scored = [(cache[g], score_game(cache[g], model, smooth)) for g in VAL_GAMES]
    val = event_metrics(val_scored, clips, enter, exit_, args.tolerance, refractory)
    val_sweep = [event_metrics(val_scored, clips, float(e), float(e * EXIT_TO_ENTER_RATIO),
                               args.tolerance, refractory) for e in SWEEP]
    return {"seed": seed, "enter": enter, "cv": cv_sweep[i].as_dict(), "val": val.as_dict(),
            "val_best_f1": max(m.f1 for m in val_sweep), "n_windows": int(len(ds.y)),
            "n_positive": int(ds.y.sum()), "n_iter": int(getattr(model, "n_iter_", 0))}


def summarize(name: str, config: Dict[str, Any], runs: List[Dict[str, Any]]) -> Dict[str, Any]:
    def stat(get: Callable[[Dict[str, Any]], float]) -> Dict[str, float]:
        values = np.array([get(r) for r in runs], dtype=float)
        return {"mean": round(float(values.mean()), 4), "std": round(float(values.std()), 4)}

    return {
        "name": name, "config": config, "seeds": len(runs),
        "cv_f1": stat(lambda r: r["cv"]["f1"]),
        "val_f1": stat(lambda r: r["val"]["f1"]),
        "val_precision": stat(lambda r: r["val"]["precision"]),
        "val_recall": stat(lambda r: r["val"]["recall"]),
        "enter": stat(lambda r: r["enter"]),
        "runs": runs,
    }


def read_results(path: Path) -> Dict[str, Dict[str, Any]]:
    if not path.exists():
        return {}
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return {r["name"]: r for r in rows}


def print_row(r: Dict[str, Any]) -> None:
    f = lambda s: f"{s['mean']:.3f}±{s['std']:.3f}"
    print(f"{r['name']:<22} CV F1 {f(r['cv_f1'])}  val F1 {f(r['val_f1'])}  "
          f"P {f(r['val_precision'])}  R {f(r['val_recall'])}  enter {f(r['enter'])}", flush=True)


def main() -> int:
    args = parse_args()
    layout = ShotDatasetLayout(args.dataset_dir)

    if args.command == "cache":
        for game in args.games:
            t0 = time.time()
            gf = load_game_features(layout, game, args.window, args.min_crop_height)
            # O modelo temporal (v6, shooting_temporal.py) também lê o cache de sequências.
            load_game_sequences(layout, game, args.window, args.min_crop_height)
            print(f"[*] {game}: {len(gf.rows)} janelas completas, {int(gf.passes.sum())} passam no filtro "
                  f"[{time.time() - t0:.0f} s]", flush=True)
        return 0

    done = read_results(args.output)
    if args.command == "list":
        for name in EXPERIMENTS:
            if name in done:
                print_row(done[name])
            else:
                print(f"{name:<22} (não rodado)")
        return 0

    unknown = set(args.names) - set(EXPERIMENTS)
    if unknown:
        print(f"ERROR: experimentos desconhecidos: {sorted(unknown)}", file=sys.stderr)
        return 1
    clips = load_clips(layout.clips_csv)
    cache = {g: load_game_features(layout, g, args.window, args.min_crop_height, build=False)
             for g in games_for(EXPERIMENTS[n] for n in args.names)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for name in args.names:
        if name in done and not args.force:
            print_row(done[name])
            continue
        t0 = time.time()
        runs = [run_seed(EXPERIMENTS[name], seed, cache, clips, args) for seed in range(args.seeds)]
        result = summarize(name, EXPERIMENTS[name], runs)
        with args.output.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(result, ensure_ascii=False) + "\n")
        print_row(result)
        print(f"{'':<22} [{time.time() - t0:.0f} s]", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
