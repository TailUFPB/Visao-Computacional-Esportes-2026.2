"""Validação cruzada por jogo do acerto/erro, com intervalo de confiança e curva de aprendizado.

Cada jogo é testado uma vez, com o modelo treinado em todos os outros
(leave-one-game-out): a avaliação usa os arremessos de treino e validação
do splits.json. Os jogos de teste final ficam de fora. Os parâmetros das regras são escolhidos
em cada rodada só nos jogos de treino daquela rodada.

- Intervalo de confiança de 95%: bootstrap por jogo (sorteia jogos inteiros
  com reposição), porque arremessos do mesmo jogo não são independentes.
- Curva de aprendizado: treina o GBM bola + rede + fluxo com 2, 4, ... jogos
  sorteados e testa no jogo que ficou de fora. Se a curva ainda sobe no
  fim, mais jogos de treino devem ajudar.

Uso:
    uv run python scripts/cv_shot_outcome.py
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

# scripts/ esta fora do PYTHONPATH default — adiciona a raiz do projeto.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score

from src.actions.shot_dataset import GameSplit, ShotDatasetLayout, best_threshold, load_clips, load_outcome_features
from src.actions.shot_dataset.outcome import (
    OUTCOME_THRESHOLD,
    classification_report,
    labels,
    make_outcome_gbm,
    outcome_features,
    passes_through,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_shot_outcome import TRAJECTORY_SWEEP, load_tracks, net_features  # noqa: E402
from eval_shot_types import parse_groups  # noqa: E402

METHODS = ["sempre erro", "regra trajetória", "regra da rede", "GBM bola", "GBM bola + rede + fluxo"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset-dir", type=Path, default=ShotDatasetLayout().root)
    parser.add_argument("--out", type=Path, default=Path("outputs/shooting/cv_outcome.json"))
    parser.add_argument("--plot", type=Path, default=Path("outputs/shooting/AAacerto_curva_aprendizado.png"))
    parser.add_argument("--repeats", type=int, default=20, help="Sorteios de jogos por ponto da curva.")
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--group", action="append", default=[], metavar="NOME=G1,G2",
                        help="Também mostra a acurácia somada nesses jogos (repetível).")
    return parser.parse_args()


def predict(method: str, tr: np.ndarray, te: np.ndarray, data: dict, seed: int) -> np.ndarray:
    """Previsões (bool) de um método para os índices te, ajustado nos índices tr."""
    y = data["y"]
    if method == "sempre erro":
        return np.zeros(len(te), bool)
    if method == "regra trajetória":
        tracks = data["tracks"]
        best = max(TRAJECTORY_SWEEP, key=lambda r: (np.mean([passes_through(tracks[i], r) == y[i] for i in tr]),))
        return np.array([passes_through(tracks[i], best) for i in te])
    if method == "regra da rede":
        threshold, _ = best_threshold(data["net"][tr, 0], y[tr])
        return data["net"][te, 0] >= threshold
    x = data["ball"] if method == "GBM bola" else data["all"]
    model = make_outcome_gbm(seed).fit(x[tr], y[tr])
    return model.predict_proba(x[te])[:, 1] >= OUTCOME_THRESHOLD


def scores_all(tr: np.ndarray, te: np.ndarray, data: dict, seed: int) -> np.ndarray:
    return make_outcome_gbm(seed).fit(data["all"][tr], data["y"][tr]).predict_proba(data["all"][te])[:, 1]


def bootstrap_ci(games: np.ndarray, y: np.ndarray, pred: np.ndarray, n: int, rng) -> dict:
    """IC de 95% da acurácia e do F1 de make, sorteando jogos inteiros."""
    unique = np.unique(games)
    idx_by_game = {g: np.flatnonzero(games == g) for g in unique}
    accs, f1s = [], []
    for _ in range(n):
        idx = np.concatenate([idx_by_game[g] for g in rng.choice(unique, len(unique), replace=True)])
        r = classification_report(y[idx], pred[idx])
        accs.append(r["accuracy"]); f1s.append(r["f1_make"])
    q = lambda v: [round(float(np.percentile(v, 2.5)), 3), round(float(np.percentile(v, 97.5)), 3)]
    return {"accuracy_ci95": q(accs), "f1_make_ci95": q(f1s)}


def subset_accuracy(keys: np.ndarray, y: np.ndarray, pred: np.ndarray, title: str) -> dict:
    """Acurácia do GBM bola + rede + fluxo em cada valor de `keys` (tipo de arremesso, grupo de jogos)."""
    out = {}
    print(f"\n{title +' (GBM bola + rede + fluxo)':<36}{'n':>5}{'acurácia':>10}{'FG% real':>10}{'FG% prev':>10}")
    for key in sorted(set(keys)):
        m = keys == key
        out[str(key)] = {"n": int(m.sum()), "accuracy": round(float((pred[m] == y[m]).mean()), 3),
                         "fg_real": round(float(y[m].mean()), 3), "fg_pred": round(float(pred[m].mean()), 3)}
        r = out[str(key)]
        print(f"{key:<36}{r['n']:>5}{r['accuracy']:>10.2f}{r['fg_real']:>10.0%}{r['fg_pred']:>10.0%}")
    return out


def main() -> int:
    args = parse_args()
    layout = ShotDatasetLayout(args.dataset_dir)
    clips = load_clips(layout.clips_csv)
    split = GameSplit.load(layout.splits_json)
    all_games = sorted(set(split.train) | set(split.val))
    chosen, tracks, skipped = load_tracks(layout, clips, all_games)
    if skipped:
        print(f"[!] sem aro ou cache de bola (fora): {skipped}")
    net = net_features(chosen, load_outcome_features(layout.outcome_features_csv))
    ball = np.stack([outcome_features(t) for t in tracks])
    data = {"y": labels(chosen), "tracks": tracks, "net": net, "ball": ball, "all": np.hstack([ball, net])}
    games = np.array([c.game_id for c in chosen])
    unique = sorted(set(games))
    y = data["y"]
    print(f"[*] {len(y)} arremessos em {len(unique)} jogos ({y.mean():.0%} acertos)")

    # ----- validação cruzada deixando um jogo de fora -----
    preds = {m: np.zeros(len(y), bool) for m in METHODS}
    scores = np.zeros(len(y))
    for g in unique:
        te, tr = np.flatnonzero(games == g), np.flatnonzero(games != g)
        for m in METHODS:
            preds[m][te] = predict(m, tr, te, data, args.seed)
        scores[te] = scores_all(tr, te, data, args.seed)

    rng = np.random.default_rng(args.seed)
    report = {"n": int(len(y)), "games": unique, "methods": {}}
    print(f"\n{'método':<26}{'acurácia':>9}{'IC 95%':>16}{'F1 make':>9}{'IC 95%':>16}")
    for m in METHODS:
        r = classification_report(y, preds[m])
        ci = bootstrap_ci(games, y, preds[m], args.bootstrap, rng)
        r.update(ci)
        r["by_game_accuracy"] = {g: round(float((preds[m][games == g] == y[games == g]).mean()), 3) for g in unique}
        report["methods"][m] = r
        print(f"{m:<26}{r['accuracy']:>9.2f}{str(ci['accuracy_ci95']):>16}{r['f1_make']:>9.2f}{str(ci['f1_make_ci95']):>16}")
    report["methods"]["GBM bola + rede + fluxo"]["auc"] = round(float(roc_auc_score(y, scores)), 4)
    print(f"\n[*] AUC do GBM bola + rede + fluxo: {roc_auc_score(y, scores):.3f}")
    print(f"\n{'acurácia por jogo':<16}" + "".join(f"{m[:14]:>16}" for m in METHODS[1:]) + "   n   FG% real")
    for g in unique:
        n_g = int((games == g).sum())
        print(f"{g:<16}" + "".join(f"{report['methods'][m]['by_game_accuracy'][g]:>16.2f}" for m in METHODS[1:])
              + f"{n_g:>5}   {y[games == g].mean():.0%}")

    best = preds["GBM bola + rede + fluxo"]
    report["by_type"] = subset_accuracy(np.array([c.shot_type or "sem tipo" for c in chosen]), y, best, "tipo")
    groups = parse_groups(args.group)
    if groups:
        names = np.array([next((n for n, gs in groups.items() if g in gs), "outros") for g in games])
        report["by_group"] = subset_accuracy(names, y, best, "grupo")

    # ----- curva de aprendizado -----
    sizes = list(range(2, len(unique), 2)) + ([len(unique) - 1] if (len(unique) - 1) % 2 else [])
    curve = []
    for k in sizes:
        accs, aucs_y, aucs_p = [], [], []
        for g in unique:
            others = [o for o in unique if o != g]
            te = np.flatnonzero(games == g)
            combos = list(itertools.combinations(others, k))
            picks = [combos[i] for i in rng.choice(len(combos), min(args.repeats, len(combos)), replace=False)]
            for pick in picks:
                tr = np.flatnonzero(np.isin(games, pick))
                if y[tr].all() or not y[tr].any():
                    continue
                s = scores_all(tr, te, data, args.seed)
                accs.append(((s >= OUTCOME_THRESHOLD) == y[te]).mean())
                aucs_y.append(y[te]); aucs_p.append(s)
        acc = float(np.mean(accs))
        se = float(np.std(accs) / np.sqrt(len(accs)))
        curve.append({"train_games": k, "accuracy": round(acc, 4), "se": round(se, 4), "runs": len(accs)})
    report["learning_curve"] = curve
    print(f"\n{'jogos de treino':<16}{'acurácia média no jogo de fora':>32}")
    for p in curve:
        print(f"{p['train_games']:<16}{p['accuracy']:>26.3f} ± {p['se']:.3f}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    fig, ax = plt.subplots(figsize=(9, 5))
    xs = [p["train_games"] for p in curve]
    ys = [p["accuracy"] for p in curve]
    es = [1.96 * p["se"] for p in curve]
    ax.errorbar(xs, ys, yerr=es, fmt="-o", color="#1cae78", lw=2.5, ms=7, capsize=4, label="GBM bola + rede + fluxo")
    ax.axhline(1 - y.mean(), color="#9a9a9a", ls="--", label=f'"sempre erro" ({1 - y.mean():.2f})'.replace(".", ","))
    for x_, y_ in zip(xs, ys):
        ax.annotate(f"{y_:.2f}".replace(".", ","), (x_, y_), xytext=(0, 9), textcoords="offset points", ha="center")
    ax.set_xlabel("jogos no treino")
    ax.set_ylabel("acurácia no jogo deixado de fora")
    ax.set_xticks(xs)
    ax.set_ylim(0.5, 1.0)
    ax.grid(color="#e4e4e4")
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("Curva de aprendizado do acerto/erro (média sobre jogos e sorteios, IC 95%)", loc="left")
    ax.legend(loc="lower right", frameon=False)
    fig.tight_layout()
    fig.savefig(args.plot, dpi=110)
    print(f"\n[*] {args.out} | {args.plot}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
