"""Baseline de acerto/erro: regra do movimento da rede, avaliada no split por jogo.

A regra diz acerto quando o pico do movimento na rede (net_peak, de
data/shooting/outcome_features.csv) passa de um limiar. O limiar sai do
treino (maior acurácia balanceada) e é medido na validação: acurácia, F1 de
make, matriz de confusão e aproveitamento (FG%) previsto x real por jogo.
Clipes unsure ficam de fora.

Rode antes `shot_dataset.py outcome-features` nos vídeos que você tem.
Arremessos sem feature (sem vídeo, ou release mudou depois do cálculo) são
listados e ficam fora da conta.

Uso:
    uv run python scripts/eval_outcome_rule.py
    uv run python scripts/eval_outcome_rule.py --sweep
    uv run python scripts/eval_outcome_rule.py --threshold 8.0     # limiar fixo, sem escolher no treino
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

# scripts/ esta fora do PYTHONPATH default — adiciona a raiz do projeto.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from src.actions.shot_dataset import (
    OUTCOME_MAKE,
    GameSplit,
    OutcomeMetrics,
    ShotDatasetLayout,
    best_threshold,
    labeled_pairs,
    load_clips,
    load_outcome_features,
    rule_predicts_make,
)

SWEEP = np.round(np.arange(4.0, 16.5, 0.5), 1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset-dir", type=Path, default=ShotDatasetLayout().root)
    parser.add_argument("--threshold", type=float, default=None,
                        help="Limiar de net_peak (padrão: o melhor no treino).")
    parser.add_argument("--sweep", action="store_true", help="Tabela de métricas na validação por limiar.")
    parser.add_argument("--output-json", type=Path, default=Path("outputs/shooting/eval_outcome_rule.json"))
    return parser.parse_args()


def print_metrics(title: str, m: OutcomeMetrics) -> None:
    print(f"\n{title}: {m.n} arremessos ({m.tp + m.fn} acertos, {m.tn + m.fp} erros)")
    print(f"  acurácia {m.accuracy:.2f} | F1 make {m.f1_make:.2f} | FG% real {m.fg_real:.0%} x previsto {m.fg_pred:.0%}")
    print(f"  matriz de confusão (linha = real):")
    print(f"               prev. erro  prev. acerto")
    print(f"    erro       {m.tn:>10}  {m.fp:>12}")
    print(f"    acerto     {m.fn:>10}  {m.tp:>12}")


def main() -> int:
    args = parse_args()
    layout = ShotDatasetLayout(args.dataset_dir)
    if not layout.outcome_features_csv.exists():
        print(f"ERROR: {layout.outcome_features_csv} não existe; rode `shot_dataset.py outcome-features`.",
              file=sys.stderr)
        return 1
    clips = load_clips(layout.clips_csv)
    features = load_outcome_features(layout.outcome_features_csv)
    split = GameSplit.load(layout.splits_json)

    train_clips, train_feats, train_missing = labeled_pairs(clips, features, split.train)
    val_clips, val_feats, val_missing = labeled_pairs(clips, features, split.val)
    for side, missing in (("treino", train_missing), ("validação", val_missing)):
        if missing:
            games = sorted({m.rsplit(":", 2)[0] for m in missing})
            print(f"[!] {side}: {len(missing)} arremessos sem feature (fora da conta), jogos {games}")
    if not val_clips:
        print("ERROR: nenhum arremesso de validação com feature.", file=sys.stderr)
        return 1

    makes = lambda cs: [c.outcome == OUTCOME_MAKE for c in cs]
    if args.threshold is not None:
        threshold, source = args.threshold, "fixo (--threshold)"
    else:
        threshold, train_bal = best_threshold([f.net_peak for f in train_feats], makes(train_clips))
        source = f"melhor no treino, acurácia balanceada {train_bal:.2f}"
    print(f"[*] limiar net_peak = {threshold:.2f} ({source})")
    print(f"[*] treino: {len(train_clips)} arremessos de {len({c.game_id for c in train_clips})} jogos | "
          f"validação: {len(val_clips)} de {len({c.game_id for c in val_clips})} jogos")

    preds = [rule_predicts_make(f, threshold) for f in val_feats]
    overall = OutcomeMetrics.from_predictions(makes(val_clips), preds)
    print_metrics("validação", overall)

    by_game = defaultdict(lambda: ([], []))
    for clip, pred in zip(val_clips, preds):
        by_game[clip.game_id][0].append(clip.outcome == OUTCOME_MAKE)
        by_game[clip.game_id][1].append(pred)
    print("\n  FG% por jogo (real x previsto):")
    per_game = {}
    for game_id in sorted(by_game):
        m = OutcomeMetrics.from_predictions(*by_game[game_id])
        per_game[game_id] = {"n": m.n, "fg_real": m.fg_real, "fg_pred": m.fg_pred, "accuracy": m.accuracy}
        print(f"    {game_id:<14} {m.fg_real:>4.0%} ({m.tp + m.fn}/{m.n})  x  {m.fg_pred:>4.0%} ({m.tp + m.fp}/{m.n})")

    errors = [(c.clip_id, c.outcome, f.net_peak) for c, f, p in zip(val_clips, val_feats, preds)
              if p != (c.outcome == OUTCOME_MAKE)]
    if errors:
        print("\n  erros (clipe, real, net_peak):")
        for clip_id, outcome, peak in errors:
            print(f"    {clip_id:<26} {outcome:<5} {peak:6.2f}")

    sweep = []
    if args.sweep:
        print("\n  limiar  acurácia  F1 make  FG% prev.")
        for t in SWEEP:
            m = OutcomeMetrics.from_predictions(makes(val_clips), [rule_predicts_make(f, t) for f in val_feats])
            sweep.append({"threshold": float(t), "accuracy": m.accuracy, "f1_make": m.f1_make, "fg_pred": m.fg_pred})
            print(f"  {t:>6.1f}  {m.accuracy:>8.2f}  {m.f1_make:>7.2f}  {m.fg_pred:>8.0%}")

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps({
        "threshold": threshold, "threshold_source": source,
        "val": {"n": overall.n, "accuracy": overall.accuracy, "f1_make": overall.f1_make,
                "confusion": {"tn": overall.tn, "fp": overall.fp, "fn": overall.fn, "tp": overall.tp},
                "fg_real": overall.fg_real, "fg_pred": overall.fg_pred},
        "per_game": per_game, "errors": errors, "sweep": sweep,
        "missing": {"train": train_missing, "val": val_missing},
    }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\n[*] {args.output_json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
