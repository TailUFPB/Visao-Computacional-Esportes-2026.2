"""Avalia acerto/erro dos arremessos no split por jogo: regras (baselines) x GBM.

Usa os clipes label=shot com outcome make/miss (unsure fica de fora; o mesmo
arremesso em dois tracks conta uma vez), o cache de bola com limiar baixo
(extract_ball_windows.py), o movimento da rede (shot_dataset.py
outcome-features) e o aro de cada jogo (rims.json).

- Regra da issue: ball-in-basket (conf >= X) perto do aro depois do release.
- Regra da trajetória: bola acima do aro e, logo depois, abaixo dele dentro
  da largura do aro.
- Regra da rede (Pedro, net_motion.py): pico do movimento dos pixels da rede
  acima de um limiar.
- GBM (HistGradientBoosting raso, limiar 0,5) só com as features da bola e,
  o modelo principal, com as da bola + as da rede.

Parâmetros das regras são escolhidos SÓ nos jogos de treino e aplicados na
validação; o GBM é treinado só no treino (a AUC fora da amostra, por
validação cruzada agrupada por jogo, sai no relatório). "Sempre erro" entra
como referência: ~2/3 dos arremessos erram.

Uso:
    uv run python scripts/eval_shot_outcome.py
    uv run python scripts/eval_shot_outcome.py --save-model models/shooting/outcome_gbm.joblib
    uv run python scripts/eval_shot_outcome.py --final-test     # uma vez só, no fim

--final-test treina em treino + validação e mede nos jogos de teste final
(split.test). Nada é escolhido olhando o teste; rode só quando o modelo
estiver fechado.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Dict

# scripts/ esta fora do PYTHONPATH default — adiciona a raiz do projeto.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import joblib
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

from src.actions.shot_dataset import (
    SHOT_TYPE_FREE_THROW,
    BallDetections,
    GameSplit,
    GameTracks,
    ShotDatasetLayout,
    best_threshold,
    dataset_fingerprint,
    load_clips,
    load_outcome_features,
    load_rims,
    needs_update,
)
from src.actions.shot_dataset.outcome import (
    OUTCOME_FEATURE_NAMES,
    OUTCOME_THRESHOLD,
    TrajectoryRule,
    ball_in_basket_rule,
    ball_track,
    best_by,
    classification_report,
    fg_by_game,
    labels,
    make_outcome_gbm,
    outcome_clips,
    outcome_features,
    passes_through,
)

NET_FEATURE_NAMES = ["net_peak", "net_active", "control_peak", "peak_offset", "flow_peak", "flow_active"]
BASKET_SWEEP = (0.05, 0.08, 0.1, 0.15, 0.2)
TRAJECTORY_SWEEP = [
    TrajectoryRule(c, w, g)
    for c, w, g in itertools.product((0.05, 0.1, 0.2, 0.3), (0.5, 0.8, 1.2), (0.33, 0.5, 1.0))
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset-dir", type=Path, default=ShotDatasetLayout().root)
    parser.add_argument("--out", type=Path, default=Path("outputs/shooting/eval_outcome.json"))
    parser.add_argument("--save-model", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threshold", default=str(OUTCOME_THRESHOLD),
                        help="Limiar dos GBMs (número), ou 'fg': o que faz o FG%% previsto igual ao real nas "
                             "previsões fora da amostra do treino (a avaliação não entra na escolha).")
    parser.add_argument("--final-test", action="store_true",
                        help="Treina em treino + validação e mede no teste final (relatório em eval_outcome_test.json).")
    return parser.parse_args()


def net_features(clips, features) -> np.ndarray:
    """Movimento da rede por clipe (outcome_features.csv); falha se faltar algum."""
    missing = [c.clip_id for c in clips if needs_update(c, features.get(c.clip_id))]
    if missing:
        raise SystemExit(f"ERROR: {len(missing)} arremessos sem movimento da rede atualizado "
                         f"(ex.: {missing[:3]}). Rode `shot_dataset.py outcome-features`.")
    return np.array([[getattr(features[c.clip_id], n) for n in NET_FEATURE_NAMES] for c in clips], float)


def fg_threshold(oof: np.ndarray, y: np.ndarray) -> float:
    """Limiar em que a fração prevista como acerto é a fração real de acertos (FG% sem viés)."""
    return round(float(np.quantile(oof, 1.0 - y.mean())), 3)


def fit_gbm(x_train, y_train, groups, x_val, seed):
    """GBM no treino; AUC fora da amostra por validação cruzada agrupada por jogo."""
    oof = np.zeros(len(y_train))
    for tr, te in GroupKFold(n_splits=min(5, len(set(groups)))).split(x_train, y_train, groups):
        oof[te] = make_outcome_gbm(seed).fit(x_train[tr], y_train[tr]).predict_proba(x_train[te])[:, 1]
    model = make_outcome_gbm(seed).fit(x_train, y_train)
    return model, oof, model.predict_proba(x_val)[:, 1]


def load_tracks(layout: ShotDatasetLayout, clips, games):
    """BallTrack por clipe (na ordem de outcome_clips), só nos jogos com aro e cache de bola."""
    rims = load_rims(layout.rims_json)
    usable = [g for g in games if g in rims and layout.ball_path(g).exists()]
    skipped = sorted(set(games) - set(usable))
    chosen = outcome_clips(clips, usable)
    # Sem o vídeo na máquina não há como medir a rede: o arremesso sai de todos os métodos (mesmo conjunto)
    features = load_outcome_features(layout.outcome_features_csv)
    no_net = Counter(c.game_id for c in chosen if needs_update(c, features.get(c.clip_id)))
    if no_net:
        print(f"[!] {sum(no_net.values())} arremessos sem movimento da rede, fora da avaliação: {dict(no_net)} "
              "(rode `shot_dataset.py outcome-features` com o vídeo)")
        chosen = [c for c in chosen if not needs_update(c, features.get(c.clip_id))]
    tracks = []
    cache = {}
    for clip in chosen:
        if clip.game_id not in cache:
            meta = GameTracks.load(layout.tracks_path(clip.game_id))
            cache[clip.game_id] = (BallDetections.load(layout.ball_path(clip.game_id)), meta.frame_size[0], meta.fps)
        balls, height, fps = cache[clip.game_id]
        tracks.append(ball_track(clip, balls, rims[clip.game_id].at(clip.center_frame), height, fps))
    return chosen, tracks, skipped


def main() -> int:
    args = parse_args()
    layout = ShotDatasetLayout(args.dataset_dir)
    clips = load_clips(layout.clips_csv)
    split = GameSplit.load(layout.splits_json)
    if args.final_test:
        if not split.test:
            raise SystemExit("ERROR: splits.json sem jogos de teste.")
        fit_games, eval_games, eval_name = split.train + split.val, split.test, "teste"
        if args.out == Path("outputs/shooting/eval_outcome.json"):
            args.out = Path("outputs/shooting/eval_outcome_test.json")
    else:
        fit_games, eval_games, eval_name = split.train, split.val, "validação"
    train_clips, train_tracks, skip_train = load_tracks(layout, clips, fit_games)
    val_clips, val_tracks, skip_val = load_tracks(layout, clips, eval_games)
    if skip_train or skip_val:
        print(f"[!] sem aro ou cache de bola (fora da avaliação): {skip_train + skip_val}")
    y_train, y_val = labels(train_clips), labels(val_clips)
    print(f"[*] treino: {len(y_train)} arremessos ({y_train.mean():.0%} acertos) | "
          f"{eval_name}: {len(y_val)} ({y_val.mean():.0%} acertos)")

    report: Dict[str, object] = {"train_games": sorted({c.game_id for c in train_clips}),
                                 "val_games": sorted({c.game_id for c in val_clips}),
                                 "eval_set": eval_name,
                                 "dataset_fingerprint": dataset_fingerprint(layout), "methods": {}}
    preds: Dict[str, np.ndarray] = {}

    preds["sempre erro"] = np.zeros(len(y_val), bool)
    report["methods"]["sempre erro"] = {"val": classification_report(y_val, preds["sempre erro"])}

    # Regra da issue: varre X no treino, escolhe, aplica na validação (a varredura na validação vai junto)
    sweep = [(x, classification_report(y_train, [ball_in_basket_rule(t, x) for t in train_tracks]))
             for x in BASKET_SWEEP]
    x_best, train_metrics = best_by(sweep)
    preds["regra ball-in-basket"] = np.array([ball_in_basket_rule(t, x_best) for t in val_tracks])
    report["methods"]["regra ball-in-basket"] = {
        "params": {"threshold": x_best}, "train": train_metrics,
        "val": classification_report(y_val, preds["regra ball-in-basket"]),
        "val_sweep": {str(x): classification_report(y_val, [ball_in_basket_rule(t, x) for t in val_tracks])
                      for x in BASKET_SWEEP},
    }

    # Regra da trajetória
    sweep = [(r, classification_report(y_train, [passes_through(t, r) for t in train_tracks]))
             for r in TRAJECTORY_SWEEP]
    rule_best, train_metrics = best_by(sweep)
    preds["regra trajetória"] = np.array([passes_through(t, rule_best) for t in val_tracks])
    report["methods"]["regra trajetória"] = {
        "params": vars(rule_best), "train": train_metrics,
        "val": classification_report(y_val, preds["regra trajetória"]),
    }

    # Regra da rede (Pedro): limiar de net_peak com a maior acurácia balanceada no treino
    net = load_outcome_features(layout.outcome_features_csv)
    net_train, net_val = net_features(train_clips, net), net_features(val_clips, net)
    net_threshold, _ = best_threshold(net_train[:, 0], y_train)
    preds["regra da rede"] = net_val[:, 0] >= net_threshold
    report["methods"]["regra da rede"] = {
        "params": {"net_peak_threshold": round(net_threshold, 3)},
        "train": classification_report(y_train, net_train[:, 0] >= net_threshold),
        "val": classification_report(y_val, preds["regra da rede"]),
    }

    # GBMs: treinados só no treino; limiar fixo ou escolhido no treino fora da amostra (--threshold fg)
    ball_train = np.stack([outcome_features(t) for t in train_tracks])
    ball_val = np.stack([outcome_features(t) for t in val_tracks])
    groups = np.array([c.game_id for c in train_clips])
    for name, names, x_train, x_val in (
        ("GBM bola", OUTCOME_FEATURE_NAMES, ball_train, ball_val),
        ("GBM", OUTCOME_FEATURE_NAMES + NET_FEATURE_NAMES,
         np.hstack([ball_train, net_train]), np.hstack([ball_val, net_val])),
    ):
        model, oof, val_scores = fit_gbm(x_train, y_train, groups, x_val, args.seed)
        threshold = fg_threshold(oof, y_train) if args.threshold == "fg" else float(args.threshold)
        preds[name] = val_scores >= threshold
        report["methods"][name] = {
            "params": {"threshold": threshold, "features": names},
            "train_oof": classification_report(y_train, oof >= threshold),
            "train_oof_auc": round(float(roc_auc_score(y_train, oof)), 4),
            "val": classification_report(y_val, preds[name]),
            "val_auc": round(float(roc_auc_score(y_val, val_scores)), 4),
        }
    # o último ajustado (bola + rede) é o que vai para --save-model

    # Lances livres à parte, e FG% por jogo
    ft = np.array([c.shot_type == SHOT_TYPE_FREE_THROW for c in val_clips])
    for name, pred in preds.items():
        m = report["methods"][name]
        m["val_free_throws"] = classification_report(y_val[ft], pred[ft]) if ft.any() else None
        m["val_field_goals"] = classification_report(y_val[~ft], pred[~ft])
        m["fg_by_game"] = fg_by_game(val_clips, pred)

    print(f"\n{'método':<22}{'acurácia':>9}{'F1 make':>9}{'prec':>7}{'recall':>8}   confusão [[VN FP] [FN VP]]")
    for name in preds:
        v = report["methods"][name]["val"]
        print(f"{name:<22}{v['accuracy']:>9.2f}{v['f1_make']:>9.2f}{v['precision_make']:>7.2f}"
              f"{v['recall_make']:>8.2f}   {v['confusion']}")
    print(f"\n[*] escolhidos no treino: ball-in-basket X={x_best} | trajetória {vars(rule_best)} | "
          f"rede net_peak >= {net_threshold:.2f} | GBM bola + rede limiar {threshold} (AUC fora da amostra no treino "
          f"{report['methods']['GBM']['train_oof_auc']:.2f}, na {eval_name} {report['methods']['GBM']['val_auc']:.2f})")
    print(f"\n{'FG% por jogo':<14}{'real':>7}" + "".join(f"{n:>22}" for n in preds if n != "sempre erro"))
    for game, (real, _, n) in report["methods"]["GBM"]["fg_by_game"].items():
        row = "".join(f"{report['methods'][m]['fg_by_game'][game][1]:>22.0%}" for m in preds if m != "sempre erro")
        print(f"{game:<14}{real:>7.0%}{row}   ({n} arremessos)")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\n[*] {args.out}")
    if args.save_model:
        args.save_model.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"model": model, "threshold": threshold, "features": OUTCOME_FEATURE_NAMES + NET_FEATURE_NAMES,
                     "dataset_fingerprint": report["dataset_fingerprint"]}, args.save_model)
        print(f"[*] modelo em {args.save_model}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
