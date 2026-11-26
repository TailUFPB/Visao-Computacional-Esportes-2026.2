"""Curva de aprendizado: F1 por evento na validação x número de jogos de treino.

Treina o modelo com os primeiros N jogos de --train-games (na ordem dada),
exatamente como train_shooting_model.py (validação cruzada por jogo +
limiar por evento), e avalia cada modelo nos jogos de validação como
eval_shooting_events.py. Responde se anotar mais jogos ainda melhora o
modelo.

Uso:
    uv run python scripts/shooting_learning_curve.py
    uv run python scripts/shooting_learning_curve.py --steps 2 6 10 --val-games LPB1_Jogo4 LPB1_Jogo11
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

# scripts/ esta fora do PYTHONPATH default — adiciona a raiz do projeto.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.core.console import silence_library_noise

silence_library_noise()

from eval_shooting_events import evaluate
from src.actions.learned_shooting_classifier import (
    RULE_ENTER_SCORE,
    RULE_EXIT_SCORE,
    ShootingModelBundle,
    create_shooting_state_manager,
)
from src.actions.shot_dataset import GameSplit, GameTracks, ShotDatasetLayout, load_clips, replay_game
from src.actions.shot_dataset.training import build_window_dataset, train_shooting_gbm, tune_event_threshold

# Primeiro os jogos do modelo v3 (rótulos do joao_vitor), depois os anotados neste branch.
DEFAULT_TRAIN_ORDER = [
    "LPB1_Jogo1", "LPB1_Jogo2", "LPB1_Jogo3", "LPB1_Jogo13", "LPB1_Jogo15", "LPB3_Jogo1",
    "LPB1_Jogo5", "LPB1_Jogo7", "LPB1_Jogo8", "LPB1_Jogo9",
]
DEFAULT_VAL = ["LPB1_Jogo4", "LPB1_Jogo11", "LPB1_Jogo12", "LPB1_Jogo16"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset-dir", type=Path, default=ShotDatasetLayout().root)
    parser.add_argument("--train-games", nargs="+", default=DEFAULT_TRAIN_ORDER)
    parser.add_argument("--val-games", nargs="+", default=DEFAULT_VAL)
    parser.add_argument("--steps", nargs="+", type=int, default=[2, 4, 6, 8, 10])
    parser.add_argument("--window", type=int, default=30)
    parser.add_argument("--min-crop-height", type=int, default=64)
    parser.add_argument("--tolerance", type=float, default=1.0)
    parser.add_argument("--refractory", type=int, default=45)
    parser.add_argument("--fixed-enter", type=float, default=0.9,
                        help="Também avalia cada modelo com este limiar (o do v3).")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--resume", action="store_true",
                        help="Mantém os pontos já gravados em --output-json e roda só os que faltam.")
    parser.add_argument("--output-json", type=Path, default=Path("outputs/shooting/learning_curve.json"))
    return parser.parse_args()


def score_games(tracks_by_game, make_manager, min_crop_height: int):
    return [(tracks, replay_game(tracks, make_manager(), min_crop_height_px=min_crop_height))
            for tracks in tracks_by_game]


def main() -> int:
    args = parse_args()
    layout = ShotDatasetLayout(args.dataset_dir)
    split = GameSplit.load(layout.splits_json)
    leaked = set(args.train_games) & set(args.val_games)
    outside = set(args.val_games) - set(split.val)
    if leaked or outside:
        print(f"ERROR: jogos de validação no treino {sorted(leaked)} ou fora do split {sorted(outside)}",
              file=sys.stderr)
        return 1
    clips = load_clips(layout.clips_csv)
    val_tracks = [GameTracks.load(layout.tracks_path(g)) for g in args.val_games]
    n_val_shots = sum(c.label == "shot" for c in clips if c.game_id in args.val_games)
    print(f"[*] validação: {args.val_games} ({n_val_shots} arremessos)")

    report = {"val_games": args.val_games, "tolerance_s": args.tolerance, "refractory": args.refractory,
              "train_order": args.train_games, "points": []}
    if args.resume and args.output_json.exists():
        report = json.loads(args.output_json.read_text(encoding="utf-8"))
        done = {p["n_games"] for p in report["points"]}
        args.steps = [n for n in args.steps if n not in done]
        print(f"[*] retomando: já feitos {sorted(done)}, faltam {args.steps}", flush=True)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    if "rule" not in report:
        rule = evaluate(score_games(val_tracks, lambda: create_shooting_state_manager(model_path=None),
                                    args.min_crop_height),
                        clips, RULE_ENTER_SCORE, RULE_EXIT_SCORE, args.tolerance)
        report["rule"] = rule.as_dict()
    print(f"[*] regra: F1={report['rule']['f1']:.3f}", flush=True)

    with tempfile.TemporaryDirectory() as tmp:
        for n in args.steps:
            t0 = time.time()
            games = args.train_games[:n]
            dataset = build_window_dataset(layout, clips, games, window_size=args.window,
                                           min_crop_height_px=args.min_crop_height)
            model, train_report = train_shooting_gbm(dataset, seed=args.seed)
            n_windows, n_positive, cv = train_report.n_windows, train_report.n_positive, train_report.cv
            enter, exit_, cv_events = tune_event_threshold(
                layout, clips, train_report.fold_models, args.window, args.min_crop_height,
                args.tolerance, refractory_frames=args.refractory,
            )
            path = Path(tmp) / f"curve_{n}.joblib"
            ShootingModelBundle(model=model, feature_names=dataset.feature_names, window_size=args.window,
                                enter_score=enter, exit_score=exit_, refractory_frames=args.refractory,
                                metadata={"train_games": games}).save(path)
            del dataset, train_report, model
            scored = score_games(val_tracks, lambda: create_shooting_state_manager(path), args.min_crop_height)
            m = evaluate(scored, clips, enter, exit_, args.tolerance, args.refractory)
            # Mesmo modelo com o limiar fixo: separa o efeito dos dados do efeito da escolha do limiar.
            fixed = evaluate(scored, clips, args.fixed_enter, round(args.fixed_enter * exit_ / enter, 4),
                             args.tolerance, args.refractory)
            n_shots = sum(c.label == "shot" for c in clips if c.game_id in games)
            point = {"n_games": n, "games": games, "n_train_shots": n_shots,
                     "n_windows": n_windows, "n_positive": n_positive,
                     "enter": enter, "exit": exit_, "cv": cv, "cv_events": cv_events,
                     "val": m.as_dict(), "val_fixed_enter": fixed.as_dict(),
                     "seconds": round(time.time() - t0, 1)}
            report["points"] = sorted(report["points"] + [point], key=lambda p: p["n_games"])
            print(f"[*] {n:>2} jogos ({n_shots} arremessos, enter={enter}): "
                  f"P={m.precision:.3f} R={m.recall:.3f} F1={m.f1:.3f} | enter={args.fixed_enter}: "
                  f"F1={fixed.f1:.3f}  [{point['seconds']} s]", flush=True)
            # Grava a cada ponto: uma interrupção não perde os anteriores.
            args.output_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")

    print(f"[*] relatório: {args.output_json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
