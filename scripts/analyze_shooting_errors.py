"""Diagnóstico dos erros do modelo de arremesso nos jogos de validação.

Para cada arremesso perdido (FN), aponta a causa mais provável: track
ausente ou curto, jogador pequeno, pose insuficiente, filtro do punho ou
score baixo. Também indica quando outro track disparou no mesmo lugar, o
que sugere troca de ID. Para cada falso positivo, mostra o tipo
(duplicado, gêmeo de troca de ID, no_shot, sem rótulo) e a classe do
detector. Por fim, calcula a importância por permutação das features nas
janelas de validação.

A tabela de causas decide onde investir: no classificador, na pose ou no
tracker.

Uso:
    uv run python scripts/analyze_shooting_errors.py
    uv run python scripts/analyze_shooting_errors.py --split train --games LPB1_Jogo1
    uv run python scripts/analyze_shooting_errors.py --no-importance
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# scripts/ esta fora do PYTHONPATH default — adiciona a raiz do projeto.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from src.actions.learned_shooting_classifier import (
    DEFAULT_SHOOTING_MODEL_PATH,
    ShootingModelBundle,
    create_shooting_state_manager,
)
from src.actions.shot_dataset import (
    GameSplit,
    GameTracks,
    ShotDatasetLayout,
    detect_events,
    load_clips,
    match_events,
    replay_game,
)
from src.actions.shot_dataset.diagnostics import (
    classify_false_event,
    diagnose_missed_shot,
    summarize,
)
from src.actions.shot_dataset.training import build_window_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset-dir", type=Path, default=ShotDatasetLayout().root)
    parser.add_argument("--model", type=Path, default=Path(DEFAULT_SHOOTING_MODEL_PATH))
    parser.add_argument("--split", choices=("val", "train"), default="val")
    parser.add_argument("--games", nargs="+", default=None, help="Só estes jogos do split.")
    parser.add_argument("--tolerance", type=float, default=1.0, help="Segundos.")
    parser.add_argument("--min-crop-height", type=int, default=64)
    parser.add_argument("--refractory", type=int, default=None,
                        help="Refratário em frames (padrão: o salvo no modelo).")
    parser.add_argument("--no-importance", action="store_true",
                        help="Pula a importância por permutação (a parte mais lenta).")
    parser.add_argument("--output-json", type=Path, default=Path("outputs/shooting/error_analysis.json"))
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    layout = ShotDatasetLayout(args.dataset_dir)
    split = GameSplit.load(layout.splits_json)
    games = split.val if args.split == "val" else split.train
    if args.games:
        outside = set(args.games) - set(games)
        if outside:
            print(f"ERROR: jogos fora do split {args.split}: {sorted(outside)}", file=sys.stderr)
            return 1
        games = sorted(args.games)
    if not args.model.exists():
        print(f"ERROR: modelo {args.model} não encontrado.", file=sys.stderr)
        return 1

    bundle = ShootingModelBundle.load(args.model)
    clips = load_clips(layout.clips_csv)
    print(f"[*] modelo {args.model} (janela {bundle.window_size}, enter {bundle.enter_score}, "
          f"exit {bundle.exit_score}); jogos ({args.split}): {games}\n")

    refractory = bundle.refractory_frames if args.refractory is None else args.refractory
    missed, false_events = [], []
    tp = 0
    for game_id in games:
        tracks = GameTracks.load(layout.tracks_path(game_id))
        replay = replay_game(tracks, create_shooting_state_manager(args.model),
                             min_crop_height_px=args.min_crop_height)
        events = detect_events(tracks, replay, bundle.enter_score, bundle.exit_score,
                               refractory_frames=refractory)
        game_clips = [c for c in clips if c.game_id == game_id]
        tol = int(round(args.tolerance * tracks.fps))
        m = match_events(events, game_clips, tolerance_frames=tol)
        tp += m.tp

        for clip in m.missed_shots:
            missed.append(diagnose_missed_shot(
                tracks, replay, clip, events, bundle.window_size, bundle.enter_score, tol,
                min_crop_height_px=args.min_crop_height,
            ))
        for event in m.confirmed_events:
            false_events.append(classify_false_event(tracks, event, game_clips, tol, confirmed=True))
        for event in m.unlabeled_events:
            false_events.append(classify_false_event(tracks, event, game_clips, tol, confirmed=False))
        print(f"    {game_id}: TP={m.tp} FN={m.fn} FP={m.fp}")

    report = summarize(missed, false_events)
    report.update({"model": str(args.model), "split": args.split, "games": games, "tp": tp})

    print(f"\n[*] arremessos perdidos ({len(missed)} FN, {tp} TP) por causa:")
    for cause, n in report["fn_by_cause"].items():
        print(f"    {cause:<26} {n}")
    print(f"    (em {report['fn_with_other_track_fired']} deles outro track disparou no mesmo lugar: troca de ID)")
    print("\n    clip_id                          causa                      score  aval  pequeno  altura  outro_track")
    for ms in sorted(missed, key=lambda x: (x.cause, x.clip_id)):
        print(f"    {ms.clip_id:<32} {ms.cause:<26} {ms.max_score:<6.3f} {ms.evaluated_frames:<5} "
              f"{ms.small_frac:<8} {ms.box_height:<7} {'sim' if ms.other_track_fired else ''}")

    print(f"\n[*] falsos positivos ({len(false_events)}) por tipo:")
    for kind, n in report["fp_by_kind"].items():
        print(f"    {kind:<26} {n}")
    print("    por classe do detector no disparo:")
    for name, n in report["fp_by_detector_class"].items():
        print(f"    {name:<26} {n}")

    if not args.no_importance:
        report["permutation_importance"] = permutation_report(args, layout, clips, games, bundle)

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(f"\n[*] relatório: {args.output_json}")
    return 0


def permutation_report(args, layout, clips, games, bundle, top: int = 15):
    """Queda de average precision (nível de janela) ao embaralhar cada feature."""
    from sklearn.inspection import permutation_importance

    dataset = build_window_dataset(layout, clips, games, window_size=bundle.window_size,
                                   min_crop_height_px=args.min_crop_height)
    if len(np.unique(dataset.y)) < 2:
        print("\n[!] importância: as janelas não têm as duas classes; pulando.")
        return {}
    result = permutation_importance(bundle.model, dataset.X, dataset.y, scoring="average_precision",
                                    n_repeats=10, random_state=0)
    order = np.argsort(result.importances_mean)[::-1]
    print(f"\n[*] importância por permutação ({len(dataset.y)} janelas, queda de average precision):")
    for i in order[:top]:
        print(f"    {dataset.feature_names[i]:<26} {result.importances_mean[i]:+.4f} "
              f"± {result.importances_std[i]:.4f}")
    useless = [dataset.feature_names[i] for i in order if result.importances_mean[i] <= 0]
    if useless:
        print(f"    sem efeito (<= 0): {', '.join(useless)}")
    return {dataset.feature_names[i]: round(float(result.importances_mean[i]), 5) for i in order}


if __name__ == "__main__":
    sys.exit(main())
