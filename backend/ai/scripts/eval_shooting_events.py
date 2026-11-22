"""Avaliação por EVENTO (precision/recall) da regra x modelo nos jogos de validação.

Evento = borda de subida do estado SHOOTING de um track (o que vai para o
shotmap). Uma previsão acerta se cai no mesmo jogador e a até
--tolerance segundos de um arremesso rotulado; cada arremesso casa com uma
previsão só.

Previsões fora de qualquer clipe rotulado contam como falso positivo, mas
podem ser arremessos que nenhum candidato pegou: enquanto houver "fp sem
rótulo", a precisão é um limite inferior. Use --export-unlabeled para
mandá-las para clips.csv, anote e rode de novo.

Uso:
    uv run python scripts/eval_shooting_events.py
    uv run python scripts/eval_shooting_events.py --sweep
    uv run python scripts/eval_shooting_events.py --export-unlabeled
    uv run python scripts/eval_shooting_events.py --games LPB1_Jogo11   # só um jogo de validação
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

# scripts/ esta fora do PYTHONPATH default — adiciona a raiz do projeto.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.core.console import silence_library_noise

silence_library_noise()

import numpy as np

from src.actions.learned_shooting_classifier import (
    DEFAULT_SHOOTING_MODEL_PATH,
    RULE_ENTER_SCORE,
    RULE_EXIT_SCORE,
    RULE_WINDOW_SIZE,
    LearnedShootingClassifier,
    ShootingModelBundle,
)
from src.actions.shot_dataset import (
    LABEL_PENDING,
    Clip,
    EventMetrics,
    GameSplit,
    GameTracks,
    ShotDatasetLayout,
    detect_events,
    load_clips,
    match_events,
    merge_new_clips,
    save_clips,
)
from src.actions.shot_dataset.window_cache import load_or_build_game_windows, load_or_score_rule, score_shots

from src.core.console import step
from src.core.progress import game_progress

from train_shooting_model import prebuild_windows

SWEEP_ENTER = np.round(np.arange(0.2, 0.95, 0.05), 2)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset-dir", type=Path, default=ShotDatasetLayout().root)
    parser.add_argument("--model", type=Path, default=Path(DEFAULT_SHOOTING_MODEL_PATH))
    parser.add_argument("--split", choices=("val", "train", "test"), default="val")
    parser.add_argument("--games", nargs="+", default=None,
                        help="Avalia só estes jogos do split (ex.: os que já estão anotados).")
    parser.add_argument("--tolerance", type=float, default=1.0, help="Segundos.")
    parser.add_argument("--min-crop-height", type=int, default=64)
    parser.add_argument("--refractory", type=int, default=None,
                        help="Refratário do modelo em frames (padrão: o salvo no modelo).")
    parser.add_argument("--sweep", action="store_true", help="Tabela precision/recall por limiar.")
    parser.add_argument("--export-unlabeled", action="store_true",
                        help="Acrescenta as previsões sem rótulo em clips.csv (source=eval-<método>).")
    parser.add_argument("--output-json", type=Path, default=Path("outputs/shooting/eval_events.json"))
    parser.add_argument("--workers", type=int, default=2,
                        help="Processos montando o cache de janelas dos jogos em paralelo (1 = sem paralelo).")
    return parser.parse_args()


def evaluate(scored, clips: List[Clip], enter: float, exit_: float, tolerance_s: float,
             refractory: int = 0) -> EventMetrics:
    """Soma as métricas de todos os jogos para um par (enter, exit)."""
    total = EventMetrics()
    for tracks, replay in scored:
        events = detect_events(tracks, replay, enter, exit_, refractory_frames=refractory)
        m = match_events(events, [c for c in clips if c.game_id == tracks.game_id],
                         tolerance_frames=int(round(tolerance_s * tracks.fps)))
        total.tp += m.tp
        total.fn += m.fn
        total.fp_confirmed += m.fp_confirmed
        total.fp_unlabeled += m.fp_unlabeled
        total.ignored += m.ignored
        total.unlabeled_events += m.unlabeled_events
    return total


def print_metrics(name: str, m: EventMetrics, enter: float, exit_: float) -> None:
    print(f"{name:<8} enter={enter:<5} exit={exit_:<6} P={m.precision:.3f} R={m.recall:.3f} "
          f"F1={m.f1:.3f}  TP={m.tp} FP={m.fp} (sem rótulo {m.fp_unlabeled}) FN={m.fn} ign={m.ignored}")


def main() -> int:
    args = parse_args()
    layout = ShotDatasetLayout(args.dataset_dir)
    split = GameSplit.load(layout.splits_json)
    games = split.games(args.split)
    if args.games:
        outside = set(args.games) - set(games)
        if outside:
            print(f"ERROR: jogos fora do split {args.split}: {sorted(outside)}", file=sys.stderr)
            return 1
        games = sorted(args.games)
    clips = load_clips(layout.clips_csv)

    if not args.model.exists():
        print(f"ERROR: modelo {args.model} não encontrado (rode train_shooting_model.py).", file=sys.stderr)
        return 1
    bundle = ShootingModelBundle.load(args.model)
    leaked = set(bundle.metadata.get("train_games", [])) & set(games)
    if args.split == "val" and leaked:
        print(f"ERROR: o modelo foi treinado com jogos de validação: {sorted(leaked)}", file=sys.stderr)
        return 1

    pending = sum(c.label == LABEL_PENDING for c in clips if c.game_id in games)
    if pending:
        print(f"[!] {pending} clipes pendentes nos jogos avaliados — anote antes de confiar no resultado.")

    refractory = bundle.refractory_frames if args.refractory is None else args.refractory
    LearnedShootingClassifier.from_bundle(bundle)       # recusa features que não batem com as atuais
    methods = {
        "regra": (RULE_WINDOW_SIZE, lambda windows: load_or_score_rule(layout, windows, args.min_crop_height),
                  RULE_ENTER_SCORE, RULE_EXIT_SCORE, 0),
        "modelo": (bundle.window_size, lambda windows: score_shots(windows, bundle.model),
                   bundle.enter_score, bundle.exit_score, refractory),
    }
    report: Dict = {"split": args.split, "games": games, "tolerance_s": args.tolerance, "methods": {}}
    print(f"[*] jogos ({args.split}): {games}\n")

    for window in dict.fromkeys(w for w, *_ in methods.values()):
        prebuild_windows(layout, games, window, args.min_crop_height, args.workers)

    for name, (window, score, enter, exit_, refr) in methods.items():
        scored = []
        with step(f"Pontuando os jogos com: {name}", spinner=False), game_progress(name) as on_progress:
            for game_id in games:
                tracks = GameTracks.load(layout.tracks_path(game_id))
                windows = load_or_build_game_windows(
                    layout, game_id, window, args.min_crop_height,
                    on_frame=lambda done, total, g=game_id: on_progress(g, done, total),
                )
                scored.append((tracks, score(windows)))

        metrics = evaluate(scored, clips, enter, exit_, args.tolerance, refr)
        print_metrics(name, metrics, enter, exit_)
        entry = {"enter": enter, "exit": exit_, "refractory": refr, **metrics.as_dict()}

        ratio = exit_ / enter
        sweep = []
        for sweep_enter in SWEEP_ENTER:
            m = evaluate(scored, clips, float(sweep_enter), float(sweep_enter * ratio), args.tolerance, refr)
            sweep.append({"enter": float(sweep_enter), **m.as_dict()})
            if args.sweep:
                print_metrics("", m, float(sweep_enter), round(float(sweep_enter * ratio), 3))
        entry["sweep"] = sweep
        entry["best_f1_in_sweep"] = max(s["f1"] for s in sweep)
        report["methods"][name] = entry

        if args.export_unlabeled and metrics.unlabeled_events:
            fps = {tracks.game_id: tracks.fps for tracks, _ in scored}
            for e in metrics.unlabeled_events:
                second = int(round(fps[e.game_id]))
                new = Clip(e.game_id, e.track_id, e.frame_id, max(0, e.frame_id - second),
                           e.frame_id + second, source=f"eval-{name}", rule_score=round(e.score, 4))
                clips = merge_new_clips(clips, [new], merge_frames=int(round(args.tolerance * second)))
            print(f"         {len(metrics.unlabeled_events)} previsões sem rótulo exportadas para clips.csv")
        print()

    if args.export_unlabeled:
        save_clips(layout.clips_csv, clips)

    rule, model = report["methods"]["regra"], report["methods"]["modelo"]
    better = model["f1"] > rule["f1"]
    print(f"[*] F1 no ponto de operação: modelo {model['f1']:.3f} x regra {rule['f1']:.3f} -> "
          f"{'modelo SUPERA a regra' if better else 'modelo NÃO supera a regra'}")
    print(f"[*] melhor F1 na varredura:  modelo {model['best_f1_in_sweep']:.3f} x regra {rule['best_f1_in_sweep']:.3f}")
    if model["fp_unlabeled"] or rule["fp_unlabeled"]:
        print("[!] há previsões sem rótulo: precisão é limite inferior (use --export-unlabeled e anote).")

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(f"[*] relatório: {args.output_json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
