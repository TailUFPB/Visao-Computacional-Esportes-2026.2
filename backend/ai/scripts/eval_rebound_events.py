"""Avaliação por EVENTO do detector de rebote nos jogos de validação (baseline x modelo).

Evento = borda de subida do estado do detector de rebote num track. Uma
previsão acerta se cai no mesmo jogador e a até --tolerance segundos da
posse marcada; cada rebote casa com uma previsão só. Rebotes sem posse
marcada (rotulados antes da marcação) ficam fora do gabarito, e previsões
sobre eles são ignoradas.

Baseline: o detector vê o jogador com a bola (player-in-possession) de 0,5 a
5 s depois do arremesso de outro jogador. Previsões fora de qualquer clipe
rotulado contam como FP sem rótulo: use --export-unlabeled e anote.

Uso:
    uv run python scripts/eval_rebound_events.py
    uv run python scripts/eval_rebound_events.py --sweep
    uv run python scripts/eval_rebound_events.py --export-unlabeled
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

from src.actions.learned_shooting_classifier import DEFAULT_SHOOTING_MODEL_PATH, ShootingModelBundle
from src.actions.shot_dataset import (
    LABEL_PENDING,
    LABEL_REBOUND,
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
from src.actions.shot_dataset.rebound import (
    CONTEXT_FEATURES,
    DEFAULT_REBOUND_MODEL_PATH,
    REBOUND_TARGET,
    ReboundClassifier,
    ReboundHeuristicClassifier,
    build_context_factory,
    games_with_rebounds,
)
from src.actions.shot_dataset.window_cache import load_or_build_game_windows, score_rebounds
from src.actions.window_features import WindowFeatureBuilder
from src.core.console import step
from src.core.progress import game_progress

from train_shooting_model import prebuild_windows

SWEEP_ENTER = np.round(np.arange(0.2, 0.95, 0.05), 2)
BASELINE_ENTER, BASELINE_EXIT = 0.5, 0.3


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset-dir", type=Path, default=ShotDatasetLayout().root)
    parser.add_argument("--model", type=Path, default=Path(DEFAULT_REBOUND_MODEL_PATH))
    parser.add_argument("--shot-model", type=Path, default=Path(DEFAULT_SHOOTING_MODEL_PATH))
    parser.add_argument("--shot-events-dir", type=Path, default=Path("outputs/rebound/shot_events"))
    parser.add_argument("--split", choices=("val", "train", "test"), default="val")
    parser.add_argument("--games", nargs="+", default=None, help="Avalia só estes jogos do split.")
    parser.add_argument("--tolerance", type=float, default=1.0, help="Segundos.")
    parser.add_argument("--min-crop-height", type=int, default=64)
    parser.add_argument("--sweep", action="store_true", help="Tabela precision/recall por limiar.")
    parser.add_argument("--export-unlabeled", action="store_true",
                        help="Acrescenta as previsões sem rótulo em clips.csv (source=eval-rebote-<método>).")
    parser.add_argument("--output-json", type=Path, default=Path("outputs/rebound/eval_events.json"))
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
                         tolerance_frames=int(round(tolerance_s * tracks.fps)),
                         positive_label=LABEL_REBOUND, require_moment=True)
        total.tp += m.tp
        total.fn += m.fn
        total.fp_confirmed += m.fp_confirmed
        total.fp_unlabeled += m.fp_unlabeled
        total.ignored += m.ignored
        total.unlabeled_events += m.unlabeled_events
    return total


def print_metrics(name: str, m: EventMetrics, enter: float, exit_: float) -> None:
    print(f"{name:<9} enter={enter:<5} exit={exit_:<6} P={m.precision:.3f} R={m.recall:.3f} "
          f"F1={m.f1:.3f}  TP={m.tp} FP={m.fp} (sem rótulo {m.fp_unlabeled}) FN={m.fn} ign={m.ignored}")


def load_bundle(path: Path, games: List[str], split: str) -> ShootingModelBundle:
    bundle = ShootingModelBundle.load(path)
    if bundle.metadata.get("target") != REBOUND_TARGET:
        raise ValueError(f"{path} não é um modelo de rebote (target={bundle.metadata.get('target')!r}).")
    expected = WindowFeatureBuilder().feature_names + list(CONTEXT_FEATURES)
    if bundle.feature_names != expected:
        raise ValueError(f"{path}: features não batem com as atuais. Retreine o modelo.")
    leaked = set(bundle.metadata.get("train_games", [])) & set(games)
    if split == "val" and leaked:
        raise ValueError(f"o modelo foi treinado com jogos de validação: {sorted(leaked)}")
    return bundle


def export_unlabeled(clips: List[Clip], events, fps: Dict[str, float], name: str, tolerance_s: float) -> List[Clip]:
    for e in events:
        second = int(round(fps[e.game_id]))
        new = Clip(e.game_id, e.track_id, e.frame_id, max(0, e.frame_id - second), e.frame_id + second,
                   source=f"eval-rebote-{name}", rule_score=round(e.score, 4))
        clips = merge_new_clips(clips, [new], merge_frames=int(round(tolerance_s * second)))
    return clips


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
    if not args.games:
        annotated = games_with_rebounds(clips, games)
        skipped = [g for g in games if g not in annotated]
        if skipped:
            print(f"[!] jogos sem rebote marcado, fora da avaliação: {skipped}")
        games = annotated
    if not games:
        print(f"ERROR: nenhum jogo do split {args.split} tem rebote marcado.", file=sys.stderr)
        return 1
    for path, what in ((args.model, "train_rebound_model.py"), (args.shot_model, "train_shooting_model.py")):
        if not path.exists():
            print(f"ERROR: {path} não encontrado (rode {what}).", file=sys.stderr)
            return 1
    try:
        bundle = load_bundle(args.model, games, args.split)
    except ValueError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1

    pending = sum(c.label == LABEL_PENDING for c in clips if c.game_id in games)
    if pending:
        print(f"[!] {pending} clipes pendentes nos jogos avaliados — anote antes de confiar no resultado.")
    unmarked = sum(c.label == LABEL_REBOUND and not c.moment_marked for c in clips if c.game_id in games)
    if unmarked:
        print(f"[!] {unmarked} rebotes sem posse marcada nos jogos avaliados (fora do gabarito).")

    window = bundle.window_size
    shot_window = ShootingModelBundle.load(args.shot_model).window_size
    for w in dict.fromkeys((shot_window, window)):
        prebuild_windows(layout, games, w, args.min_crop_height, args.workers)
    context = build_context_factory(layout, games, args.shot_model, window, args.shot_events_dir)
    methods = {
        "baseline": (lambda t: ReboundHeuristicClassifier(context.context(t), window, t.fps),
                     BASELINE_ENTER, BASELINE_EXIT, 0),
        "modelo": (lambda t: ReboundClassifier(bundle.model, context.context(t), min_window_frames=window),
                   bundle.enter_score, bundle.exit_score, bundle.refractory_frames),
    }
    report: Dict = {"split": args.split, "games": games, "tolerance_s": args.tolerance, "methods": {}}
    print(f"[*] jogos ({args.split}): {games}\n")

    for name, (make_classifier, enter, exit_, refr) in methods.items():
        scored = []
        with step(f"Pontuando os jogos com: {name}", spinner=False), game_progress(name) as on_progress:
            for game_id in games:
                tracks = GameTracks.load(layout.tracks_path(game_id))
                windows = load_or_build_game_windows(
                    layout, game_id, window, args.min_crop_height,
                    on_frame=lambda done, total, g=game_id: on_progress(g, done, total),
                )
                scored.append((tracks, score_rebounds(windows, make_classifier(tracks))))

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
            clips = export_unlabeled(clips, metrics.unlabeled_events, fps, name, args.tolerance)
            print(f"          {len(metrics.unlabeled_events)} previsões sem rótulo exportadas para clips.csv")
        print()

    if args.export_unlabeled:
        save_clips(layout.clips_csv, clips)

    base, model = report["methods"]["baseline"], report["methods"]["modelo"]
    print(f"[*] F1 no ponto de operação: modelo {model['f1']:.3f} x baseline {base['f1']:.3f}")
    if model["fp_unlabeled"] or base["fp_unlabeled"]:
        print("[!] há previsões sem rótulo: precisão é limite inferior (use --export-unlabeled e anote).")
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(f"[*] relatório: {args.output_json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
