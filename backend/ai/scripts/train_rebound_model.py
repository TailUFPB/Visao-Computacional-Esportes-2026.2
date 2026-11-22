"""Treina o detector de rebote (GBM sobre pose + contexto do lance).

Mesmo fluxo do train_shooting_model.py: só os jogos de TREINO de
splits.json, validação cruzada agrupada por jogo, limiar de entrada da
histerese escolhido pelo F1 por evento (cada jogo reprocessado com o modelo
do fold que não o viu) e o modelo final ajustado em todos os jogos de treino.

Positivos: janelas a ±jitter frames da posse marcada (e 2x na anotação).
Rebotes rotulados antes da marcação da posse ficam de fora. Negativos:
clipes no_shot e shot. Jogos de treino sem nenhum rebote marcado ficam de
fora (os rebotes não anotados virariam negativos falsos). O contexto usa os eventos do modelo de arremesso
(--shot-model), guardados por jogo em outputs/rebound/shot_events/.

Uso:
    uv run python scripts/train_rebound_model.py
    uv run python scripts/train_rebound_model.py --window 30 --output models/rebound/rebound_gbm.joblib
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

# scripts/ esta fora do PYTHONPATH default — adiciona a raiz do projeto.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.core.console import silence_library_noise

silence_library_noise()

import numpy as np
import sklearn

from src.actions.learned_shooting_classifier import DEFAULT_SHOOTING_MODEL_PATH, ShootingModelBundle
from src.actions.shot_dataset import LABEL_REBOUND, GameSplit, ShotDatasetLayout, dataset_fingerprint, load_clips
from src.actions.shot_dataset.rebound import (
    DEFAULT_REBOUND_MODEL_PATH,
    REBOUND_TARGET,
    ReboundClassifier,
    build_context_factory,
    games_with_rebounds,
)
from src.actions.shot_dataset.window_cache import score_rebounds
from src.actions.shot_dataset.training import build_window_dataset, train_shooting_gbm, tune_event_threshold
from src.core.console import console, info, step
from src.core.progress import game_progress, progress_bar

from train_shooting_model import _metrics_table, prebuild_windows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset-dir", type=Path, default=ShotDatasetLayout().root)
    parser.add_argument("--output", type=Path, default=Path(DEFAULT_REBOUND_MODEL_PATH))
    parser.add_argument("--shot-model", type=Path, default=Path(DEFAULT_SHOOTING_MODEL_PATH),
                        help="Modelo de arremesso que gera o contexto (frames desde o arremesso).")
    parser.add_argument("--shot-events-dir", type=Path, default=Path("outputs/rebound/shot_events"))
    parser.add_argument("--window", type=int, default=30, help="Janela em frames (~1 s @ 30 fps).")
    parser.add_argument("--jitter", type=int, default=3, help="Janelas positivas a até ±N frames da posse.")
    parser.add_argument("--negative-stride", type=int, default=3)
    parser.add_argument("--min-crop-height", type=int, default=64)
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--tolerance", type=float, default=1.0, help="Segundos (casamento por evento).")
    parser.add_argument("--refractory", type=int, default=45, help="Frames sem novo disparo do mesmo track.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=2,
                        help="Processos montando o cache de janelas dos jogos em paralelo (1 = sem paralelo).")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    layout = ShotDatasetLayout(args.dataset_dir)
    if not layout.splits_json.exists():
        console.print("[bold red]✘[/] sem splits.json — rode `scripts/shot_dataset.py split`.")
        return 1
    if not args.shot_model.exists():
        console.print(f"[bold red]✘[/] modelo de arremesso {args.shot_model} não encontrado.")
        return 1
    split = GameSplit.load(layout.splits_json)
    split.check_covers(layout.game_ids())
    shot_bundle = ShootingModelBundle.load(args.shot_model)
    leaked = set(shot_bundle.metadata.get("train_games", [])) & set(split.val)
    if leaked:
        console.print(f"[bold red]✘[/] o modelo de arremesso viu jogos de validação: {sorted(leaked)}")
        return 1
    clips = load_clips(layout.clips_csv)
    train_games = games_with_rebounds(clips, split.train)
    skipped = [g for g in split.train if g not in train_games]

    console.rule("[bold]Treino do detector de rebote")
    info("treino", f"{len(train_games)} jogos com rebote: {', '.join(train_games)}")
    if skipped:
        info("sem rebote", f"{len(skipped)} jogos fora: {', '.join(skipped)}", "yellow")
    info("validação", f"{len(split.val)} jogos: {', '.join(split.val)}")
    if len(train_games) < 2:
        console.print("[bold red]✘[/] menos de 2 jogos de treino com rebote marcado: anote mais rebotes.")
        return 1
    marked = sum(c.label == LABEL_REBOUND and c.moment_marked for c in clips if c.game_id in train_games)
    unmarked = sum(c.label == LABEL_REBOUND and not c.moment_marked for c in clips if c.game_id in train_games)
    info("rebotes", f"{marked} com posse marcada, {unmarked} sem (fora do treino)", "yellow" if unmarked else "white")

    for window in dict.fromkeys((shot_bundle.window_size, args.window)):
        prebuild_windows(layout, train_games, window, args.min_crop_height, args.workers)

    with step("Eventos do modelo de arremesso (contexto)", spinner=False), progress_bar("jogos") as progress:
        task = progress.add_task("", total=len(train_games))
        context = build_context_factory(
            layout, train_games, args.shot_model, args.window, args.shot_events_dir,
            on_game=lambda done, total: progress.update(task, completed=done, total=total),
        )

    with step("Montando janelas dos clipes", spinner=False), game_progress("janelas") as on_progress:
        dataset = build_window_dataset(
            layout, clips, train_games, window_size=args.window, jitter_frames=args.jitter,
            negative_stride=args.negative_stride, min_crop_height_px=args.min_crop_height,
            on_progress=on_progress, positive_label=LABEL_REBOUND, require_moment=True, context=context,
        )
    info("janelas", f"{len(dataset.y)} ({int(dataset.y.sum())} de rebote)")
    info("clipes", f"{len(set(dataset.clip_ids))}, {len(dataset.dropped_clips)} sem janela completa")
    since = dataset.X[:, dataset.feature_names.index("frames_since_shot")]
    gated = int(np.isnan(since)[dataset.y == 1].sum())
    info("filtro arremesso", f"{gated}/{int(dataset.y.sum())} janelas de rebote sem arremesso detectado antes",
         "yellow" if gated else "white")

    with step("Validação cruzada por jogo + modelo final", spinner=False), progress_bar("folds") as progress:
        task = progress.add_task("", total=None)
        model, report = train_shooting_gbm(
            dataset, n_splits=args.cv_folds, seed=args.seed,
            on_fold=lambda done, total: progress.update(task, completed=done, total=total),
        )

    def make_scorer(tracks, windows, fold_model):
        return score_rebounds(windows, ReboundClassifier(fold_model, context.context(tracks), args.window))

    event_cv = {}
    if report.cv:
        console.print(_metrics_table("Validação cruzada (nível de janela)", report.cv))
        with step("Escolhendo o limiar por evento (fora da amostra)", spinner=False), \
                game_progress("limiar") as on_progress:
            report.enter_score, report.exit_score, event_cv = tune_event_threshold(
                layout, clips, report.fold_models, args.window, args.min_crop_height, args.tolerance,
                on_progress=on_progress, refractory_frames=args.refractory, make_scorer=make_scorer,
                positive_label=LABEL_REBOUND, require_moment=True,
            )
        console.print(_metrics_table("Por evento no limiar escolhido", event_cv))
    else:
        console.print("[yellow]![/] < 2 jogos de treino: sem validação cruzada, limiar padrão 0.5.")
    info("histerese", f"enter={report.enter_score} exit={report.exit_score} refratário={args.refractory}", "bold")

    metadata = {
        "target": REBOUND_TARGET,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset_fingerprint": dataset_fingerprint(layout),
        "shot_model": str(args.shot_model),
        "train_games": train_games,
        "val_games": split.val,
        "n_windows": report.n_windows,
        "n_positive": report.n_positive,
        "cv": report.cv,
        "cv_events": event_cv,
        "params": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "sklearn_version": sklearn.__version__,
    }
    ShootingModelBundle(
        model=model, feature_names=dataset.feature_names, window_size=args.window,
        enter_score=report.enter_score, exit_score=report.exit_score,
        metadata=metadata, refractory_frames=args.refractory,
    ).save(args.output)
    args.output.with_suffix(".json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n")
    console.print(f"[bold green]✔[/] Modelo salvo em {args.output} [dim](+ {args.output.with_suffix('.json').name})[/]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
