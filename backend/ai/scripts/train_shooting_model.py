"""Treina o classificador de arremesso (GBM sobre features da janela).

Usa só os jogos de TREINO de splits.json. A validação cruzada é agrupada
por jogo (escolhe o limiar de entrada da histerese); o modelo final é
ajustado em todos os jogos de treino. A comparação com a regra, por
evento e nos jogos de validação, é feita por eval_shooting_events.py.

Uso:
    uv run python scripts/train_shooting_model.py
    uv run python scripts/train_shooting_model.py --window 30 --output models/shooting/shot_gbm.joblib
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
from rich.table import Table

from src.actions.learned_shooting_classifier import DEFAULT_SHOOTING_MODEL_PATH, ShootingModelBundle
from src.actions.shot_dataset import GameSplit, ShotDatasetLayout, dataset_fingerprint, load_clips
from src.actions.shot_dataset.training import (
    build_window_dataset,
    train_shooting_gbm,
    tune_event_threshold,
)
from src.actions.shot_dataset.window_cache import prebuild_game_windows
from src.core.console import console, info, step
from src.core.progress import game_progress, progress_bar


def _metrics_table(title: str, metrics: dict) -> Table:
    table = Table(title=title, title_justify="left", title_style="bold", min_width=48)
    table.add_column("métrica", style="dim")
    table.add_column("valor", justify="right")
    for key, value in metrics.items():
        table.add_row(key, f"{value:.4f}" if isinstance(value, float) else str(value))
    return table


def prebuild_windows(layout: ShotDatasetLayout, games, window: int, min_crop_height: int, workers: int) -> None:
    """Monta em paralelo o cache de janelas dos jogos que ainda não têm (window_cache)."""
    if workers <= 1:
        return          # o cache é montado jogo a jogo, com barra por frame, onde for usado
    with step(f"Cache de janelas ({workers} processos)", spinner=False), progress_bar("jogos") as progress:
        task = progress.add_task("", total=len(games))
        prebuild_game_windows(layout, games, window, min_crop_height, workers=workers,
                              on_game=lambda done, total: progress.update(task, completed=done, total=total))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset-dir", type=Path, default=ShotDatasetLayout().root)
    parser.add_argument("--output", type=Path, default=Path(DEFAULT_SHOOTING_MODEL_PATH))
    parser.add_argument("--window", type=int, default=30, help="Janela em frames (~1 s @ 30 fps).")
    parser.add_argument("--jitter", type=int, default=3,
                        help="Janelas positivas terminando a até ±N frames do release.")
    parser.add_argument("--negative-stride", type=int, default=3)
    parser.add_argument("--min-crop-height", type=int, default=64)
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--tolerance", type=float, default=1.0,
                        help="Segundos (casamento por evento na escolha do limiar, igual à avaliação).")
    parser.add_argument("--refractory", type=int, default=45,
                        help="Frames sem novo disparo do mesmo track após um arremesso (~1,5 s).")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--defender-negatives", action="store_true",
                        help="Soma ao treino, como 'não', os jogadores colados em quem arremessou "
                             "(src/actions/shot_dataset/defenders.py). Nada vai para o clips.csv.")
    parser.add_argument("--workers", type=int, default=2,
                        help="Processos montando o cache de janelas dos jogos em paralelo (1 = sem paralelo).")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    layout = ShotDatasetLayout(args.dataset_dir)
    if not layout.splits_json.exists():
        console.print("[bold red]✘[/] sem splits.json — rode `scripts/shot_dataset.py split`.")
        return 1
    split = GameSplit.load(layout.splits_json)
    split.check_covers(layout.game_ids())
    clips = load_clips(layout.clips_csv)

    console.rule("[bold]Treino do modelo de arremesso")
    info("dataset", str(args.dataset_dir))
    info("treino", f"{len(split.train)} jogos: {', '.join(split.train)}")
    info("validação", f"{len(split.val)} jogos: {', '.join(split.val)}")
    info("janela", f"{args.window} frames")
    prebuild_windows(layout, split.train, args.window, args.min_crop_height, args.workers)

    with step("Montando janelas dos clipes", spinner=False), game_progress("janelas") as on_progress:
        dataset = build_window_dataset(
            layout, clips, split.train,
            window_size=args.window,
            jitter_frames=args.jitter,
            negative_stride=args.negative_stride,
            min_crop_height_px=args.min_crop_height,
            on_progress=on_progress,
            defender_negatives=args.defender_negatives,
        )
    info("janelas", f"{len(dataset.y)} ({int(dataset.y.sum())} de arremesso)")
    if args.defender_negatives:
        info("defensores", f"{dataset.n_defender_clips} negativos colados no arremessador, "
                           f"{dataset.n_defender_windows} janelas")
    info("clipes", f"{len(set(dataset.clip_ids))}, {len(dataset.dropped_clips)} sem janela completa")

    wrist_max = dataset.X[:, dataset.feature_names.index("wrist_rel_max")]
    gated = int(((wrist_max < 0.0) | np.isnan(wrist_max))[dataset.y == 1].sum())
    info("filtro punho", f"{gated}/{int(dataset.y.sum())} janelas de arremesso descartadas", "yellow" if gated else "white")

    with step("Validação cruzada por jogo + modelo final", spinner=False), progress_bar("folds") as progress:
        task = progress.add_task("", total=None)
        model, report = train_shooting_gbm(
            dataset, n_splits=args.cv_folds, seed=args.seed,
            on_fold=lambda done, total: progress.update(task, completed=done, total=total),
        )
    event_cv = {}
    if report.cv:
        console.print(_metrics_table("Validação cruzada (nível de janela)", report.cv))
        with (step("Escolhendo o limiar por evento (fora da amostra)", spinner=False),
              game_progress("limiar") as on_progress):
            report.enter_score, report.exit_score, event_cv = tune_event_threshold(
                layout, clips, report.fold_models, args.window, args.min_crop_height, args.tolerance,
                on_progress=on_progress, refractory_frames=args.refractory,
            )
        console.print(_metrics_table("Por evento no limiar escolhido", event_cv))
    else:
        console.print("[yellow]![/] < 2 jogos de treino: sem validação cruzada, limiar padrão 0.5.")
    info("histerese", f"enter={report.enter_score} exit={report.exit_score} refratário={args.refractory}", "bold")

    metadata = {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset_fingerprint": dataset_fingerprint(layout),
        "train_games": split.train,
        "val_games": split.val,
        "n_windows": report.n_windows,
        "n_positive": report.n_positive,
        "cv": report.cv,
        "cv_events": event_cv,
        "params": vars(args) | {"dataset_dir": str(args.dataset_dir), "output": str(args.output)},
        "sklearn_version": sklearn.__version__,
    }
    ShootingModelBundle(
        model=model,
        feature_names=dataset.feature_names,
        window_size=args.window,
        enter_score=report.enter_score,
        exit_score=report.exit_score,
        metadata=metadata,
        refractory_frames=args.refractory,
    ).save(args.output)
    args.output.with_suffix(".json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n")
    console.print(f"[bold green]✔[/] Modelo salvo em {args.output} [dim](+ {args.output.with_suffix('.json').name})[/]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
