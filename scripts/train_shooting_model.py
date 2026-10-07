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

import numpy as np
import sklearn

from src.actions.learned_shooting_classifier import DEFAULT_SHOOTING_MODEL_PATH, ShootingModelBundle
from src.actions.shot_dataset import GameSplit, ShotDatasetLayout, dataset_fingerprint, load_clips
from src.actions.shot_dataset.training import (
    build_window_dataset,
    train_shooting_gbm,
    tune_event_threshold,
)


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
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    layout = ShotDatasetLayout(args.dataset_dir)
    if not layout.splits_json.exists():
        print("ERROR: sem splits.json — rode `scripts/shot_dataset.py split`.", file=sys.stderr)
        return 1
    split = GameSplit.load(layout.splits_json)
    split.check_covers(layout.game_ids())
    clips = load_clips(layout.clips_csv)

    dataset = build_window_dataset(
        layout, clips, split.train,
        window_size=args.window,
        jitter_frames=args.jitter,
        negative_stride=args.negative_stride,
        min_crop_height_px=args.min_crop_height,
    )
    print(f"[*] jogos de treino: {split.train}")
    print(f"[*] janelas: {len(dataset.y)} ({int(dataset.y.sum())} de arremesso), "
          f"{len(set(dataset.clip_ids))} clipes, {len(dataset.dropped_clips)} sem janela completa")

    wrist_max = dataset.X[:, dataset.feature_names.index("wrist_rel_max")]
    gated = int(((wrist_max < 0.0) | np.isnan(wrist_max))[dataset.y == 1].sum())
    print(f"[*] janelas de arremesso descartadas pelo filtro do punho: {gated}/{int(dataset.y.sum())}")

    model, report = train_shooting_gbm(dataset, n_splits=args.cv_folds, seed=args.seed)
    event_cv = {}
    if report.cv:
        print("[*] validação cruzada por jogo (nível de janela):")
        for key, value in report.cv.items():
            print(f"    {key:<22} {value}")
        print("[*] escolhendo o limiar por evento nos jogos de treino (fora da amostra)...")
        report.enter_score, report.exit_score, event_cv = tune_event_threshold(
            layout, clips, report.fold_models, args.window, args.min_crop_height, args.tolerance,
        )
        print(f"    por evento no limiar escolhido: {event_cv}")
    else:
        print("[!] < 2 jogos de treino: sem validação cruzada, limiar padrão 0.5.")
    print(f"[*] histerese: enter={report.enter_score} exit={report.exit_score}")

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
    ).save(args.output)
    args.output.with_suffix(".json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n")
    print(f"[*] modelo salvo em {args.output} (+ {args.output.with_suffix('.json').name})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
