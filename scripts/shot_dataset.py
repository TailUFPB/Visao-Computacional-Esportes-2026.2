"""Gestão do dataset de clipes de arremesso (data/shooting/).

Subcomandos:
    mine    pré-anotação: roda a regra sobre os caches e acrescenta candidatos em clips.csv
    split   define os jogos de treino e de validação (splits.json)
    status  contagens de rótulos por jogo/origem e o que falta anotar
    freeze  congela uma versão (MANIFEST.json com sha256) para subir ao Drive

Uso:
    uv run python scripts/shot_dataset.py mine
    uv run python scripts/shot_dataset.py split --val-games LPB1_Jogo11 LPB3_Jogo4
    uv run python scripts/shot_dataset.py split --add --val-games LPB2_Jogo5   # jogos novos
    uv run python scripts/shot_dataset.py status
    uv run python scripts/shot_dataset.py freeze --version v1
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

# scripts/ esta fora do PYTHONPATH default — adiciona a raiz do projeto.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.actions.learned_shooting_classifier import create_shooting_state_manager
from src.actions.shot_dataset import (
    LABEL_REBOUND,
    GameSplit,
    GameTracks,
    MiningConfig,
    ShotDatasetLayout,
    extend_game_split,
    load_clips,
    make_game_split,
    merge_new_clips,
    mine_candidates,
    replay_game,
    save_clips,
    write_manifest,
)


def cmd_mine(args: argparse.Namespace, layout: ShotDatasetLayout) -> int:
    config = MiningConfig(
        score_threshold=args.score_threshold,
        random_per_minute=args.random_per_minute,
        seed=args.seed,
    )
    games = args.games or layout.game_ids()
    if not games:
        print(f"ERROR: nenhum cache em {layout.tracks_dir} (rode extract_shot_tracks.py).", file=sys.stderr)
        return 1

    for game_id in games:
        tracks = GameTracks.load(layout.tracks_path(game_id))
        # Sempre a regra (model_path=None): o pré-anotador não depende do modelo
        replay = replay_game(tracks, create_shooting_state_manager(model_path=None),
                             min_crop_height_px=args.min_crop_height)
        candidates = mine_candidates(tracks, replay, config)
        # Relê o CSV só agora, depois do replay (lento): rótulos gravados enquanto
        # isso, por um anotador aberto, não se perdem.
        clips = load_clips(layout.clips_csv)
        before = len(clips)
        clips = merge_new_clips(clips, candidates, int(round(config.merge_window_s * tracks.fps)))
        save_clips(layout.clips_csv, clips)
        by_source = Counter(c.source for c in candidates)
        print(f"[*] {game_id}: {len(candidates)} candidatos {dict(by_source)} -> "
              f"{len(clips) - before} novos em clips.csv")
    print(f"[*] {layout.clips_csv}: {len(load_clips(layout.clips_csv))} clipes")
    return 0


def cmd_split(args: argparse.Namespace, layout: ShotDatasetLayout) -> int:
    if args.add:
        if not layout.splits_json.exists():
            print(f"ERROR: {layout.splits_json} não existe; rode `split` sem --add.", file=sys.stderr)
            return 1
        old = GameSplit.load(layout.splits_json)
        try:
            split = extend_game_split(old, layout.game_ids(), args.val_games or [])
        except ValueError as e:
            print(f"ERROR: {e}", file=sys.stderr)
            return 1
        split.save(layout.splits_json)
        print(f"[*] treino +{sorted(set(split.train) - set(old.train))}")
        print(f"[*] validação +{sorted(set(split.val) - set(old.val))}")
        return 0
    if layout.splits_json.exists() and not args.force:
        print(f"ERROR: {layout.splits_json} já existe. Trocar o split invalida comparações "
              "anteriores; use --force se for isso mesmo.", file=sys.stderr)
        return 1
    games = layout.game_ids()
    if args.val_games:
        unknown = set(args.val_games) - set(games)
        if unknown:
            print(f"ERROR: jogos sem cache: {sorted(unknown)}", file=sys.stderr)
            return 1
        split = GameSplit(train=[g for g in games if g not in args.val_games], val=sorted(args.val_games))
    else:
        split = make_game_split(games, args.val_fraction, args.seed)
    split.save(layout.splits_json)
    print(f"[*] treino ({len(split.train)}): {split.train}")
    print(f"[*] validação ({len(split.val)}): {split.val}")
    return 0


def cmd_status(args: argparse.Namespace, layout: ShotDatasetLayout) -> int:
    clips = load_clips(layout.clips_csv)
    split = GameSplit.load(layout.splits_json) if layout.splits_json.exists() else None
    labels = ("shot", "no_shot", LABEL_REBOUND, "unsure", "")

    print(f"{'jogo':<24}{'split':<7}" + "".join(f"{(l or 'pendente'):>10}" for l in labels))
    for game_id in sorted({c.game_id for c in clips} | set(layout.game_ids())):
        counts = Counter(c.label for c in clips if c.game_id == game_id)
        side = "" if split is None else ("val" if game_id in split.val else "train" if game_id in split.train else "??")
        print(f"{game_id:<24}{side:<7}" + "".join(f"{counts[l]:>10}" for l in labels))

    print(f"\n{'origem':<24}{'':<7}" + "".join(f"{(l or 'pendente'):>10}" for l in labels))
    for source in sorted({c.source for c in clips}):
        counts = Counter(c.label for c in clips if c.source == source)
        print(f"{source:<24}{'':<7}" + "".join(f"{counts[l]:>10}" for l in labels))
    if split is None:
        print("\n[!] sem splits.json — rode `shot_dataset.py split`.")
    return 0


def cmd_freeze(args: argparse.Namespace, layout: ShotDatasetLayout) -> int:
    manifest = write_manifest(layout, args.version)
    print(f"[*] {layout.manifest_json}: versão {manifest['version']}, "
          f"{len(manifest['files'])} arquivos, rótulos {manifest['labels']}")
    print(f"[*] Suba a pasta {layout.root}/ para o Drive em datasets/shooting/{args.version}/ "
          "(ver docs/shooting_model.md).")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset-dir", type=Path, default=ShotDatasetLayout().root)
    sub = parser.add_subparsers(dest="command", required=True)

    mine = sub.add_parser("mine", help="gera candidatos com a regra")
    mine.add_argument("--games", nargs="*", help="Default: todos os caches.")
    mine.add_argument("--score-threshold", type=float, default=MiningConfig.score_threshold)
    mine.add_argument("--random-per-minute", type=float, default=MiningConfig.random_per_minute)
    mine.add_argument("--min-crop-height", type=int, default=64)
    mine.add_argument("--seed", type=int, default=0)

    split = sub.add_parser("split", help="define treino/validação por jogo")
    split.add_argument("--val-games", nargs="*")
    split.add_argument("--val-fraction", type=float, default=0.3)
    split.add_argument("--seed", type=int, default=0)
    split.add_argument("--force", action="store_true")
    split.add_argument("--add", action="store_true",
                       help="mantém o split atual e acrescenta os jogos novos (--val-games vão para validação)")

    sub.add_parser("status", help="contagens de rótulos")

    freeze = sub.add_parser("freeze", help="congela uma versão do dataset")
    freeze.add_argument("--version", required=True)

    args = parser.parse_args()
    layout = ShotDatasetLayout(args.dataset_dir)
    handlers = {"mine": cmd_mine, "split": cmd_split, "status": cmd_status, "freeze": cmd_freeze}
    return handlers[args.command](args, layout)


if __name__ == "__main__":
    sys.exit(main())
