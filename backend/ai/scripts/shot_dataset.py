"""Gestão do dataset de clipes de arremesso (data/shooting/).

Subcomandos:
    mine    pré-anotação: roda a regra sobre os caches e acrescenta candidatos em clips.csv
    mine-rebounds  candidatos a rebote: jogadores perto do aro depois dos arremessos rotulados
    split   define os jogos de treino e de validação (splits.json)
    status  contagens de rótulos por jogo/origem e o que falta anotar
    freeze  congela uma versão (MANIFEST.json com sha256) para subir ao Drive
    merge-outcomes  junta clipes, rótulos, resultados, tipos, aros e caches de outra cópia do dataset

Uso:
    uv run python scripts/shot_dataset.py mine
    uv run python scripts/shot_dataset.py split --val-games LPB1_Jogo11 LPB3_Jogo4
    uv run python scripts/shot_dataset.py split --add --val-games LPB2_Jogo5   # jogos novos
    uv run python scripts/shot_dataset.py status
    uv run python scripts/shot_dataset.py freeze --version v1
    uv run python scripts/shot_dataset.py merge-outcomes --from data/shooting_pedro --dry-run

merge-outcomes serve para várias pessoas anotarem em cópias diferentes do
dataset. Acrescenta os clipes e os caches que faltam aqui e só preenche o que
está pendente: nada é sobrescrito, e as divergências aparecem como conflito.
A única exceção é no_shot aqui e rebound lá, que vira rebound. Rode com
--dry-run antes.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from collections import Counter
from pathlib import Path

# scripts/ esta fora do PYTHONPATH default — adiciona a raiz do projeto.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.actions.learned_shooting_classifier import create_shooting_state_manager
from src.actions.shot_dataset import (
    LABEL_REBOUND,
    LABEL_SHOT,
    SHOT_TYPE_NAMES,
    GameSplit,
    GameTracks,
    MiningConfig,
    ShotDatasetLayout,
    extend_game_split,
    load_clips,
    load_rims,
    merge_labels,
    merge_outcomes,
    make_game_split,
    merge_new_clips,
    mine_candidates,
    replay_game,
    save_clips,
    save_rims,
    update_clips,
    write_manifest,
)
from src.actions.shot_dataset.rebound import ReboundMiningConfig, mine_rebound_candidates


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


def cmd_mine_rebounds(args: argparse.Namespace, layout: ShotDatasetLayout) -> int:
    """Candidatos a rebote: jogadores perto do aro logo depois de cada arremesso já rotulado."""
    config = ReboundMiningConfig(max_players=args.max_players)
    games = args.games or layout.game_ids()
    rims = load_rims(layout.rims_json)
    for game_id in games:
        tracks = GameTracks.load(layout.tracks_path(game_id))
        clips = load_clips(layout.clips_csv)
        if not any(c.game_id == game_id and c.label == LABEL_SHOT for c in clips):
            print(f"[!] {game_id}: sem arremesso rotulado; anote os arremessos antes.")
            continue
        if game_id not in rims:
            print(f"[!] {game_id}: sem aro em rims.json; todos os jogadores da janela viram candidatos.")
        candidates = mine_rebound_candidates(tracks, clips, rims.get(game_id), config)
        update_clips(layout.clips_csv, candidates)
        print(f"[*] {game_id}: {len(candidates)} candidatos a rebote novos")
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
    outcomes = ("make", "miss", "unsure", "")
    rims = load_rims(layout.rims_json)
    print(f"\n{'resultado (só shot)':<24}{'aro':<7}" + "".join(f"{(o or 'pendente'):>10}" for o in outcomes))
    for game_id in sorted({c.game_id for c in clips if c.label == LABEL_SHOT}):
        counts = Counter(c.outcome for c in clips if c.game_id == game_id and c.label == LABEL_SHOT)
        print(f"{game_id:<24}{('ok' if game_id in rims else '-'):<7}"
              + "".join(f"{counts[o]:>10}" for o in outcomes))
    shot_types = (*SHOT_TYPE_NAMES, "")
    print(f"\n{'tipo (só shot)':<31}" + "".join(f"{(t or 'sem tipo'):>11}" for t in shot_types))
    for game_id in sorted({c.game_id for c in clips if c.label == LABEL_SHOT}):
        counts = Counter(c.shot_type for c in clips if c.game_id == game_id and c.label == LABEL_SHOT)
        print(f"{game_id:<31}" + "".join(f"{counts[t]:>11}" for t in shot_types))

    rebounds = [c for c in clips if c.label == LABEL_REBOUND]
    if rebounds:
        print(f"\n{'rebote':<31}{'com posse':>11}{'sem posse':>11}")
        for game_id in sorted({c.game_id for c in rebounds}):
            marked = Counter(c.moment_marked for c in rebounds if c.game_id == game_id)
            print(f"{game_id:<31}{marked[True]:>11}{marked[False]:>11}")
        print("  (sem posse: rotulado antes da marcação; revise com annotate_shot_clips.py --label rebound)")

    if split is None:
        print("\n[!] sem splits.json — rode `shot_dataset.py split`.")
    return 0


def cmd_freeze(args: argparse.Namespace, layout: ShotDatasetLayout) -> int:
    manifest = write_manifest(layout, args.version)
    print(f"[*] {layout.manifest_json}: versão {manifest['version']}, "
          f"{len(manifest['files'])} arquivos, rótulos {manifest['labels']}")
    print(f"[*] Suba a pasta {layout.root}/ para o Drive em datasets/shooting/{args.version}/ "
          "(ver docs/modelos/arremesso.md).")
    return 0


def cmd_merge_outcomes(args: argparse.Namespace, layout: ShotDatasetLayout) -> int:
    other = ShotDatasetLayout(args.source)
    if not other.clips_csv.exists():
        print(f"ERROR: {other.clips_csv} não existe.", file=sys.stderr)
        return 1
    clips = load_clips(layout.clips_csv)
    their_clips = load_clips(other.clips_csv)
    label_report = merge_labels(clips, their_clips)
    report = merge_outcomes(clips, their_clips)
    new_tracks = sorted(set(other.game_ids()) - set(layout.game_ids()))

    rims, their_rims = load_rims(layout.rims_json), load_rims(other.rims_json)
    new_rims = sorted(set(their_rims) - set(rims))
    rim_conflicts = [g for g in sorted(set(their_rims) & set(rims))
                     if abs(rims[g].x - their_rims[g].x) > 5 or abs(rims[g].y - their_rims[g].y) > 5]

    refined = "rebotes refinados (no_shot -> rebound, ou posse marcada lá)"
    quiet = ("clipes novos", "rótulos copiados", refined, "resultados copiados",
             "tipos copiados", "resultados já iguais")
    for title, items in (("clipes novos", label_report.added), ("rótulos copiados", label_report.labeled),
                         (refined, label_report.refined),
                         ("CONFLITOS DE RÓTULO (fica o daqui)", label_report.conflicts),
                         ("resultados copiados", report.copied), ("copiados com release diferente", report.moved),
                         ("tipos copiados", report.typed), ("resultados já iguais", report.same),
                         ("CONFLITOS DE RESULTADO (fica o daqui)", report.conflicts),
                         ("SEM CORRESPONDENTE aqui (não copiados)", report.unmatched)):
        print(f"[*] {title}: {len(items)}")
        if items and title not in quiet:
            for item in items:
                print(f"      {item}")
    print(f"[*] caches novos: {new_tracks or '-'}")
    print(f"[*] aros novos: {new_rims or '-'}")
    for g in rim_conflicts:
        print(f"      aro de {g} diferente lá ({their_rims[g].x:.0f}, {their_rims[g].y:.0f}); fica o daqui")

    if args.dry_run:
        print("[*] --dry-run: nada foi gravado.")
        return 0
    save_clips(layout.clips_csv, clips)
    for game_id in new_tracks:
        target = layout.tracks_path(game_id)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(other.tracks_path(game_id), target)
    if new_rims:
        rims.update({g: their_rims[g] for g in new_rims})
        save_rims(layout.rims_json, rims)
    print(f"[*] gravado em {layout.clips_csv}. Confira com `status` e congele uma versão nova com `freeze`.")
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

    rebounds = sub.add_parser("mine-rebounds", help="candidatos a rebote depois dos arremessos rotulados")
    rebounds.add_argument("--games", nargs="*", help="Default: todos os caches.")
    rebounds.add_argument("--max-players", type=int, default=ReboundMiningConfig.max_players,
                          help="Jogadores mais perto do aro por arremesso.")

    sub.add_parser("status", help="contagens de rótulos")

    freeze = sub.add_parser("freeze", help="congela uma versão do dataset")
    freeze.add_argument("--version", required=True)

    merge = sub.add_parser("merge-outcomes", help="junta as anotações de outra cópia do dataset")
    merge.add_argument("--from", dest="source", type=Path, required=True,
                       help="Pasta da outra cópia (com clips.csv, rims.json e tracks/).")
    merge.add_argument("--dry-run", action="store_true", help="Só mostra o que faria.")

    args = parser.parse_args()
    layout = ShotDatasetLayout(args.dataset_dir)
    handlers = {"mine": cmd_mine, "mine-rebounds": cmd_mine_rebounds, "split": cmd_split, "status": cmd_status, "freeze": cmd_freeze,
                "merge-outcomes": cmd_merge_outcomes}
    return handlers[args.command](args, layout)


if __name__ == "__main__":
    sys.exit(main())
