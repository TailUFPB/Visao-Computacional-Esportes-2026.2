"""Gestão do dataset de clipes de arremesso (data/shooting/).

Subcomandos:
    mine    pré-anotação: roda a regra sobre os caches e acrescenta candidatos em clips.csv
    mine-rebounds  candidatos a rebote: jogadores perto do aro depois dos arremessos rotulados (menos as cestas)
    audit-rebounds rebotes rotulados depois de cesta ou sem arremesso antes (para revisar)
    audit-duplicates  arremessos e rebotes rotulados duas vezes (mesmo lance), com os comandos para ver e remover
    remove-clips   tira clipes duplicados do clips.csv (com backup); --all-exact para linhas repetidas
    split   define os jogos de treino e de validação (splits.json)
    status  contagens de rótulos por jogo/origem e o que falta anotar
    freeze  congela uma versão (MANIFEST.json com sha256) para subir ao Drive
    merge-outcomes  junta clipes, rótulos, resultados, tipos, aros e caches de outra cópia do dataset
    take-games      troca jogos inteiros pelos de outra cópia (reanotados lá): clipes, caches e aro
    outcome-features  mede o movimento da rede de cada arremesso (lê os vídeos) para a regra de acerto/erro

Uso:
    uv run python scripts/shot_dataset.py mine
    uv run python scripts/shot_dataset.py split --val-games LPB1_Jogo11 LPB3_Jogo4
    uv run python scripts/shot_dataset.py split --add --val-games LPB2_Jogo5   # jogos novos
    uv run python scripts/shot_dataset.py status
    uv run python scripts/shot_dataset.py audit-rebounds --games LPB1_Jogo2
    uv run python scripts/shot_dataset.py audit-duplicates
    uv run python scripts/shot_dataset.py remove-clips --all-exact --dry-run
    uv run python scripts/shot_dataset.py freeze --version v1
    uv run python scripts/shot_dataset.py merge-outcomes --from data/shooting_pedro --dry-run
    uv run python scripts/shot_dataset.py outcome-features
    uv run python scripts/shot_dataset.py outcome-features --games LPB1_Jogo15 --video LPB1_Jogo15=outputs/shooting/Jogo15_realinhado.mp4

merge-outcomes serve para várias pessoas anotarem em cópias diferentes do
dataset. Acrescenta os clipes e os caches que faltam aqui e só preenche o que
está pendente: nada é sobrescrito, e as divergências aparecem como conflito.
A única exceção é no_shot aqui e rebound lá, que vira rebound. Rode com
--dry-run antes.

outcome-features grava data/shooting/outcome_features.csv (vai para o Drive
junto com o resto). Jogos sem vídeo são pulados com aviso e as linhas de
outros jogos são mantidas, então cada pessoa roda nos vídeos que tem.
--video troca o vídeo de um jogo (ex.: uma versão realinhada ao cache).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Sequence

import cv2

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
    compute_outcome_features,
    extend_game_split,
    load_clips,
    load_outcome_features,
    needs_update,
    load_rims,
    merge_labels,
    merge_outcomes,
    make_game_split,
    merge_new_clips,
    mine_candidates,
    replay_game,
    save_clips,
    save_outcome_features,
    save_rims,
    take_games,
    update_clips,
    write_manifest,
)
from src.actions.shot_dataset.duplicates import (
    AUDITED_LABELS,
    DEFAULT_WINDOW_S,
    KIND_EXACT,
    KIND_NEIGHBOR,
    add_reviewed,
    dedupe_exact,
    find_duplicate_shots,
    is_reviewed,
    load_reviewed,
    remove_by_id,
    repeated_ids,
)
from src.actions.shot_dataset.rebound import ReboundMiningConfig, mine_rebound_candidates, suspicious_rebounds
from src.actions.shot_dataset.videos import find_video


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


def cmd_audit_rebounds(args: argparse.Namespace, layout: ShotDatasetLayout) -> int:
    """Rebotes que fogem da regra (só depois de arremesso que errou), com o comando para revisar."""
    clips = load_clips(layout.clips_csv)
    games = args.games or layout.game_ids()
    found = []
    for game_id in games:
        fps = GameTracks.load(layout.tracks_path(game_id)).fps
        for issue in suspicious_rebounds(clips, game_id, fps):
            found.append(issue)
            shot = issue.shot
            seen = ""
            if shot is not None:
                gap_s = (issue.clip.center_frame - shot.center_frame) / fps
                seen = f"  (arremesso {shot.clip_id}, {gap_s:.1f} s antes)"
            print(f"    {issue.clip.clip_id:<28} {issue.reason}{seen}")
    if not found:
        print("[*] Nenhum rebote fora da regra.")
        return 0
    print(f"\n[*] {len(found)} rebotes para revisar. Confira também o resultado do arremesso anterior"
          " (pode haver um segundo arremesso, errado, sem marcar). Para abrir (troque SEU_NOME):")
    only = f" --game {games[0]}" if len(games) == 1 else ""
    print(f"    uv run python scripts/annotate_shot_clips.py --annotator SEU_NOME --rebound-audit{only}")
    return 0


def cmd_audit_duplicates(args: argparse.Namespace, layout: ShotDatasetLayout) -> int:
    """Arremessos e rebotes próximos no tempo, com o tipo de duplicata e os comandos para ver e remover."""
    clips = load_clips(layout.clips_csv)
    if args.accept:
        return _accept_pairs(args, layout, clips)
    reviewed = set() if args.show_reviewed else load_reviewed(layout.duplicates_json)
    games = args.games or sorted({c.game_id for c in clips if c.label in AUDITED_LABELS})
    total, exact, with_pairs, hidden = 0, 0, 0, 0
    for game_id in games:
        tracks = GameTracks.load(layout.tracks_path(game_id))
        window = int(round(args.seconds * tracks.fps))
        found = [d for label in AUDITED_LABELS for d in find_duplicate_shots(clips, tracks, window, label)]
        hidden += sum(is_reviewed(d, reviewed) for d in found)
        found = [d for d in found if not is_reviewed(d, reviewed)]
        if not found:
            continue
        total += len(found)
        with_pairs += 1
        has_video = find_video(tracks) is not None
        print(f"\n=== {game_id}{'' if has_video else '  (sem vídeo na máquina)'}")
        for d in found:
            exact += d.kind == KIND_EXACT
            print(f"    {LABEL_NAMES[d.keep.label]:<9} {d.kind:<17} fica {d.keep.clip_id.split(':', 1)[1]:<12} "
                  f"{_verdict(d):<9} {d.other.clip_id.split(':', 1)[1]:<12} "
                  f"Δ {d.gap_frames:>2} frames  IoU {d.iou:.2f}")
        _print_duplicate_commands(found, has_video)
    if not total:
        print("[*] Nenhum arremesso ou rebote duplicado.")
        return 0
    print(f"\n[*] {total} pares em {with_pairs} jogos.")
    if exact:
        print(f"    {exact} são linhas repetidas: uv run python scripts/shot_dataset.py remove-clips --all-exact")
    return 0


def _accept_pairs(args: argparse.Namespace, layout: ShotDatasetLayout, clips) -> int:
    """Grava pares conferidos (--accept A B [C D ...]): o audit deixa de mostrá-los."""
    if not args.annotator:
        print("ERROR: --accept pede --annotator.", file=sys.stderr)
        return 1
    ids = args.accept
    if len(ids) % 2:
        print("ERROR: --accept recebe pares de clip_id (A B, ou A B C D ...).", file=sys.stderr)
        return 1
    plays = {c.clip_id for c in clips if c.label in AUDITED_LABELS}
    unknown = sorted(set(ids) - plays)
    if unknown:
        print(f"ERROR: não são arremessos nem rebotes rotulados: {unknown}", file=sys.stderr)
        return 1
    pairs = list(zip(ids[0::2], ids[1::2]))
    if any(a == b for a, b in pairs):
        print("ERROR: os dois lados do par são o mesmo clipe (linha repetida: use remove-clips --all-exact).",
              file=sys.stderr)
        return 1
    added = add_reviewed(layout.duplicates_json, pairs, args.annotator)
    for a, b in added:
        print(f"    conferido: {a}  {b}")
    print(f"[*] {len(added)} pares novos em {layout.duplicates_json} ({len(pairs) - len(added)} já estavam).")
    return 0


LABEL_NAMES = {LABEL_SHOT: "arremesso", LABEL_REBOUND: "rebote"}


def _verdict(d) -> str:
    if d.removable:
        return "sai"
    return "defensor?" if d.kind == KIND_NEIGHBOR and d.keep.label == LABEL_SHOT else "revisar"


def _print_duplicate_commands(found, has_video: bool) -> None:
    # Só o que pede o olho: as caixas na mesma pessoa saem sem ver (n nelas contradiria o arremesso)
    review = [c.clip_id for d in found if not d.removable for c in (d.keep, d.other)]
    drop = [d.other.clip_id for d in found if d.removable and d.kind != KIND_EXACT]
    if review and has_video:
        ids = " ".join(dict.fromkeys(review))
        print(f"  ver (n no defensor):  uv run python scripts/annotate_shot_clips.py --annotator carlos "
              f"--relabel --clip {ids}")
    if drop:
        print(f"  remover duplicados:   uv run python scripts/shot_dataset.py remove-clips --dry-run "
              f"--clip {' '.join(dict.fromkeys(drop))}")


def cmd_remove_clips(args: argparse.Namespace, layout: ShotDatasetLayout) -> int:
    """Tira clipes do clips.csv (duplicados), com backup antes de gravar."""
    if not args.clip and not args.all_exact:
        print("ERROR: passe --clip ou --all-exact.", file=sys.stderr)
        return 1
    clips = load_clips(layout.clips_csv)
    kept, removed = list(clips), []
    if args.all_exact:
        kept, removed = dedupe_exact(kept)
    if args.clip:
        wanted = set(args.clip)
        unknown = wanted - {c.clip_id for c in kept}
        if unknown:
            print(f"ERROR: clipes não encontrados: {sorted(unknown)}", file=sys.stderr)
            return 1
        ambiguous = wanted & repeated_ids(kept)
        if ambiguous:
            print(f"ERROR: clip_id repetido no CSV: {sorted(ambiguous)}. Rode antes com --all-exact.",
                  file=sys.stderr)
            return 1
        kept, by_id = remove_by_id(kept, wanted)
        removed += by_id
    for clip in removed:
        print(f"    sai {clip.clip_id:<28} {clip.label:<8} {clip.source:<12} {clip.outcome or '-'}")
    if not removed:
        print("[*] Nada para remover.")
        return 0
    if args.dry_run:
        print(f"[*] {len(removed)} clipes sairiam (--dry-run: nada gravado).")
        return 0
    backup = _backup_path(layout.clips_csv)
    shutil.copy2(layout.clips_csv, backup)
    save_clips(layout.clips_csv, kept)
    print(f"[*] {len(removed)} clipes removidos. Backup em {backup}")
    return 0


def _backup_path(csv_path: Path) -> Path:
    stamp = datetime.now().strftime("%Y-%m-%d")
    path = csv_path.with_name(f"clips.backup-{stamp}.csv")
    if path.exists():
        path = csv_path.with_name(f"clips.backup-{datetime.now().strftime('%Y-%m-%d_%H%M%S')}.csv")
    return path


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
    # o teste final nunca é sorteado de novo nem entra em treino/validação
    test = GameSplit.load(layout.splits_json).test if layout.splits_json.exists() else []
    games = [g for g in layout.game_ids() if g not in test]
    if args.val_games:
        unknown = set(args.val_games) - set(games)
        if unknown:
            print(f"ERROR: jogos sem cache: {sorted(unknown)}", file=sys.stderr)
            return 1
        split = GameSplit(train=[g for g in games if g not in args.val_games], val=sorted(args.val_games), test=test)
    else:
        split = make_game_split(games, args.val_fraction, args.seed)
        split = GameSplit(split.train, split.val, test)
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
        side = "" if split is None else ("val" if game_id in split.val else "train" if game_id in split.train
                                         else "test" if game_id in split.test else "??")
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
        rim_status = _rim_status(rims.get(game_id))
        print(f"{game_id:<24}{rim_status:<7}"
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


def _rim_status(timeline) -> str:
    """ok, ou ok (n) quando o jogo tem n trechos de câmera com aro próprio."""
    if timeline is None:
        return "-"
    n = len(timeline.changes)
    return "ok" if n == 1 else f"ok ({n})"


def _rims_differ(ours, theirs, tolerance_px: float = 5.0) -> bool:
    """Aros diferentes em algum trecho (compara no início de cada trecho dos dois lados)."""
    starts = {s for s, _ in ours.changes} | {s for s, _ in theirs.changes}
    return any(abs(ours.at(f).x - theirs.at(f).x) > tolerance_px or abs(ours.at(f).y - theirs.at(f).y) > tolerance_px
               for f in starts)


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
                     if _rims_differ(rims[g], their_rims[g])]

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
        theirs = their_rims[g].at(0)
        print(f"      aro de {g} diferente lá ({theirs.x:.0f}, {theirs.y:.0f}); fica o daqui")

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


def cmd_take_games(args: argparse.Namespace, layout: ShotDatasetLayout) -> int:
    """Traz jogos inteiros de outra cópia: clipes, cache de tracks, cache de bola e aro."""
    other = ShotDatasetLayout(args.source)
    if not other.clips_csv.exists():
        print(f"ERROR: {other.clips_csv} não existe.", file=sys.stderr)
        return 1
    # o cache pode faltar lá (download parcial) se aqui já existe: os clipes casam se for o mesmo cache
    missing = [g for g in args.games if not other.tracks_path(g).exists() and not layout.tracks_path(g).exists()]
    if missing:
        print(f"ERROR: cache de {missing} não existe nem lá nem aqui; baixe tracks/<jogo>.npz.", file=sys.stderr)
        return 1
    different = _caches_differ(layout, other, args.games)
    if different:
        print(f"ERROR: cache daqui de {different} não é o do manifesto de lá; traga o tracks/<jogo>.npz de lá.",
              file=sys.stderr)
        return 1
    clips, counts = take_games(load_clips(layout.clips_csv), load_clips(other.clips_csv), args.games)
    for game_id, (removed, added) in counts.items():
        new = "" if layout.tracks_path(game_id).exists() else "  (jogo novo)"
        print(f"    {game_id:<16} {removed:>4} clipes saem, {added:>4} entram{new}")
    split_changes = _splits_for_new_games(layout, other, args.games)
    for game_id, side in split_changes.items():
        print(f"    {game_id:<16} entra no split '{side}' (como na outra cópia)")
    if args.dry_run:
        print("[*] --dry-run: nada foi gravado.")
        return 0

    backup = _backup_path(layout.clips_csv)
    shutil.copy2(layout.clips_csv, backup)
    save_clips(layout.clips_csv, clips)
    for game_id in args.games:
        _copy_if_exists(other.tracks_path(game_id), layout.tracks_path(game_id))
        _copy_if_exists(other.ball_path(game_id), layout.ball_path(game_id))
    rims, their_rims = load_rims(layout.rims_json), load_rims(other.rims_json)
    rims.update({g: their_rims[g] for g in args.games if g in their_rims})
    save_rims(layout.rims_json, rims)
    if split_changes:
        split = GameSplit.load(layout.splits_json)
        sides = {side: getattr(split, side) + [g for g, s in split_changes.items() if s == side]
                 for side in ("train", "val", "test")}
        GameSplit(**{side: sorted(games) for side, games in sides.items()}).save(layout.splits_json)
    print(f"[*] {len(args.games)} jogos trazidos. Backup do clips.csv em {backup}")
    return 0


def _splits_for_new_games(layout: ShotDatasetLayout, other: ShotDatasetLayout, games: Sequence[str]) -> Dict[str, str]:
    """Jogos sem split aqui recebem o lado que têm na outra cópia."""
    if not layout.splits_json.exists() or not other.splits_json.exists():
        return {}
    ours, theirs = GameSplit.load(layout.splits_json), GameSplit.load(other.splits_json)
    assigned = set(ours.train) | set(ours.val) | set(ours.test)
    return {g: side for g in games if g not in assigned
            for side in ("train", "val", "test") if g in getattr(theirs, side)}


def _caches_differ(layout: ShotDatasetLayout, other: ShotDatasetLayout, games: Sequence[str]) -> List[str]:
    """Jogos sem cache lá cujo cache daqui não tem o sha256 do MANIFEST.json de lá (os track_id mudariam)."""
    if not other.manifest_json.exists():
        return []
    expected = json.loads(other.manifest_json.read_text(encoding="utf-8")).get("files", {})
    out = []
    for g in games:
        ours, key = layout.tracks_path(g), f"tracks/{g}.npz"
        if not other.tracks_path(g).exists() and key in expected:
            if hashlib.sha256(ours.read_bytes()).hexdigest() != expected[key]:
                out.append(g)
    return out


def _copy_if_exists(source: Path, target: Path) -> None:
    if source.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)


def video_frame_count(path: Path) -> int:
    cap = cv2.VideoCapture(str(path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return n


def _video_overrides(items) -> dict:
    overrides = {}
    for item in items or []:
        game_id, sep, path = item.partition("=")
        if not sep:
            raise SystemExit(f"ERROR: --video espera JOGO=caminho, recebeu {item!r}")
        overrides[game_id] = Path(path)
    return overrides


def cmd_outcome_features(args: argparse.Namespace, layout: ShotDatasetLayout) -> int:
    clips = [c for c in load_clips(layout.clips_csv) if c.label == LABEL_SHOT]
    rims = load_rims(layout.rims_json)
    overrides = _video_overrides(args.video)
    features = load_outcome_features(layout.outcome_features_csv)
    games = args.games or sorted({c.game_id for c in clips})

    for game_id in games:
        todo = [c for c in clips if c.game_id == game_id
                and (args.force or needs_update(c, features.get(c.clip_id)))]
        if not todo:
            print(f"[*] {game_id}: nada novo")
            continue
        if game_id not in rims:
            print(f"[!] {game_id}: sem aro em rims.json (marque no --outcome); pulando")
            continue
        tracks = GameTracks.load(layout.tracks_path(game_id))
        video = overrides.get(game_id, Path(tracks.video_path))
        if not video.exists() and args.video_dir is not None:
            video = args.video_dir / video.name
        if not video.exists():
            print(f"[!] {game_id}: vídeo não encontrado ({video}); pulando")
            continue
        # Outra versão do vídeo (outros cortes) desalinha os clipes sem dar erro nenhum
        n_video, n_cache = video_frame_count(video), int(tracks.frame_ids.max()) + 1
        if n_video != n_cache:
            print(f"[!] {game_id}: {video} tem {n_video} frames e o cache {n_cache}; não é o vídeo do cache, "
                  "pulando (use --video com a versão certa)")
            continue
        for clip in todo:
            rim = rims[game_id].at(clip.center_frame)
            features[clip.clip_id] = compute_outcome_features(video, clip, rim, tracks.fps)
        print(f"[*] {game_id}: {len(todo)} arremessos ({video})")

    # Arremessos que deixaram de existir (release reajustado, virou no_shot) saem do CSV
    current = {c.clip_id for c in clips}
    stale = sorted(set(features) - current)
    for clip_id in stale:
        del features[clip_id]
    save_outcome_features(layout.outcome_features_csv, features)
    print(f"[*] {layout.outcome_features_csv}: {len(features)} arremessos"
          + (f" ({len(stale)} antigos removidos)" if stale else ""))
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

    audit = sub.add_parser("audit-rebounds", help="rebotes depois de cesta ou sem arremesso antes")
    audit.add_argument("--games", nargs="*", help="Default: todos os caches.")

    dups = sub.add_parser("audit-duplicates", help="arremessos e rebotes rotulados duas vezes (mesmo lance)")
    dups.add_argument("--games", nargs="*", help="Default: todos os jogos com arremesso ou rebote rotulado.")
    dups.add_argument("--seconds", type=float, default=DEFAULT_WINDOW_S,
                      help="Distância máxima entre os instantes marcados para virar par.")
    dups.add_argument("--accept", nargs="+", default=None, metavar="CLIP_ID",
                      help="Marca pares como conferidos (dois lances de verdade): A B [C D ...].")
    dups.add_argument("--annotator", default=None, help="Seu nome (com --accept).")
    dups.add_argument("--show-reviewed", action="store_true", help="Mostra também os pares já conferidos.")

    remove = sub.add_parser("remove-clips", help="tira clipes duplicados do clips.csv (com backup)")
    remove.add_argument("--clip", nargs="+", default=None, help="clip_id a remover.")
    remove.add_argument("--all-exact", action="store_true",
                        help="Remove as linhas repetidas (mesmo clip_id), mantendo a mais completa.")
    remove.add_argument("--dry-run", action="store_true", help="Só mostra o que faria.")

    sub.add_parser("status", help="contagens de rótulos")

    freeze = sub.add_parser("freeze", help="congela uma versão do dataset")
    freeze.add_argument("--version", required=True)

    merge = sub.add_parser("merge-outcomes", help="junta as anotações de outra cópia do dataset")
    merge.add_argument("--from", dest="source", type=Path, required=True,
                       help="Pasta da outra cópia (com clips.csv, rims.json e tracks/).")
    merge.add_argument("--dry-run", action="store_true", help="Só mostra o que faria.")

    take = sub.add_parser("take-games", help="traz jogos inteiros de outra cópia (reanotados lá)")
    take.add_argument("--from", dest="source", type=Path, required=True,
                      help="Pasta da outra cópia (com clips.csv, rims.json, tracks/ e ball/).")
    take.add_argument("--games", nargs="+", required=True)
    take.add_argument("--dry-run", action="store_true", help="Só mostra o que faria.")

    feats = sub.add_parser("outcome-features", help="movimento da rede por arremesso (lê os vídeos)")
    feats.add_argument("--games", nargs="*", help="Default: todos os jogos com arremesso.")
    feats.add_argument("--video", action="append", metavar="JOGO=CAMINHO",
                       help="Vídeo de um jogo no lugar do gravado no cache (repetível).")
    feats.add_argument("--video-dir", type=Path, default=None,
                       help="Procura o vídeo por nome nesta pasta se o caminho do cache não existir.")
    feats.add_argument("--force", action="store_true", help="Recalcula mesmo o que já está no CSV.")

    args = parser.parse_args()
    layout = ShotDatasetLayout(args.dataset_dir)
    handlers = {"mine": cmd_mine, "mine-rebounds": cmd_mine_rebounds, "audit-rebounds": cmd_audit_rebounds,
                "audit-duplicates": cmd_audit_duplicates, "remove-clips": cmd_remove_clips,
                "split": cmd_split, "status": cmd_status, "freeze": cmd_freeze,
                "merge-outcomes": cmd_merge_outcomes, "take-games": cmd_take_games,
                "outcome-features": cmd_outcome_features}
    return handlers[args.command](args, layout)


if __name__ == "__main__":
    sys.exit(main())
