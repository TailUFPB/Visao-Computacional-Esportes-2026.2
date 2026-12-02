"""Detector de tentativas junto ao aro (bola perto do aro) + combinação com o de pose.

O detector de pose perde quase todas as bandejas e enterradas: o gesto é
curto, o jogador está no meio do garrafão e a pose a 360p falha. Mas nesses
arremessos a bola passa pelo aro marcado à mão (rims.json), e o cache de
tracks já tem a bola (conf 0.5, ~12% dos frames).

1. Episódio: frames com bola a até --rim-k larguras de aro do aro, juntando
   buracos de até 1 s.
2. Arremessador candidato: os --top jogadores com o punho mais perto do
   aro no segundo antes do episódio, mais os --top mais perto da bola
   antes de ela chegar ao aro (posse), mais os --top que mais erguem os
   dois punhos acima da cabeça antes do episódio (o gesto do arremesso:
   pega lance livre e arremesso de longe quando a bola não foi detectada
   na mão, que é o caso comum). O evento fica no frame em que o punho dele está mais alto (o
   release aproximado). Com lance livre, use --rim-k 3: a bola detectada
   costuma passar a 1,5–3 larguras do aro.
3. Um GBM (validação deixando um jogo de fora) decide se o par
   (episódio, jogador) é arremesso desse jogador. Positivo = há arremesso
   rotulado desse track perto do episódio.
4. Combinação: eventos de pose (GBM de arremesso, treinado sem o jogo) mais
   os eventos do aro que não caem a até 1 s de um evento de pose.

Mesma medida do eval_shooting_events.py (mesmo track, até 1 s do release)
e recall por tipo. Saída em outputs/shooting/eval_rim_attempts.json.

    uv run python scripts/eval_rim_attempts.py
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.core.console import silence_library_noise

silence_library_noise()

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from src.actions.shot_dataset import (
    LABEL_SHOT,
    LABEL_UNSURE,
    Clip,
    GameTracks,
    ShotDatasetLayout,
    detect_events,
    load_clips,
    load_rims,
    match_events,
    merge_new_clips,
    save_clips,
)
from src.actions.shot_dataset.events import ShotEvent
from src.actions.shot_dataset.training import EVENT_SWEEP, EXIT_TO_ENTER_RATIO, make_gbm
from src.actions.shot_dataset.window_cache import prebuild_game_windows
from src.detectors.players.classes import BALL, PLAYER_BOX_OUT, PLAYER_CLASS_IDS

from eval_shot_types import (
    TYPE_FEATURES, TYPE_PT, TYPES, assign_events, group_totals, parse_groups, prf, rim_at, type_features,
    pose_scores, typed_games, wilson,
)

PLAYERS = PLAYER_CLASS_IDS | {PLAYER_BOX_OUT}
WRISTS = (9, 10)
EP_FEATURES = ["ep_len", "ep_ball_frames", "ep_ball_min_dist", "ep_ball_dy", "rank", "wrist_rim",
               "wrist_rim_gap", "n_near_rim", "holder_rank", "holder_dist", "raise_rank", "raise_val"] + TYPE_FEATURES


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset-dir", type=Path, default=ShotDatasetLayout().root)
    p.add_argument("--games", nargs="+", default=None, help="Padrão: os jogos com tipo em todo arremesso.")
    p.add_argument("--group", action="append", default=[], metavar="NOME=G1,G2",
                   help="Soma TP/FP/FN de um grupo de jogos no relatório (pode repetir).")
    p.add_argument("--rim-k", type=float, default=1.5, help="Bola a até K larguras de aro do aro.")
    p.add_argument("--top", type=int, default=2, help="Candidatos a arremessador por episódio.")
    p.add_argument("--window", type=int, default=30)
    p.add_argument("--min-crop-height", type=int, default=64)
    p.add_argument("--workers", type=int, default=4,
                   help="Processos para montar o cache de janelas dos jogos que ainda não têm.")
    p.add_argument("--refractory", type=int, default=45)
    p.add_argument("--tolerance", type=float, default=1.0)
    p.add_argument("--export-unlabeled", action="store_true",
                   help="Grava em clips.csv os eventos da melhor combinação que não caem em clipe rotulado.")
    p.add_argument("--save-model", type=Path, default=None,
                   help="Treina o GBM do aro em todos os jogos avaliados, salva aqui e encerra (sem a avaliação).")
    p.add_argument("--rim-threshold", type=float, default=0.5,
                   help="Com --save-model: limiar do GBM do aro gravado junto ao modelo.")
    p.add_argument("--pose-enter", type=float, default=None,
                   help="Com --save-model: limiar de entrada da pose com que o aro foi combinado.")
    p.add_argument("--export-events", type=Path, default=None, metavar="DIR",
                   help="Grava DIR/<jogo>.json com os eventos pose + aro fora da amostra (limiares de "
                        "--pose-enter e --rim-threshold), no formato do cache de contexto do rebote.")
    p.add_argument("--output-json", type=Path, default=Path("outputs/shooting/eval_rim_attempts.json"))
    return p.parse_args()


def by_track(tracks: GameTracks) -> Dict[int, np.ndarray]:
    groups: Dict[int, List[int]] = defaultdict(list)
    players = np.isin(tracks.class_ids, list(PLAYERS))
    for i in np.flatnonzero(players & (tracks.track_ids >= 0)).tolist():
        groups[int(tracks.track_ids[i])].append(i)
    return {k: np.asarray(v) for k, v in groups.items()}


def episodes(tracks: GameTracks, rim: dict, k: float, gap: int) -> List[Tuple[int, int, np.ndarray]]:
    """[(início, fim, índices das bolas do episódio)]"""
    ball = np.flatnonzero(tracks.class_ids == BALL)
    bx = (tracks.boxes[ball, 0] + tracks.boxes[ball, 2]) / 2
    by = (tracks.boxes[ball, 1] + tracks.boxes[ball, 3]) / 2
    d = np.hypot(bx - rim["x"], by - rim["y"]) / rim["width"]
    near = ball[d <= k]
    near = near[np.argsort(tracks.frame_ids[near], kind="stable")]
    out: List[List] = []
    for i in near.tolist():
        f = int(tracks.frame_ids[i])
        if out and f - out[-1][1] <= gap:
            out[-1][1] = f
            out[-1][2].append(i)
        else:
            out.append([f, f, [i]])
    return [(s, e, np.asarray(idx)) for s, e, idx in out]


def episodes_by_take(tracks: GameTracks, timeline, k: float, gap: int) -> List[Tuple[Tuple[int, int, np.ndarray], dict]]:
    """Episódios de cada trecho de câmera, com o aro do trecho (o aro muda quando a câmera muda)."""
    starts = [frame for frame, _ in timeline.changes]
    out = []
    for i, start in enumerate(starts):
        end = starts[i + 1] if i + 1 < len(starts) else None
        rim = rim_at(timeline, start)
        for ep in episodes(tracks, rim, k, gap):
            if ep[0] >= start and (end is None or ep[0] < end):
                out.append((ep, rim))
    return out


def candidates(tracks, bt, rim, ep, top):
    """Pares (track, frame do evento, features) para um episódio."""
    s, e, ball_idx = ep
    rw = rim["width"]
    scored = []
    for tid, idx in bt.items():
        fr = tracks.frame_ids[idx]
        win = idx[(fr >= s - 30) & (fr <= s + 5)]
        if len(win) == 0:
            continue
        wr = tracks.keypoints[win][:, list(WRISTS), :]
        ok = wr[..., 2] > 0.3
        if ok.any():
            dist = np.where(ok, np.hypot(wr[..., 0] - rim["x"], wr[..., 1] - rim["y"]), np.inf).min(1)
            wy = np.where(ok, wr[..., 1], np.inf).min(1)
        else:   # sem pose: o topo do box
            top_c = np.stack([(tracks.boxes[win, 0] + tracks.boxes[win, 2]) / 2, tracks.boxes[win, 1]], 1)
            dist = np.hypot(top_c[:, 0] - rim["x"], top_c[:, 1] - rim["y"])
            wy = tracks.boxes[win, 1]
        scored.append((float(dist.min()) / rw, tid, int(tracks.frame_ids[win[int(np.argmin(wy))]])))
    scored.sort()
    if not scored:
        return []
    by_ = (tracks.boxes[ball_idx, 1] + tracks.boxes[ball_idx, 3]) / 2
    bx_ = (tracks.boxes[ball_idx, 0] + tracks.boxes[ball_idx, 2]) / 2
    ball_d = np.hypot(bx_ - rim["x"], by_ - rim["y"]) / rw
    n_near = sum(d < 4 for d, _, _ in scored)
    holder = ball_holders(tracks, bt, rim, s)
    holder_rank = {tid: r for r, (_, tid) in enumerate(holder)}
    holder_dist = {tid: d for d, tid in holder}
    raisers = arm_raisers(tracks, bt, s)
    raise_rank = {tid: r for r, (_, tid) in enumerate(raisers)}
    raise_val = {tid: v for v, tid in raisers}
    # punho perto do aro acha bandeja e enterrada; posse e braço erguido acham quem arremessa de longe
    chosen = [i for i, (_, tid, _) in enumerate(scored)
              if i < top or holder_rank.get(tid, top) < top or raise_rank.get(tid, top) < top]
    out = []
    for rank in chosen:
        d, tid, frame = scored[rank]
        gap = (scored[1][0] - d) if rank == 0 and len(scored) > 1 else (d - scored[0][0])
        ep_f = [e - s, len(ball_idx), float(ball_d.min()), float((by_[-1] - by_[0]) / rw), rank, d, gap, n_near,
                holder_rank.get(tid, np.nan), holder_dist.get(tid, np.nan),
                raise_rank.get(tid, np.nan), raise_val.get(tid, np.nan)]
        out.append((tid, frame, np.concatenate([ep_f, type_features(tracks, bt, tid, frame, rim)])))
    return out


def ball_holders(tracks: GameTracks, bt: Dict[int, np.ndarray], rim: dict, start: int,
                 before: int = 45, far_k: float = 2.0) -> List[Tuple[float, int]]:
    """[(distância, track)] dos jogadores mais perto da bola antes do episódio, a bola longe do aro.

    Distância da bola ao box do jogador (0 se dentro dele), em larguras de aro, a menor no
    trecho. É quem estava com a bola antes de ela subir: o arremessador de lance livre e de
    média distância, que o ranking pelo punho perto do aro não pega.
    """
    rw = rim["width"]
    ball = np.flatnonzero((tracks.class_ids == BALL) & (tracks.frame_ids >= start - before)
                          & (tracks.frame_ids < start))
    if len(ball) == 0:
        return []
    bx = (tracks.boxes[ball, 0] + tracks.boxes[ball, 2]) / 2
    by = (tracks.boxes[ball, 1] + tracks.boxes[ball, 3]) / 2
    far = np.hypot(bx - rim["x"], by - rim["y"]) / rw > far_k
    ball_at = {int(f): (x, y) for f, x, y in zip(tracks.frame_ids[ball[far]], bx[far], by[far])}
    if not ball_at:
        return []
    out = []
    for tid, idx in bt.items():
        fr = tracks.frame_ids[idx]
        best = np.inf
        for j in idx[(fr >= start - before) & (fr < start)].tolist():
            xy = ball_at.get(int(tracks.frame_ids[j]))
            if xy is None:
                continue
            b = tracks.boxes[j]
            dx = max(b[0] - xy[0], 0.0, xy[0] - b[2])
            dy = max(b[1] - xy[1], 0.0, xy[1] - b[3])
            best = min(best, float(np.hypot(dx, dy)) / rw)
        if np.isfinite(best):
            out.append((best, tid))
    return sorted(out)


def arm_raisers(tracks: GameTracks, bt: Dict[int, np.ndarray], start: int,
                before: int = 60, after: int = 5) -> List[Tuple[float, int]]:
    """[(altura, track)] de quem mais ergue os dois punhos acima da cabeça antes do episódio.

    Altura = (y da cabeça − y do punho mais baixo) / altura do box, o máximo no trecho; > 0
    é os dois punhos acima da cabeça (nariz, ou o ombro mais alto sem nariz). Ordenado do
    mais erguido. Não depende da bola, que quase nunca é detectada na mão do arremessador.
    """
    out = []
    for tid, idx in bt.items():
        fr = tracks.frame_ids[idx]
        w = idx[(fr >= start - before) & (fr <= start + after)]
        if len(w) == 0:
            continue
        kp = tracks.keypoints[w]
        h = np.maximum(tracks.boxes[w, 3] - tracks.boxes[w, 1], 1.0)
        shoulders = np.where(kp[:, [5, 6], 2] > 0.3, kp[:, [5, 6], 1], np.nan)
        with np.errstate(all="ignore"):
            head = np.where(kp[:, 0, 2] > 0.3, kp[:, 0, 1], np.nanmin(shoulders, 1))
            wrist_y = np.where(kp[:, list(WRISTS), 2] > 0.3, kp[:, list(WRISTS), 1], np.nan)
            both = np.nanmin((head[:, None] - wrist_y) / h[:, None], 1)
        if np.isfinite(both).any():
            out.append((float(np.nanmax(both)), tid))
    return sorted(out, reverse=True)


def export_events(args, games, fps, pose_events, rim_events) -> None:
    """Eventos da combinação pose + aro, fora da amostra, como contexto de arremesso do rebote."""
    enter = args.pose_enter if args.pose_enter is not None else 0.97
    pe, re_ = pose_events(enter), rim_events(args.rim_threshold)
    args.export_events.mkdir(parents=True, exist_ok=True)
    tag = f"pose+aro:enter={enter}:aro={args.rim_threshold}:k={args.rim_k}"
    for g in games:
        tol = int(round(args.tolerance * fps[g]))
        extra = [e for e in re_[g] if all(abs(e.frame_id - p.frame_id) > tol for p in pe[g])]
        events = sorted(pe[g] + extra, key=lambda e: e.frame_id)
        payload = {"model": tag, "fixed": True, "events": [
            {"game_id": e.game_id, "track_id": int(e.track_id), "frame_id": int(e.frame_id), "score": float(e.score)}
            for e in events]}
        (args.export_events / f"{g}.json").write_text(json.dumps(payload) + "\n", encoding="utf-8")
    print(f"[*] eventos pose {enter} + aro {args.rim_threshold} de {len(games)} jogos em {args.export_events}")


def make_ep_model():
    return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_depth=3, min_samples_leaf=10,
                                          l2_regularization=1.0, class_weight="balanced", random_state=0)


def dedupe(events: List[ShotEvent], tol: int) -> List[ShotEvent]:
    """Um evento por episódio: o de maior score a até tol frames de outro é mantido."""
    out: List[ShotEvent] = []
    for e in sorted(events, key=lambda x: -x.score):
        if all(abs(e.frame_id - o.frame_id) > tol for o in out):
            out.append(e)
    return sorted(out, key=lambda x: x.frame_id)


def evaluate(events_by_game, clips, fps_by_game, tol_s):
    total = Counter()
    per_type = defaultdict(Counter)
    per_game = {}
    for g, ev in events_by_game.items():
        tol = int(round(tol_s * fps_by_game[g]))
        gc = [c for c in clips if c.game_id == g]
        m = match_events(ev, gc, tolerance_frames=tol)
        total.update(tp=m.tp, fp=m.fp, fn=m.fn, fp_unl=m.fp_unlabeled)
        per_game[g] = prf(m.tp, m.fp, m.fn)
        shots = [c for c in gc if c.label == LABEL_SHOT]
        hit = set(assign_events(ev, shots, tol).values())
        for si, s in enumerate(shots):
            if s.shot_type in TYPES:
                per_type[s.shot_type].update(n=1, hit=int(si in hit))
    return {
        "total": prf(total["tp"], total["fp"], total["fn"]) | {"fp_sem_rotulo": total["fp_unl"]},
        "per_game": per_game,
        "recall_by_type": {t: {"detected": per_type[t]["hit"], "n": per_type[t]["n"],
                               "recall": round(per_type[t]["hit"] / max(per_type[t]["n"], 1), 3),
                               "ic95": list(wilson(per_type[t]["hit"], per_type[t]["n"]))} for t in TYPES},
    }


def show(name, r):
    t = r["total"]
    types = "  ".join(f"{TYPE_PT[k]} {v['detected']}/{v['n']}" for k, v in r["recall_by_type"].items())
    print(f"  {name:<34} P={t['precision']:.3f} R={t['recall']:.3f} F1={t['f1']:.3f} "
          f"TP={t['tp']} FP={t['fp']} (sem rótulo {t['fp_sem_rotulo']}) FN={t['fn']} | {types}", flush=True)


def main() -> int:
    args = parse_args()
    layout = ShotDatasetLayout(args.dataset_dir)
    clips = load_clips(layout.clips_csv)
    rims = load_rims(layout.rims_json)
    games = [g for g in (args.games or typed_games(clips)) if g in rims]
    print(f"[*] {len(games)} jogos avaliados: {games}")

    # ---- candidatos de todos os jogos avaliados
    rows, labels, groups, meta = [], [], [], []
    fps, ep_stats = {}, Counter()
    for g in games:
        tracks = GameTracks.load(layout.tracks_path(g))
        fps[g] = tracks.fps
        bt = by_track(tracks)
        shots = [c for c in clips if c.game_id == g and c.label == LABEL_SHOT]
        unsure = [c for c in clips if c.game_id == g and c.label == LABEL_UNSURE]
        eps = episodes_by_take(tracks, rims[g], args.rim_k, gap=int(round(tracks.fps)))
        for ep, rim in eps:
            s, e, _ = ep
            ep_shots = [c for c in shots if s - 45 <= c.center_frame <= e + 15]
            ep_stats.update(episodios=1, com_arremesso=int(bool(ep_shots)))
            for tid, frame, feats in candidates(tracks, bt, rim, ep, args.top):
                if any(u.track_id == tid and abs(u.center_frame - frame) <= 30 for u in unsure):
                    continue
                pos = any(c.track_id == tid for c in ep_shots)
                rows.append(feats)
                labels.append(int(pos))
                groups.append(g)
                meta.append((g, tid, frame))
        print(f"[*] {g}: {len(eps)} episódios", flush=True)
    X, y, groups = np.asarray(rows, np.float32), np.asarray(labels), np.asarray(groups)
    print(f"[*] {len(y)} pares (episódio, jogador), {int(y.sum())} positivos; {dict(ep_stats)}", flush=True)

    if args.save_model:
        import joblib
        args.save_model.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"model": make_ep_model().fit(X, y), "feature_names": EP_FEATURES,
                     "threshold": args.rim_threshold, "pose_enter": args.pose_enter, "rim_k": args.rim_k, "top": args.top, "games": games}, args.save_model)
        print(f"[*] modelo do aro salvo em {args.save_model} ({len(y)} pares, {int(y.sum())} positivos)")
        return 0

    # ---- GBM do aro, fora da amostra
    oof = np.zeros(len(y))
    for g in games:
        test = groups == g
        oof[test] = make_ep_model().fit(X[~test], y[~test]).predict_proba(X[test])[:, 1]

    def rim_events(thr):
        out = defaultdict(list)
        for (g, tid, frame), sc in zip(meta, oof):
            if sc >= thr:
                out[g].append(ShotEvent(g, tid, frame, float(sc)))
        return {g: dedupe(out.get(g, []), int(fps[g])) for g in games}

    report = {"games": games, "rim_k": args.rim_k, "episodes": dict(ep_stats), "rim_only": {}, "pose": {},
              "combined": {}}
    print("\n[*] só o aro:")
    for thr in (0.3, 0.5, 0.7, 0.8, 0.9):
        r = evaluate(rim_events(thr), clips, fps, args.tolerance)
        report["rim_only"][thr] = r
        show(f"aro limiar {thr}", r)

    # ---- detector de pose (fora da amostra) e combinação
    cache = args.output_json.with_name("eval_types_windows.npz")
    z = np.load(cache)
    WX, Wy, Wg = z["X"], z["y"], z["groups"]
    pose_scored = {}
    prebuild_game_windows(layout, games, args.window, args.min_crop_height, workers=args.workers)
    for g in games:
        train = Wg != g
        model = make_gbm(0).fit(WX[train], Wy[train])
        tracks = GameTracks.load(layout.tracks_path(g))
        pose_scored[g] = (tracks, pose_scores(layout, g, model, args.window, args.min_crop_height))
        print(f"    pose {g}: pontuado", flush=True)

    def pose_events(enter):
        return {g: detect_events(t, rp, enter, enter * EXIT_TO_ENTER_RATIO, refractory_frames=args.refractory)
                for g, (t, rp) in pose_scored.items()}

    print("\n[*] só pose:")
    best_pose = None
    for enter in list(EVENT_SWEEP) + [0.97, 0.98, 0.99]:
        r = evaluate(pose_events(float(enter)), clips, fps, args.tolerance)
        report["pose"][float(enter)] = r
        show(f"pose enter {enter}", r)
        if best_pose is None or r["total"]["f1"] > report["pose"][best_pose]["total"]["f1"]:
            best_pose = float(enter)

    if args.export_events:
        export_events(args, games, fps, pose_events, rim_events)
    print("\n[*] pose + aro:")
    best = None
    for enter in (best_pose, 0.9, 0.95, 0.97):
        pe = pose_events(enter)
        for thr in (0.5, 0.7, 0.8, 0.9):
            re_ = rim_events(thr)
            comb = {}
            for g in games:
                tol = int(round(args.tolerance * fps[g]))
                extra = [e for e in re_[g] if all(abs(e.frame_id - p.frame_id) > tol for p in pe[g])]
                comb[g] = sorted(pe[g] + extra, key=lambda e: e.frame_id)
            r = evaluate(comb, clips, fps, args.tolerance)
            key = f"pose {enter} + aro {thr}"
            report["combined"][key] = r
            show(key, r)
            if best is None or r["total"]["f1"] > report["combined"][best]["total"]["f1"]:
                best = key
    if args.export_unlabeled:
        enter, thr = float(best.split()[1]), float(best.split()[-1])
        pe, re_ = pose_events(enter), rim_events(thr)
        fresh = load_clips(layout.clips_csv)
        n = 0
        for g in games:
            tol = int(round(args.tolerance * fps[g]))
            rim_only = [e for e in re_[g] if all(abs(e.frame_id - p.frame_id) > tol for p in pe[g])]
            src = {(e.track_id, e.frame_id): "eval-aro" for e in rim_only}
            m = match_events(sorted(pe[g] + rim_only, key=lambda e: e.frame_id),
                             [c for c in fresh if c.game_id == g], tolerance_frames=tol)
            second = int(round(fps[g]))
            for e in m.unlabeled_events:
                new = Clip(g, e.track_id, e.frame_id, max(0, e.frame_id - second), e.frame_id + second,
                           source=src.get((e.track_id, e.frame_id), "eval-pose"), rule_score=round(e.score, 4))
                before = len(fresh)
                fresh = merge_new_clips(fresh, [new], merge_frames=tol)
                n += len(fresh) - before
        save_clips(layout.clips_csv, fresh)
        print(f"[*] {n} eventos sem rótulo exportados para clips.csv (fontes eval-pose / eval-aro)")
    report["best_pose"] = best_pose
    report["best_combined"] = best
    print(f"\n[*] melhor pose: {best_pose}; melhor combinação: {best}")
    show("melhor pose", report["pose"][best_pose])
    show("melhor combinação", report["combined"][best])
    for g, v in report["combined"][best]["per_game"].items():
        pv = report["pose"][best_pose]["per_game"][g]
        print(f"    {g:<14} pose F1={pv['f1']:.2f} (R={pv['recall']:.2f})  ->  combinado F1={v['f1']:.2f} "
              f"(R={v['recall']:.2f} P={v['precision']:.2f})")
    groups = parse_groups(args.group)
    report["groups"] = {"pose": group_totals(report["pose"][best_pose]["per_game"], groups),
                        "combined": group_totals(report["combined"][best]["per_game"], groups)}
    for name in groups:
        pv, cv = report["groups"]["pose"][name], report["groups"]["combined"][name]
        print(f"    grupo {name:<8} pose P={pv['precision']:.2f} R={pv['recall']:.2f} F1={pv['f1']:.2f}  ->  "
              f"combinado P={cv['precision']:.2f} R={cv['recall']:.2f} F1={cv['f1']:.2f}")

    args.output_json.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=float) + "\n")
    print(f"[*] relatório: {args.output_json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
