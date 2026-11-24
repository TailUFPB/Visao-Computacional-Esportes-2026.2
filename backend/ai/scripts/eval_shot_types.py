"""Avaliação por tipo de arremesso (arremesso, bandeja, enterrada, lance livre).

Validação deixando um jogo de fora, só nos jogos anotados com tipo. Para
cada jogo avaliado:

1. Detecção: treina o GBM de arremesso sem esse jogo e reprocessa o jogo
   inteiro com ele. Mede precisão/recall/F1 por evento (como o
   eval_shooting_events.py) e o recall por tipo: quantas bandejas,
   enterradas etc. o detector acha.
2. Tipo: treina um classificador de tipo (GBM multiclasse) nos arremessos
   rotulados dos outros jogos e dá um tipo a cada evento detectado. Daí
   saem precisão/recall/F1 de ponta a ponta por tipo (o evento precisa ser
   detectado E receber o tipo certo).

Features de tipo, a partir do cache (sem replay): posição do jogador em
relação ao aro marcado à mão (rims.json, em larguras de aro), altura do
punho em relação ao aro, salto, deslocamento e a fração de frames em que o
detector viu jump-shot / layup-dunk no jogador.

O limiar de entrada da histerese é o de maior F1 por evento somando os
jogos fora da amostra (mesmo critério do treino); o resultado no limiar do
modelo de produção também sai no relatório.

Uso:
    uv run python scripts/eval_shot_types.py
    uv run python scripts/eval_shot_types.py --pools reanotados --games LPB1_Jogo4 LPB3_Jogo3
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.core.console import silence_library_noise

silence_library_noise()

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from src.actions.learned_shooting_classifier import (
    DEFAULT_SHOOTING_MODEL_PATH,
    ShootingModelBundle,
)
from src.actions.shot_dataset import (
    LABEL_SHOT,
    LABEL_UNSURE,
    Clip,
    GameTracks,
    ShotDatasetLayout,
    detect_events,
    RimTimeline,
    load_clips,
    load_rims,
    match_events,
)
from src.actions.shot_dataset.events import ShotEvent
from src.actions.shot_dataset.window_cache import (
    WindowScores,
    load_or_build_game_windows,
    prebuild_game_windows,
    score_shots,
)
from src.actions.shot_dataset.training import (
    EVENT_SWEEP,
    EXIT_TO_ENTER_RATIO,
    build_window_dataset,
    make_gbm,
)

# Os 10 jogos da issue #33, reanotados com o critério novo (bandeja é arremesso)
# Os 10 jogos reanotados na issue #33 (João). O padrão do --games agora são
# todos os jogos com tipo em todo arremesso (typed_games): estes e os da #34.
REANNOTATED = [
    "LPB1_Jogo1", "LPB1_Jogo4", "LPB1_Jogo8", "LPB1_Jogo16", "LPB2_Jogo1",
    "LPB2_Jogo2", "LPB3_Jogo3", "LPB3_Jogo6a", "LPB3_Jogo7", "PAU3x3_Etapa2",
]
TYPES = ["jump_shot", "layup", "dunk", "free_throw"]
TYPE_PT = {"jump_shot": "arremesso", "layup": "bandeja", "dunk": "enterrada", "free_throw": "lance livre"}
CLASS_JUMP_SHOT, CLASS_LAYUP_DUNK = 5, 6
# COCO: 9/10 punhos, 15/16 tornozelos
WRISTS, ANKLES = (9, 10), (15, 16)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset-dir", type=Path, default=ShotDatasetLayout().root)
    parser.add_argument("--games", nargs="+", default=None,
                        help="Jogos avaliados (um de fora por vez). Padrão: os com tipo em todo arremesso.")
    parser.add_argument("--group", action="append", default=[], metavar="NOME=G1,G2",
                        help="Soma TP/FP/FN de um grupo de jogos no relatório (pode repetir).")
    parser.add_argument("--pools", nargs="+", default=["todos", "reanotados"], choices=("todos", "reanotados"),
                        help="Com que jogos treinar o detector: todos os do dataset ou só os reanotados.")
    parser.add_argument("--window", type=int, default=30)
    parser.add_argument("--min-crop-height", type=int, default=64)
    parser.add_argument("--workers", type=int, default=4,
                        help="Processos para montar o cache de janelas dos jogos que ainda não têm.")
    parser.add_argument("--tolerance", type=float, default=1.0)
    parser.add_argument("--refractory", type=int, default=45)
    parser.add_argument("--prod-model", type=Path, default=Path(DEFAULT_SHOOTING_MODEL_PATH))
    parser.add_argument("--output-json", type=Path, default=Path("outputs/shooting/eval_types.json"))
    return parser.parse_args()


# ---------------------------------------------------------------- features de tipo

TYPE_FEATURES = [
    "dx_rim", "dy_feet_rim", "dist_rim", "box_h", "wrist_above_rim", "wrist_rim_dist_min",
    "jump", "move_x", "frac_jump_shot", "frac_layup_dunk",
    # lance livre: jogo parado, arremessador parado e sozinho
    "others_motion", "others_motion_max", "shooter_motion_before", "n_others_near", "others_dist_min",
]
CLASS_BALL = 0


def typed_games(clips: Sequence[Clip]) -> List[str]:
    """Jogos anotados com o critério novo: têm arremesso e todos com tipo."""
    shots = [c for c in clips if c.label == LABEL_SHOT]
    games = {c.game_id for c in shots}
    return sorted(g for g in games if all(c.shot_type in TYPES for c in shots if c.game_id == g))


def rim_at(timeline: RimTimeline, frame: int) -> dict:
    """O aro do trecho de câmera do frame, no formato que as features usam."""
    rim = timeline.at(frame)
    return {"x": rim.x, "y": rim.y, "width": rim.width}


def parse_groups(specs: Sequence[str]) -> Dict[str, List[str]]:
    groups = {}
    for spec in specs:
        name, _, games = spec.partition("=")
        groups[name] = [g for g in games.split(",") if g]
    return groups


def group_totals(per_game: Dict[str, Dict], groups: Dict[str, List[str]]) -> Dict[str, Dict]:
    out = {}
    for name, games in groups.items():
        total = Counter()
        for g in games:
            if g in per_game:
                total.update(tp=per_game[g]["tp"], fp=per_game[g]["fp"], fn=per_game[g]["fn"])
        out[name] = prf(total["tp"], total["fp"], total["fn"])
    return out


def type_features(tracks: GameTracks, by_track: Dict[int, np.ndarray], track_id: int, frame: int,
                  rim: dict) -> np.ndarray:
    """Features do jogador em volta do release, em larguras de aro (escala da câmera)."""
    out = np.full(len(TYPE_FEATURES), np.nan, dtype=np.float32)
    idx = by_track.get(track_id)
    if idx is None:
        return out
    frames = tracks.frame_ids[idx]
    win = idx[(frames >= frame - 30) & (frames <= frame + 10)]
    if len(win) == 0:
        return out
    near = idx[np.argmin(np.abs(frames - frame))]
    rw = float(rim["width"]) or 1.0
    rx, ry = float(rim["x"]), float(rim["y"])

    x1, y1, x2, y2 = tracks.boxes[near]
    cx, feet = (x1 + x2) / 2, y2
    box_h = max(y2 - y1, 1.0)
    out[0] = abs(cx - rx) / rw
    out[1] = (feet - ry) / rw
    out[2] = np.hypot(cx - rx, feet - ry) / rw
    out[3] = box_h / rw

    kp = tracks.keypoints[win]
    wr = kp[:, list(WRISTS), :]
    ok = wr[..., 2] > 0.3
    if ok.any():
        wy = np.where(ok, wr[..., 1], np.nan)
        wx = np.where(ok, wr[..., 0], np.nan)
        out[4] = (ry - np.nanmin(wy)) / rw              # > 0: punho acima do aro
        out[5] = np.nanmin(np.hypot(wx - rx, wy - ry)) / rw

    bottoms = tracks.boxes[win, 3]
    wf = tracks.frame_ids[win]
    before = bottoms[wf <= frame - 15]
    around = bottoms[np.abs(wf - frame) <= 8]
    if len(before) and len(around):
        out[6] = (np.median(before) - around.min()) / box_h   # pé sobe = salto
    centers = (tracks.boxes[win, 0] + tracks.boxes[win, 2]) / 2
    out[7] = abs(centers[-1] - centers[0]) / box_h
    cls = tracks.class_ids[win]
    out[8] = float(np.mean(cls == CLASS_JUMP_SHOT))
    out[9] = float(np.mean(cls == CLASS_LAYUP_DUNK))
    out[10:15] = _stillness_features(tracks, by_track, track_id, frame, (cx, feet), rw, idx)
    return out


def _path_per_frame(tracks: GameTracks, idx: np.ndarray, rw: float) -> float:
    """Deslocamento médio por frame (centro x, pé y), em larguras de aro."""
    b = tracks.boxes[idx]
    c = np.stack([(b[:, 0] + b[:, 2]) / 2, b[:, 3]], 1)
    return float(np.abs(np.diff(c, axis=0)).sum() / rw / len(idx))


def _stillness_features(tracks: GameTracks, by_track: Dict[int, np.ndarray], track_id: int, frame: int,
                        shooter_xy, rw: float, own: np.ndarray) -> np.ndarray:
    """No lance livre o jogo está parado: os outros quase não andam e ninguém fica perto do arremessador.

    [movimento mediano dos outros, o maior, movimento do arremessador antes do release,
     outros a até 4 larguras de aro, distância ao mais próximo], tudo no 1 s antes do release.
    """
    out = np.full(5, np.nan, dtype=np.float32)
    own_fr = tracks.frame_ids[own]
    pre = own[(own_fr >= frame - 30) & (own_fr <= frame - 5)]
    if len(pre) >= 3:
        out[2] = _path_per_frame(tracks, pre, rw)
    motions, dists = [], []
    for other, idx in by_track.items():
        if other == track_id:
            continue
        fr = tracks.frame_ids[idx]
        w = idx[(fr >= frame - 30) & (fr <= frame)]
        if len(w) < 5 or np.mean(tracks.class_ids[w] == CLASS_BALL) > 0.5:
            continue
        motions.append(_path_per_frame(tracks, w, rw))
        b = tracks.boxes[w[-1]]
        dists.append(np.hypot((b[0] + b[2]) / 2 - shooter_xy[0], b[3] - shooter_xy[1]) / rw)
    out[3] = sum(d < 4 for d in dists)
    if motions:
        out[0], out[1], out[4] = np.median(motions), np.max(motions), min(dists)
    return out


def make_type_model() -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        max_iter=150, learning_rate=0.05, max_depth=3, min_samples_leaf=3,
        l2_regularization=1.0, class_weight="balanced", random_state=0,
    )


# ---------------------------------------------------------------- casamento evento ↔ arremesso

def assign_events(events: Sequence[ShotEvent], shots: Sequence[Clip], tol: int) -> Dict[int, int]:
    """Mesmo critério do match_events (guloso pelo menor Δt, mesmo track): evento -> arremesso."""
    pairs = sorted(
        (abs(s.center_frame - e.frame_id), ei, si)
        for ei, e in enumerate(events) for si, s in enumerate(shots)
        if e.track_id == s.track_id and abs(s.center_frame - e.frame_id) <= tol
    )
    used_e, used_s, out = set(), set(), {}
    for _, ei, si in pairs:
        if ei in used_e or si in used_s:
            continue
        used_e.add(ei)
        used_s.add(si)
        out[ei] = si
    return out


@dataclass
class GameRun:
    game_id: str
    tracks: GameTracks
    replay: object


def prf(tp: int, fp: int, fn: int) -> dict:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": round(p, 3), "recall": round(r, 3), "f1": round(f, 3)}


def wilson(k: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(max(0.0, c - h), 3), round(min(1.0, c + h), 3))


def pose_scores(layout: ShotDatasetLayout, game_id: str, model, window: int, min_crop_height: int) -> WindowScores:
    """Scores do detector de pose por detecção, lidos do cache de janelas.

    Dá o mesmo que o replay_game com LearnedShootingClassifier(model, min_window_frames=window),
    mas o replay roda uma vez por jogo (window_cache.py) e cada modelo é só uma previsão em lote.
    """
    return score_shots(load_or_build_game_windows(layout, game_id, window, min_crop_height), model)


def main() -> int:
    args = parse_args()
    layout = ShotDatasetLayout(args.dataset_dir)
    clips = load_clips(layout.clips_csv)
    rims = load_rims(layout.rims_json)
    all_games = layout.game_ids()
    typed = typed_games(clips)
    eval_games = [g for g in (args.games or typed) if g in all_games]
    groups = parse_groups(args.group)
    print(f"[*] {len(eval_games)} jogos avaliados: {eval_games}")
    missing_rim = [g for g in all_games if g not in rims]
    if missing_rim:
        print(f"[!] sem aro marcado (fora do classificador de tipo): {missing_rim}")

    # ---- dataset de janelas (uma vez, para todos os jogos)
    cache = args.output_json.with_name("eval_types_windows.npz")
    stamp = f"{layout.clips_csv.stat().st_mtime_ns}:{args.window}:{args.min_crop_height}:{','.join(all_games)}"
    if cache.exists() and str(np.load(cache)["stamp"]) == stamp:
        z = np.load(cache)
        windows = SimpleNamespace(X=z["X"], y=z["y"], groups=z["groups"])
        print("[*] janelas do cache", flush=True)
    else:
        print(f"[*] montando janelas de {len(all_games)} jogos...", flush=True)
        windows = build_window_dataset(layout, clips, all_games, window_size=args.window,
                                       min_crop_height_px=args.min_crop_height)
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, X=windows.X, y=windows.y, groups=windows.groups, stamp=stamp)
    print(f"    {len(windows.y)} janelas, {int(windows.y.sum())} de arremesso", flush=True)

    # ---- features de tipo de todos os arremessos com tipo
    tracks_cache: Dict[str, GameTracks] = {}
    by_track_cache: Dict[str, Dict[int, np.ndarray]] = {}

    def load(game: str):
        if game not in tracks_cache:
            t = GameTracks.load(layout.tracks_path(game))
            groups: Dict[int, List[int]] = defaultdict(list)
            for i, tid in enumerate(t.track_ids.tolist()):
                if tid >= 0:
                    groups[tid].append(i)
            tracks_cache[game] = t
            by_track_cache[game] = {k: np.asarray(v) for k, v in groups.items()}
        return tracks_cache[game], by_track_cache[game]

    typed = [c for c in clips if c.label == LABEL_SHOT and c.shot_type in TYPES and c.game_id in rims]
    tX, ty, tg = [], [], []
    for c in typed:
        t, bt = load(c.game_id)
        tX.append(type_features(t, bt, c.track_id, c.center_frame, rim_at(rims[c.game_id], c.center_frame)))
        ty.append(TYPES.index(c.shot_type))
        tg.append(c.game_id)
    tX, ty, tg = np.asarray(tX), np.asarray(ty), np.asarray(tg)
    print(f"[*] {len(ty)} arremessos com tipo: "
          f"{ {TYPE_PT[TYPES[k]]: int(v) for k, v in sorted(Counter(ty.tolist()).items())} }", flush=True)
    for name in list(tracks_cache):
        if name not in eval_games:
            tracks_cache.pop(name)
            by_track_cache.pop(name)

    # ---- classificador de tipo, fora da amostra, nos próprios arremessos rotulados
    type_oof = np.full(len(ty), -1)
    for g in eval_games:
        test = tg == g
        if not test.any():
            continue
        m = make_type_model().fit(tX[~test], ty[~test])
        type_oof[test] = m.classes_[m.predict_proba(tX[test]).argmax(1)]
    mask = type_oof >= 0
    type_only = {}
    for k, name in enumerate(TYPES):
        tp = int(((type_oof == k) & (ty == k) & mask).sum())
        fp = int(((type_oof == k) & (ty != k) & mask).sum())
        fn = int(((type_oof != k) & (ty == k) & mask).sum())
        type_only[name] = prf(tp, fp, fn)
    confusion = np.zeros((len(TYPES), len(TYPES)), dtype=int)
    for a, b in zip(ty[mask], type_oof[mask]):
        confusion[a, b] += 1
    print("\n[*] tipo dado o arremesso certo (fora da amostra):")
    print("    real \\ previsto  " + "  ".join(f"{TYPE_PT[t][:9]:>9}" for t in TYPES))
    for k, t in enumerate(TYPES):
        print(f"    {TYPE_PT[t]:<16} " + "  ".join(f"{v:>9}" for v in confusion[k]))
    for t in TYPES:
        print(f"    {TYPE_PT[t]:<12} {type_only[t]}")

    # ---- detector por jogo de fora + tipo de cada evento
    prod = ShootingModelBundle.load(args.prod_model) if args.prod_model.exists() else None
    report: Dict = {
        "games": eval_games, "tolerance_s": args.tolerance,
        "type_counts": {TYPE_PT[TYPES[k]]: int(v) for k, v in Counter(ty.tolist()).items()},
        "type_given_shot": {"per_type": type_only, "confusion": confusion.tolist(), "labels": TYPES},
        "pools": {},
    }
    prebuild_game_windows(layout, eval_games, args.window, args.min_crop_height, workers=args.workers)
    for pool_name in args.pools:
        pool = set(all_games) if pool_name == "todos" else set(typed)
        print(f"\n[*] detector treinado com: {pool_name} ({len(pool)} jogos)", flush=True)
        runs: List[GameRun] = []
        for g in eval_games:
            train = np.isin(windows.groups, sorted(pool - {g}))
            model = make_gbm(0).fit(windows.X[train], windows.y[train])
            tracks, _ = load(g)
            scores = pose_scores(layout, g, model, args.window, args.min_crop_height)
            runs.append(GameRun(g, tracks, scores))
            print(f"    {g}: pontuado", flush=True)

        def score(enter: float):
            total = Counter()
            for run in runs:
                ev = detect_events(run.tracks, run.replay, enter, enter * EXIT_TO_ENTER_RATIO,
                                   refractory_frames=args.refractory)
                m = match_events(ev, [c for c in clips if c.game_id == run.game_id],
                                 tolerance_frames=int(round(args.tolerance * run.tracks.fps)))
                total.update(tp=m.tp, fp=m.fp, fn=m.fn)
            return prf(total["tp"], total["fp"], total["fn"])

        sweep = {float(e): score(float(e)) for e in EVENT_SWEEP}
        f1s = np.array([s["f1"] for s in sweep.values()])
        best = np.flatnonzero(f1s >= f1s.max() - 1e-9)
        chosen = float(list(sweep)[best[len(best) // 2]])
        operating = {"melhor_f1": chosen}
        if prod is not None:
            operating["producao"] = float(prod.enter_score)

        pool_report = {"sweep": sweep, "operating": {}}
        for op_name, enter in operating.items():
            per_game, per_type, e2e = {}, defaultdict(Counter), defaultdict(Counter)
            dunks = []
            for run in runs:
                g = run.game_id
                fps = run.tracks.fps
                tol = int(round(args.tolerance * fps))
                game_clips = [c for c in clips if c.game_id == g]
                ev = detect_events(run.tracks, run.replay, enter, enter * EXIT_TO_ENTER_RATIO,
                                   refractory_frames=args.refractory)
                m = match_events(ev, game_clips, tolerance_frames=tol)
                per_game[g] = prf(m.tp, m.fp, m.fn) | {"fp_sem_rotulo": m.fp_unlabeled}
                shots = [c for c in game_clips if c.label == LABEL_SHOT]
                assign = assign_events(ev, shots, tol)
                detected = {si for si in assign.values()}
                for si, s in enumerate(shots):
                    if s.shot_type in TYPES:
                        per_type[s.shot_type].update(n=1, hit=int(si in detected))

                # tipo de cada evento (modelo treinado sem este jogo)
                tmodel = None
                if g in rims:
                    train = tg != g
                    tmodel = make_type_model().fit(tX[train], ty[train])
                tracks, bt = load(g)
                unsure = [c for c in game_clips if c.label == LABEL_UNSURE]
                for ei, e in enumerate(ev):
                    if tmodel is None:
                        continue
                    pred = TYPES[int(tmodel.classes_[tmodel.predict_proba(
                        type_features(tracks, bt, e.track_id, e.frame_id, rim_at(rims[g], e.frame_id))[None])[0].argmax()])]
                    if ei in assign:
                        true = shots[assign[ei]].shot_type
                    elif any(u.track_id == e.track_id and abs(u.center_frame - e.frame_id) <= tol for u in unsure):
                        continue
                    else:
                        true = "nao_arremesso"
                    for t in TYPES:
                        if pred == t and true == t:
                            e2e[t]["tp"] += 1
                        elif pred == t:
                            e2e[t]["fp"] += 1
                    if true == "dunk" or pred == "dunk":
                        dunks.append({"jogo": g, "track": e.track_id, "frame": e.frame_id,
                                      "real": TYPE_PT.get(true, true), "previsto": TYPE_PT[pred]})
                for si, s in enumerate(shots):
                    if s.shot_type not in TYPES:
                        continue
                    ei = next((k for k, v in assign.items() if v == si), None)
                    if ei is None:
                        e2e[s.shot_type]["fn"] += 1
                        if s.shot_type == "dunk":
                            dunks.append({"jogo": g, "track": s.track_id, "frame": s.center_frame,
                                          "real": "enterrada", "previsto": "não detectada"})
            # FN de ponta a ponta = arremesso do tipo que não foi detectado OU recebeu outro tipo
            e2e_out = {}
            for t in TYPES:
                n = per_type[t]["n"]
                tp = e2e[t]["tp"]
                e2e_out[t] = prf(tp, e2e[t]["fp"], n - tp)
            total = Counter()
            for v in per_game.values():
                total.update(tp=v["tp"], fp=v["fp"], fn=v["fn"])
            pool_report["operating"][op_name] = {
                "enter": enter,
                "total": prf(total["tp"], total["fp"], total["fn"]),
                "per_game": per_game,
                "recall_by_type": {t: {"n": per_type[t]["n"], "detected": per_type[t]["hit"],
                                       "recall": round(per_type[t]["hit"] / per_type[t]["n"], 3) if per_type[t]["n"] else None,
                                       "ic95": wilson(per_type[t]["hit"], per_type[t]["n"])}
                                   for t in TYPES},
                "end_to_end_by_type": e2e_out,
                "groups": group_totals(per_game, groups),
                "dunk_events": dunks,
            }
            r = pool_report["operating"][op_name]
            print(f"\n  [{pool_name} | limiar {op_name} = {enter}] total {r['total']}")
            for g, v in per_game.items():
                print(f"    {g:<14} P={v['precision']:.2f} R={v['recall']:.2f} F1={v['f1']:.2f} "
                      f"TP={v['tp']} FP={v['fp']} FN={v['fn']}")
            for name, v in r["groups"].items():
                print(f"    grupo {name:<8} P={v['precision']:.2f} R={v['recall']:.2f} F1={v['f1']:.2f} "
                      f"TP={v['tp']} FP={v['fp']} FN={v['fn']}")
            for t in TYPES:
                rt = r["recall_by_type"][t]
                print(f"    detecção {TYPE_PT[t]:<12} {rt['detected']}/{rt['n']}  recall={rt['recall']}  IC95={rt['ic95']}")
            for t in TYPES:
                print(f"    ponta a ponta {TYPE_PT[t]:<12} {e2e_out[t]}")
            for d in dunks:
                print(f"    enterrada? {d}")
        report["pools"][pool_name] = pool_report

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(f"\n[*] relatório: {args.output_json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
