"""Experimento: quanto o filtro do punho custa e quanto afrouxá-lo devolve.

O LearnedShootingClassifier só pontua uma janela se algum frame dela tiver o
punho acima do ombro (wrist_rel_height >= 0). O treino não tem esse filtro:
ele usa todas as janelas completas. Então dá para medir outros filtros sem
retreinar. Os limiares testados são:

- 0: o atual, punho na linha do ombro;
- -0,5: meio torso abaixo do ombro;
- -1: linha do quadril;
- none: sem filtro, valendo só a janela cheia e as 5 poses válidas.

Cada jogo é pontuado pelo GBM treinado sem ele, nas janelas de
eval_types_windows.npz, as mesmas do teste da #33 (eval_shot_types.py). A
medida é por evento, com a mesma histerese, refratário e tolerância. As
features das janelas que o filtro atual descarta ficam guardadas por jogo
em --cache-dir.

Uso:
    uv run python scripts/eval_wrist_gate.py --group "Joao=..." --group "Carlos=..."
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.core.console import silence_library_noise

silence_library_noise()

import numpy as np

from src.actions.shot_dataset import GameTracks, ShotDatasetLayout, detect_events, load_clips, match_events
from src.actions.shot_dataset.training import EVENT_SWEEP, EXIT_TO_ENTER_RATIO, make_gbm
from src.actions.shot_dataset.window_cache import (
    MIN_VALID_FRAMES,
    POSE_FLOATS,
    GameWindows,
    load_or_build_game_windows,
)
from src.actions.window_features import WindowFeatureBuilder

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_shot_types import parse_groups, prf, typed_games  # noqa: E402

GATES = {"0": 0.0, "-0.5": -0.5, "-1": -1.0, "none": None}
SWEEP = sorted(set(float(e) for e in EVENT_SWEEP) | {0.95, 0.97})


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset-dir", type=Path, default=ShotDatasetLayout().root)
    p.add_argument("--games", nargs="+", default=None, help="Padrão: os jogos com tipo em todo arremesso.")
    p.add_argument("--group", action="append", default=[], metavar="NOME=G1,G2")
    p.add_argument("--gates", nargs="+", default=list(GATES), choices=list(GATES))
    p.add_argument("--window", type=int, default=30)
    p.add_argument("--min-crop-height", type=int, default=64)
    p.add_argument("--tolerance", type=float, default=1.0)
    p.add_argument("--refractory", type=int, default=45)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--windows-npz", type=Path, default=Path("outputs/shooting/eval_types_windows.npz"))
    p.add_argument("--cache-dir", type=Path, default=Path("outputs/shooting/gate_features"))
    p.add_argument("--output-json", type=Path, default=Path("outputs/shooting/eval_wrist_gate.json"))
    return p.parse_args()


def wrist_height(windows: GameWindows) -> np.ndarray:
    """Punho do braço mais alto, em alturas de torso acima do ombro (NaN sem pose)."""
    return np.fmax(windows.pose[:, POSE_FLOATS.index("wrist_rel_height_left")],
                   windows.pose[:, POSE_FLOATS.index("wrist_rel_height_right")])


def gate_rows(windows: GameWindows, gate: Optional[float]) -> np.ndarray:
    """Chamadas que o classificador pontuaria com este filtro do punho."""
    base = windows.full & (windows.valid_count() >= MIN_VALID_FRAMES)
    high = windows.valid if gate is None else windows.valid & (wrist_height(windows) >= gate)
    return np.flatnonzero(base & (windows._window_sum(high) > 0))


def _features_one(root: str, game_id: str, window: int, min_crop: int, cache_dir: str) -> str:
    """Features das janelas sem filtro que o cache de janelas não guarda (as que o filtro atual descarta)."""
    layout = ShotDatasetLayout(Path(root))
    windows = load_or_build_game_windows(layout, game_id, window, min_crop)
    path = Path(cache_dir) / f"{game_id}_w{window}_h{min_crop}.npz"
    if path.exists():
        with np.load(path, allow_pickle=False) as data:
            if str(data["tag"]) == windows.tag:
                return game_id
    extra = np.setdiff1d(gate_rows(windows, None), windows.shot_rows)
    builder = WindowFeatureBuilder()
    X = np.array([builder.build(*windows.window(int(k))) for k in extra], dtype=np.float32)
    X = X.reshape(len(extra), windows.shot_X.shape[1])
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, tag=np.array(windows.tag), rows=extra.astype(np.int32), X=X)
    return game_id


def all_features(layout: ShotDatasetLayout, windows: GameWindows, args) -> Dict[int, np.ndarray]:
    """call -> features, para toda chamada que algum filtro testado pontua."""
    path = args.cache_dir / f"{windows.game_id}_w{args.window}_h{args.min_crop_height}.npz"
    with np.load(path, allow_pickle=False) as data:
        rows = np.concatenate([windows.shot_rows, data["rows"]])
        X = np.concatenate([windows.shot_X, data["X"]])
    return rows, X


def score_game(windows: GameWindows, rows: np.ndarray, probs: np.ndarray, gate: Optional[float]):
    keep = np.isin(rows, gate_rows(windows, gate))
    call_scores = np.zeros(len(windows), dtype=np.float64)
    call_scores[rows[keep]] = probs[keep]
    return windows.scores_from_calls(call_scores)


def main() -> int:
    args = parse_args()
    layout = ShotDatasetLayout(args.dataset_dir)
    clips = load_clips(layout.clips_csv)
    games = [g for g in (args.games or typed_games(clips)) if layout.tracks_path(g).exists()]
    groups = parse_groups(args.group)
    print(f"[*] {len(games)} jogos; filtros {args.gates}", flush=True)

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(_features_one, str(layout.root), g, args.window, args.min_crop_height,
                               str(args.cache_dir)) for g in games]
        for done, future in enumerate(as_completed(futures), start=1):
            print(f"    features {future.result()} ({done}/{len(games)})", flush=True)

    z = np.load(args.windows_npz)
    WX, Wy, Wg = z["X"], z["y"], z["groups"]
    # totals[gate][enter] -> Counter por jogo
    per_game: Dict[str, Dict[float, Dict[str, Counter]]] = {g: {e: {} for e in SWEEP} for g in args.gates}
    for g in games:
        model = make_gbm(0).fit(WX[Wg != g], Wy[Wg != g])
        windows = load_or_build_game_windows(layout, g, args.window, args.min_crop_height)
        rows, X = all_features(layout, windows, args)
        probs = model.predict_proba(X)[:, 1]
        tracks = GameTracks.load(layout.tracks_path(g))
        game_clips = [c for c in clips if c.game_id == g]
        tol = int(round(args.tolerance * tracks.fps))
        for name in args.gates:
            scores = score_game(windows, rows, probs, GATES[name])
            for enter in SWEEP:
                ev = detect_events(tracks, scores, enter, enter * EXIT_TO_ENTER_RATIO,
                                   refractory_frames=args.refractory)
                m = match_events(ev, game_clips, tolerance_frames=tol)
                per_game[name][enter][g] = Counter(tp=m.tp, fp=m.fp, fn=m.fn, fp_unlabeled=m.fp_unlabeled)
        print(f"    {g}: pontuado ({len(rows)} janelas)", flush=True)

    def total(name: str, enter: float, subset: List[str]) -> Dict:
        c = sum((per_game[name][enter][g] for g in subset), Counter())
        return prf(c["tp"], c["fp"], c["fn"]) | {"fp_sem_rotulo": c["fp_unlabeled"]}

    report: Dict = {"games": games, "gates": {}}
    print(f"\n{'filtro':<8}{'enter':>6}{'P':>7}{'R':>7}{'F1':>7}{'TP':>6}{'FP':>7}{'FN':>6}"
          + "".join(f"   {n} R / F1" for n in groups))
    for name in args.gates:
        sweep = {e: total(name, e, games) for e in SWEEP}
        best = max(SWEEP, key=lambda e: sweep[e]["f1"])
        entry = {"sweep": sweep, "best_enter": best, "groups": {}}
        for enter in sorted({best, 0.9, 0.95}):
            r = sweep[enter]
            line = f"{name:<8}{enter:>6.2f}{r['precision']:>7.3f}{r['recall']:>7.3f}{r['f1']:>7.3f}" \
                   f"{r['tp']:>6}{r['fp']:>7}{r['fn']:>6}"
            for gname, gg in groups.items():
                gr = total(name, enter, [x for x in gg if x in games])
                entry["groups"].setdefault(gname, {})[enter] = gr
                line += f"   {gr['recall']:.2f} / {gr['f1']:.2f}"
            print(line + ("   <- melhor F1" if enter == best else ""))
        entry["per_game_best"] = {g: prf(**{k: per_game[name][best][g][k] for k in ("tp", "fp", "fn")})
                                  for g in games}
        report["gates"][name] = entry

    print(f"\n{'recall por jogo (no melhor enter)':<36}" + "".join(f"{n:>9}" for n in args.gates))
    for g in games:
        print(f"{g:<36}" + "".join(f"{report['gates'][n]['per_game_best'][g]['recall']:>9.2f}" for n in args.gates))

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    print(f"\n[*] {args.output_json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
