"""Arremessos e acertos de ponta a ponta, sem anotação: detector de arremesso + GBM de acerto/erro.

Para cada jogo:
1. o modelo de arremesso (v3 + refratário) reprocessa o cache e dispara eventos;
2. cada evento vira uma janela de resultado. O evento não cai exatamente no
   release: a diferença típica (mediana de release - evento) é medida nos
   jogos de TREINO, nos eventos que casam com um arremesso rotulado;
3. na janela, mede a bola (cache de bola, completado com o RF-DETR onde
   faltar). Evento em que a bola não chega perto do aro é descartado
   (passe, drible; o corte mantém 97% dos arremessos de treino, ver
   verify_shot_events.py). Nos que ficam, o movimento e o fluxo da rede
   (lendo o vídeo) entram e o GBM de acerto/erro decide;
4. compara com o gabarito: arremessos detectados x rotulados, e o
   aproveitamento (FG%) previsto x real por jogo.

O FG% previsto mistura os dois erros: arremessos que o detector perde ou
inventa e acertos/erros trocados. É o número que um usuário veria.

Uso:
    uv run python scripts/predict_shot_outcomes.py                     # jogos de validação
    uv run python scripts/predict_shot_outcomes.py --games LPB1_Jogo4
    uv run python scripts/predict_shot_outcomes.py --save-params models/shooting/outcome_params.json

--save-params grava a diferença release - evento e o corte da checagem da
bola, que o main_3x3.py usa para dizer se cada arremesso foi cesta.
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

import joblib
import numpy as np

from src.actions.learned_shooting_classifier import (
    DEFAULT_SHOOTING_MODEL_PATH,
    ShootingModelBundle,
)
from src.actions.shot_dataset import (
    LABEL_SHOT,
    OUTCOME_MAKE,
    BallDetections,
    Clip,
    GameSplit,
    GameTracks,
    ShotDatasetLayout,
    compute_outcome_features,
    detect_events,
    load_clips,
    load_rims,
    shot_window,
)
from src.actions.shot_dataset.ball import detect_frames
from src.actions.shot_dataset.videos import find_video
from src.actions.shot_dataset.window_cache import load_or_build_game_windows, score_shots
from src.actions.shot_dataset.outcome import OUTCOME_FEATURE_NAMES, ball_track, outcome_clips, outcome_features
from src.actions.shot_outcome import OutcomeParams
from src.core.console import console, info, step
from src.detectors.players.rfdetr_detector import RFDETRDetector

silence_library_noise()

MIN_DIST = OUTCOME_FEATURE_NAMES.index("min_dist")
NET_FEATURE_NAMES = ["net_peak", "net_active", "control_peak", "peak_offset", "flow_peak", "flow_active"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset-dir", type=Path, default=ShotDatasetLayout().root)
    parser.add_argument("--games", nargs="+", default=None, help="Padrão: os jogos de validação.")
    parser.add_argument("--shot-model", type=Path, default=Path(DEFAULT_SHOOTING_MODEL_PATH))
    parser.add_argument("--refractory", type=int, default=45, help="Refratário do detector (frames).")
    parser.add_argument("--outcome-model", type=Path, default=Path("models/shooting/outcome_gbm.joblib"))
    parser.add_argument("--weights", type=Path, default=Path("models/detector/rfdetr-m-basketball.pth"))
    parser.add_argument("--tolerance", type=float, default=1.0, help="Segundos para casar evento e arremesso.")
    parser.add_argument("--min-crop-height", type=int, default=64)
    parser.add_argument("--out", type=Path, default=Path("outputs/shooting/predict_outcomes.json"))
    parser.add_argument("--offset-cache", type=Path, default=Path("outputs/shooting/predict_offset.json"),
                        help="Guarda a diferença release - evento medida no treino (refeita se o modelo ou o "
                             "dataset mudar).")
    parser.add_argument("--save-params", type=Path, default=None,
                        help="Grava offset e corte da bola para o main_3x3.py (models/shooting/outcome_params.json).")
    parser.add_argument("--no-ball-check", action="store_true",
                        help="Não descarta os eventos em que a bola fica longe do aro.")
    return parser.parse_args()


def model_events(layout, game_id, bundle, refractory, min_crop):
    """Eventos do detector de arremesso; scores pelo cache de janelas (o mesmo que o replay, sem refazê-lo)."""
    tracks = GameTracks.load(layout.tracks_path(game_id))
    scores = score_shots(load_or_build_game_windows(layout, game_id, bundle.window_size, min_crop), bundle.model)
    return tracks, detect_events(tracks, scores, bundle.enter_score, bundle.exit_score, refractory_frames=refractory)


def ball_check_cut(layout, clips, rims, train_games, keep: float = 97.0) -> float:
    """Menor distância bola-aro (larguras) que mantém keep% dos arremessos de treino."""
    dists = []
    for g in train_games:
        if g not in rims or not layout.ball_path(g).exists():
            continue
        meta = GameTracks.load(layout.tracks_path(g))
        cache = BallDetections.load(layout.ball_path(g))
        for c in clips:
            if c.game_id == g and c.label == LABEL_SHOT:
                dists.append(outcome_features(ball_track(c, cache, rims[g].at(c.center_frame), meta.frame_size[0], meta.fps))[MIN_DIST])
    return float(np.percentile(dists, keep))


def match(events, shots: List[Clip], tolerance: int) -> Dict[int, Clip]:
    """Evento (índice) -> arremesso rotulado do mesmo jogador a ±tolerance; cada um casa uma vez."""
    pairs = sorted(((abs(e.frame_id - s.center_frame), i, j) for i, e in enumerate(events)
                    for j, s in enumerate(shots)
                    if e.track_id == s.track_id and abs(e.frame_id - s.center_frame) <= tolerance))
    used_e, used_s, out = set(), set(), {}
    for _, i, j in pairs:
        if i not in used_e and j not in used_s:
            used_e.add(i); used_s.add(j); out[i] = shots[j]
    return out


def main() -> int:
    args = parse_args()
    layout = ShotDatasetLayout(args.dataset_dir)
    split = GameSplit.load(layout.splits_json)
    games = args.games or split.val
    if set(games) & set(split.test):
        print(f"ERROR: jogos de teste final só no fim: {sorted(set(games) & set(split.test))}", file=sys.stderr)
        return 1
    clips = load_clips(layout.clips_csv)
    rims = load_rims(layout.rims_json)
    bundle = ShootingModelBundle.load(args.shot_model)
    outcome = joblib.load(args.outcome_model)
    console.rule("[bold]Arremessos e acertos de ponta a ponta")

    # 1. diferença release - evento, medida só nos jogos de treino (guardada; refeita se algo mudar)
    train_games = [g for g in split.train if any(c.game_id == g and c.label == LABEL_SHOT for c in clips)]
    key = {"shot_model": str(args.shot_model), "model_mtime": args.shot_model.stat().st_mtime,
           "refractory": args.refractory, "train_games": train_games,
           "shots": sorted(c.clip_id for c in clips if c.game_id in train_games and c.label == LABEL_SHOT)}
    cached = json.loads(args.offset_cache.read_text()) if args.offset_cache.exists() else {}
    if cached.get("key") == key:
        offset, n_offsets = cached["offset"], cached["n"]
    else:
        offsets = []
        with step(f"Medindo release - evento em {len(train_games)} jogos de treino"):
            for g in train_games:
                tracks, events = model_events(layout, g, bundle, args.refractory, args.min_crop_height)
                shots = [c for c in clips if c.game_id == g and c.label == LABEL_SHOT]
                for i, s in match(events, shots, int(round(args.tolerance * tracks.fps))).items():
                    offsets.append(s.center_frame - events[i].frame_id)
        offset, n_offsets = int(round(float(np.median(offsets)))), len(offsets)
        args.offset_cache.parent.mkdir(parents=True, exist_ok=True)
        args.offset_cache.write_text(json.dumps({"key": key, "offset": offset, "n": n_offsets}, indent=2) + "\n")
    info("release - evento", f"mediana {offset} frames ({n_offsets} eventos casados no treino)")
    max_dist = None if args.no_ball_check else ball_check_cut(layout, clips, rims, train_games)
    if max_dist is not None:
        info("checagem da bola", f"bola a até {max_dist:.1f} larguras do aro (97% dos arremessos de treino)")
    if args.save_params:
        OutcomeParams(offset, max_dist, str(args.shot_model)).save(args.save_params)
        info("parâmetros do pipeline", str(args.save_params))

    with step("Carregando o RF-DETR (bola onde o cache não cobre)"):
        detector = RFDETRDetector(weights_path=str(args.weights), confidence=0.05)

    report = {"games": games, "offset_frames": offset, "ball_check_max_dist": max_dist, "by_game": {}}
    totals = {"real_shots": 0, "real_makes": 0, "events": 0, "matched": 0, "pred_makes": 0,
              "matched_outcome_right": 0, "matched_labeled": 0}
    for g in games:
        tracks, events = model_events(layout, g, bundle, args.refractory, args.min_crop_height)
        video = find_video(tracks)
        if video is None:
            print(f"[!] {g}: vídeo não encontrado ({tracks.video_path}); pulando")
            continue
        fps, height = tracks.fps, tracks.frame_size[0]
        labeled = outcome_clips(clips, [g])                    # make/miss, sem unsure, sem duplicatas
        shots = [c for c in clips if c.game_id == g and c.label == LABEL_SHOT]
        matched = match(events, shots, int(round(args.tolerance * fps)))

        pseudo = [Clip(g, e.track_id, e.frame_id + offset, e.frame_id + offset - 30, e.frame_id + offset + 30,
                       source="model", label=LABEL_SHOT) for e in events]
        cache_path = layout.ball_path(g)
        cache = BallDetections.load(cache_path) if cache_path.exists() else BallDetections.empty(g, 0.05, str(args.weights))
        needed = set().union(*(set(shot_window(p, fps)) for p in pseudo)) if pseudo else set()
        ran = detect_frames(detector, str(video), needed, cache)
        if ran:
            cache.save(cache_path)

        balls = [outcome_features(ball_track(p, cache, rims[g].at(p.center_frame), height, fps)) for p in pseudo]
        n_raw = len(events)
        if max_dist is not None:
            keep = [i for i, b in enumerate(balls) if b[MIN_DIST] <= max_dist]
            events, pseudo, balls = [events[i] for i in keep], [pseudo[i] for i in keep], [balls[i] for i in keep]
            matched = match(events, shots, int(round(args.tolerance * fps)))
        rows = []
        for p, ball in zip(pseudo, balls):
            net = compute_outcome_features(video, p, rims[g].at(p.center_frame), fps)
            rows.append(np.concatenate([ball, [getattr(net, n) for n in NET_FEATURE_NAMES]]))
        prob = outcome["model"].predict_proba(np.array(rows))[:, 1] if rows else np.zeros(0)
        pred_make = prob >= outcome["threshold"]

        right = int(sum(pred_make[i] == (s.outcome == OUTCOME_MAKE) for i, s in matched.items()
                    if s.outcome in ("make", "miss")))
        n_lab = sum(s.outcome in ("make", "miss") for s in matched.values())
        real_makes = sum(c.outcome == OUTCOME_MAKE for c in labeled)
        g_report = {
            "real_shots": len(labeled), "real_makes": real_makes,
            "real_fg": round(real_makes / len(labeled), 3) if labeled else None,
            "events_before_ball_check": n_raw, "events": len(events), "matched_to_shot": len(matched), "pred_makes": int(pred_make.sum()),
            "pred_fg": round(float(pred_make.mean()), 3) if len(events) else None,
            "outcome_accuracy_on_matched": round(right / n_lab, 3) if n_lab else None,
            "ball_frames_detected_now": ran,
        }
        report["by_game"][g] = g_report
        for k, v in (("real_shots", len(labeled)), ("real_makes", real_makes), ("events", len(events)),
                     ("matched", len(matched)), ("pred_makes", int(pred_make.sum())),
                     ("matched_outcome_right", right), ("matched_labeled", n_lab)):
            totals[k] += v
        console.print(f"[bold green]✔[/] {g}: {len(labeled)} arremessos reais ({real_makes} cestas) | "
                      f"{len(events)} detectados, {len(matched)} casam | {int(pred_make.sum())} cestas previstas | "
                      f"FG% real {g_report['real_fg']:.0%} x previsto {g_report['pred_fg']:.0%}")

    t = totals
    report["total"] = {**t, "real_fg": round(t["real_makes"] / t["real_shots"], 3),
                       "pred_fg": round(t["pred_makes"] / t["events"], 3) if t["events"] else None,
                       "outcome_accuracy_on_matched": round(t["matched_outcome_right"] / t["matched_labeled"], 3)
                       if t["matched_labeled"] else None}
    r = report["total"]
    console.print(f"\n[bold]Total[/]: {t['real_shots']} arremessos reais, {t['events']} detectados "
                  f"({t['matched']} casam com um arremesso rotulado). Cestas: {t['real_makes']} reais x "
                  f"{t['pred_makes']} previstas. FG% {r['real_fg']:.0%} real x {r['pred_fg']:.0%} previsto. "
                  f"Acerto/erro certo em {r['outcome_accuracy_on_matched']:.0%} dos arremessos detectados e casados.")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    console.print(f"[*] {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
