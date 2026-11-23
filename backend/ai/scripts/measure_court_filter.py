"""Quanto o filtro de quadra mudaria o modelo de arremesso: mede, não muda nada.

O main_3x3.py descarta quem tem o pé fora da área de jogo (CourtFilterStep):
torcida, banco, aquecimento. O cache do arremesso (data/shooting/tracks)
guarda todo mundo, e o treino e a avaliação não filtram. Antes de levar o
filtro para o modelo, este script mede nos jogos que têm calibração da
quadra (assets/calibration/*.json com o mesmo vídeo do cache):

1. detecções de jogador fora da quadra (pose que deixaria de ser calculada);
2. arremessos e rebotes rotulados fora (tem que ser ~0: senão a margem corta
   lance de verdade, como arremesso de canto ou pé na linha);
3. candidatos "não" fora (anotação que deixaria de existir);
4. falsos positivos do modelo fora, por tipo (o ganho no modelo), e os
   acertos que o filtro tiraria.

Tudo sai do cache: não precisa do vídeo.

Uso:
    uv run python scripts/measure_court_filter.py
    uv run python scripts/measure_court_filter.py --model models/checkpoint_2026-11-18/shot_atual.joblib
    uv run python scripts/measure_court_filter.py --margins 0.5 1.0 2.0 --no-model
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

# scripts/ esta fora do PYTHONPATH default — adiciona a raiz do projeto.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from src.actions.learned_shooting_classifier import ShootingModelBundle, create_shooting_state_manager
from src.actions.shot_dataset import (
    LABEL_NO_SHOT,
    LABEL_REBOUND,
    LABEL_SHOT,
    Clip,
    GameTracks,
    ShotDatasetLayout,
    detect_events,
    load_clips,
    match_events,
    replay_game,
)
from src.actions.shot_dataset.diagnostics import FalseEvent, box_near, classify_false_event
from src.actions.shot_dataset.videos import GAME_PREFIX
from src.core.court_filter_step import feet_inside_court
from src.detectors.players.classes import PLAYER_CLASS_IDS
from src.homography import HalfCourtModel, StaticHomographyStep

CALIBRATION_DIR = Path("assets/calibration")
DEFAULT_MODEL = Path("models/checkpoint_2026-11-18/shot_atual.joblib")
DEFAULT_COURT_TEMPLATE = "assets/court_3x3_half.json"
PLAY_DEPTH_M = 11.0           # o mesmo --play-depth do main_3x3.py
MOMENT_TOLERANCE_FRAMES = 2


@dataclass
class GameCourt:
    game_id: str
    calibration: Path
    H: np.ndarray
    court: HalfCourtModel


@dataclass
class ModelErrors:
    """Eventos do modelo no jogo: os acertos e os falsos positivos, com a caixa de cada um."""
    tp_boxes: List[Optional[np.ndarray]] = field(default_factory=list)
    false_events: List[FalseEvent] = field(default_factory=list)
    false_boxes: List[Optional[np.ndarray]] = field(default_factory=list)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset-dir", type=Path, default=ShotDatasetLayout().root)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--no-model", action="store_true", help="Pula o item 4 (replay do modelo, o mais lento).")
    parser.add_argument("--margins", type=float, nargs="+", default=[0.5, 1.0],
                        help="Margens da área de jogo em metros (0,5 = main_3x3).")
    parser.add_argument("--tolerance", type=float, default=1.0, help="Segundos para casar evento e rótulo.")
    parser.add_argument("--min-crop-height", type=int, default=64)
    return parser.parse_args()


def _video_key(video: str) -> str:
    """Nome do vídeo sem pasta e sem o prefixo "LPBn_" que o cache às vezes grava."""
    return GAME_PREFIX.sub("", Path(video).name)


def calibrated_games(layout: ShotDatasetLayout) -> List[GameCourt]:
    """Jogos do cache com calibração do mesmo vídeo (pelo nome do arquivo)."""
    by_video: Dict[str, Path] = {}
    for path in sorted(CALIBRATION_DIR.glob("*.json")):
        video = json.loads(path.read_text(encoding="utf-8")).get("video")
        if video:
            by_video.setdefault(_video_key(video), path)
    games = []
    for game_id in layout.game_ids():
        tracks = GameTracks.load(layout.tracks_path(game_id))
        calibration = by_video.get(_video_key(tracks.video_path))
        if calibration is None:
            continue
        template = json.loads(calibration.read_text(encoding="utf-8")).get("court_template", DEFAULT_COURT_TEMPLATE)
        court = HalfCourtModel(template)
        games.append(GameCourt(game_id, calibration, StaticHomographyStep(str(calibration), court).H, court))
    return games


def clip_boxes(tracks: GameTracks, clips: Sequence[Clip]) -> List[Optional[np.ndarray]]:
    return [box_near(tracks, c.track_id, c.center_frame, MOMENT_TOLERANCE_FRAMES) for c in clips]


def inside_flags(boxes: Sequence[Optional[np.ndarray]], game: GameCourt, area: np.ndarray) -> np.ndarray:
    """Dentro da quadra? Sem caixa no instante conta como dentro (o filtro não teria o que tirar)."""
    flags = np.ones(len(boxes), dtype=bool)
    known = [i for i, b in enumerate(boxes) if b is not None]
    if known:
        flags[known] = feet_inside_court(np.array([boxes[i] for i in known]), game.H, area)
    return flags


def model_errors(tracks: GameTracks, clips: Sequence[Clip], args: argparse.Namespace,
                 bundle: ShootingModelBundle) -> ModelErrors:
    """Os mesmos passos do analyze_shooting_errors.py, guardando a caixa de cada evento."""
    replay = replay_game(tracks, create_shooting_state_manager(args.model), min_crop_height_px=args.min_crop_height)
    events = detect_events(tracks, replay, bundle.enter_score, bundle.exit_score,
                           refractory_frames=bundle.refractory_frames)
    tol = int(round(args.tolerance * tracks.fps))
    m = match_events(events, clips, tolerance_frames=tol)
    errors = ModelErrors()
    false = [(e, True) for e in m.confirmed_events] + [(e, False) for e in m.unlabeled_events]
    for event, confirmed in false:
        errors.false_events.append(classify_false_event(tracks, event, clips, tol, confirmed=confirmed))
        errors.false_boxes.append(box_near(tracks, event.track_id, event.frame_id, 0))
    errors.tp_boxes = [box_near(tracks, e.track_id, e.frame_id, 0) for e, _ in m.matched]
    return errors


def pct(part: int, total: int) -> str:
    return f"{part}/{total} ({100 * part / total:.1f}%)" if total else "0/0"


def report_game(game: GameCourt, tracks: GameTracks, clips: Sequence[Clip], errors: Optional[ModelErrors],
                margins: Sequence[float]) -> Dict[float, Counter]:
    is_player = np.isin(tracks.class_ids, list(PLAYER_CLASS_IDS))
    plays = [c for c in clips if c.label in (LABEL_SHOT, LABEL_REBOUND)]
    negatives = [c for c in clips if c.label == LABEL_NO_SHOT]
    play_boxes, negative_boxes = clip_boxes(tracks, plays), clip_boxes(tracks, negatives)
    totals: Dict[float, Counter] = {}
    print(f"\n=== {game.game_id}  ({game.calibration.name})")
    for margin in margins:
        area = game.court.play_area_px(margin_m=margin, depth_m=PLAY_DEPTH_M)
        t = Counter()
        t["det"] = int(is_player.sum())
        t["det_out"] = int((~feet_inside_court(tracks.boxes[is_player], game.H, area)).sum())
        play_in = inside_flags(play_boxes, game, area)
        t["plays"], t["plays_out"] = len(plays), int((~play_in).sum())
        t["neg"], t["neg_out"] = len(negatives), int((~inside_flags(negative_boxes, game, area)).sum())
        print(f"  margem {margin:.1f} m")
        print(f"    detecções de jogador fora     {pct(t['det_out'], t['det'])}")
        print(f"    arremessos/rebotes fora       {pct(t['plays_out'], t['plays'])}"
              + ("".join(f"\n        {c.clip_id} ({c.label})" for c, ok in zip(plays, play_in) if not ok)))
        print(f"    candidatos 'não' fora         {pct(t['neg_out'], t['neg'])}")
        if errors is not None:
            fp_in = inside_flags(errors.false_boxes, game, area)
            tp_in = inside_flags(errors.tp_boxes, game, area)
            t["fp"], t["fp_out"] = len(fp_in), int((~fp_in).sum())
            t["tp"], t["tp_out"] = len(tp_in), int((~tp_in).sum())
            kinds = Counter(e.kind for e, ok in zip(errors.false_events, fp_in) if not ok)
            for kind, n in kinds.items():
                t[f"fp_out:{kind}"] = n
            print(f"    falsos positivos fora         {pct(t['fp_out'], t['fp'])}  {dict(kinds) or ''}")
            print(f"    acertos do modelo fora        {pct(t['tp_out'], t['tp'])}")
        totals[margin] = t
    return totals


def main() -> int:
    args = parse_args()
    layout = ShotDatasetLayout(args.dataset_dir)
    games = calibrated_games(layout)
    if not games:
        print(f"[!] nenhum jogo do cache tem calibração em {CALIBRATION_DIR}.")
        return 1
    bundle = None
    if not args.no_model:
        if not args.model.exists():
            print(f"ERROR: modelo {args.model} não encontrado (use --model ou --no-model).", file=sys.stderr)
            return 1
        bundle = ShootingModelBundle.load(args.model)
    print(f"[*] jogos com calibração: {[g.game_id for g in games]}")
    print(f"[*] modelo: {args.model if bundle else '-'}")

    clips = load_clips(layout.clips_csv)
    totals: Dict[float, Counter] = {m: Counter() for m in args.margins}
    for game in games:
        tracks = GameTracks.load(layout.tracks_path(game.game_id))
        game_clips = [c for c in clips if c.game_id == game.game_id]
        errors = model_errors(tracks, game_clips, args, bundle) if bundle else None
        for margin, counts in report_game(game, tracks, game_clips, errors, args.margins).items():
            totals[margin].update(counts)

    print("\n=== total")
    for margin, t in totals.items():
        line = (f"  margem {margin:.1f} m: detecções fora {pct(t['det_out'], t['det'])} · "
                f"rotulados fora {pct(t['plays_out'], t['plays'])} · 'não' fora {pct(t['neg_out'], t['neg'])}")
        if bundle:
            line += f" · FP fora {pct(t['fp_out'], t['fp'])} · acertos fora {pct(t['tp_out'], t['tp'])}"
        print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
