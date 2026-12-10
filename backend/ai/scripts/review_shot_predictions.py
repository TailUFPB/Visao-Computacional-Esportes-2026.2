"""Mostra cada trecho em que o modelo disse "arremesso", com o gabarito na tela.

Pontua os jogos com o modelo (pelo cache de janelas, como o
eval_shooting_events.py), acha os disparos no limiar do próprio modelo e
casa cada um com os rótulos do clips.csv:

    ACERTOU     casou com um arremesso rotulado (mostra tipo e resultado)
    ERROU       o rótulo diz que não é arremesso, é rebote, é uma previsão
                repetida, ou é o alvo errado: o disparo caiu no jogador
                colado em quem arremessou (em geral o defensor que subiu junto)
    SEM RÓTULO  ninguém anotou esse trecho: pode ser arremesso
    INCERTO     caiu num clipe "incerto"

Um disparo sem rótulo colado no arremesso rotulado de outro jogador conta
como ERROU (alvo errado): o lance tem um arremessador só. Por isso os totais
podem ter mais erros e menos "sem rótulo" que os do eval_shooting_events.py.

Sem --annotator, só mostra. Com --annotator, as teclas da anotação
corrigem o gabarito no clips.csv do --dataset-dir (o padrão, data/shooting;
uma cópia de checkpoint é recusada):

    a  arremesso (2x: pausa, ajuste o release, a/1/2/3/L de novo)
    n  não arremesso      e  rebote (2x: marque a posse)      u  incerto
    z  desfaz a última correção (repetível)       Esc  cancela a marcação

O clipe corrigido é o lance que explica a previsão. Sem nenhum, um clipe
novo de ±1 s em volta do disparo é criado (source=review). Rebote de outro
jogador: corrija este como "não" e use annotate_shot_clips.py --clip.

Teclas de navegação:
    espaço  reproduz/pausa     ← → , .  frame anterior/seguinte    - +  velocidade
    p / Enter  próxima previsão     b  anterior     r  recomeça o trecho
    f  foco    o  outros jogadores    k  esqueleto    q  sai

Uso:
    uv run python scripts/review_shot_predictions.py \\
        --dataset-dir data/checkpoint_2026-11-18/atual --model models/checkpoint_2026-11-18/shot_atual.joblib
    ... --status erro sem_rotulo         # só os erros e os sem rótulo
    ... --games LPB1_Jogo12 --no-window  # só a tabela e o CSV
    uv run python scripts/review_shot_predictions.py --model models/checkpoint_2026-11-18/shot_atual.joblib \\
        --games LPB1_Jogo11 --annotator carlos   # corrige o gabarito no data/shooting
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

# scripts/ esta fora do PYTHONPATH default — adiciona a raiz do projeto.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.core.console import silence_library_noise

silence_library_noise()

import cv2
import numpy as np

from annotate_shot_clips import IDLE_MS, KEY_LABELS, KEY_SHOT_TYPES, Window, _next_speed, label_key, read_frames
from annotation_ui import (
    LABEL_STYLES,
    MUTED,
    RELEASE,
    RGB,
    WARN,
    AnnotatorUI,
    ClipTarget,
    GameIndex,
    Session,
    ViewState,
    read_key,
)
from src.actions.learned_shooting_classifier import (
    DEFAULT_SHOOTING_MODEL_PATH,
    LearnedShootingClassifier,
    ShootingModelBundle,
)
from src.actions.shot_dataset import (
    LABEL_PENDING,
    LABEL_SHOT,
    OUTCOME_MAKE,
    OUTCOME_MISS,
    OUTCOME_UNSURE,
    SHOT_TYPE_NAMES,
    Clip,
    GameSplit,
    GameTracks,
    ShotDatasetLayout,
    detect_events,
    load_clips,
    update_clips,
)
from src.actions.shot_dataset.review import (
    STATUS_HIT,
    STATUS_MISS,
    STATUS_UNLABELED,
    STATUS_UNSURE,
    STATUSES,
    WRONG_TARGET,
    CorrectionRefused,
    PredictionReview,
    apply_label,
    correction_target,
    restore,
    review_predictions,
    snapshot,
)
from src.actions.shot_dataset.sweep import remove_clip
from src.actions.shot_dataset.videos import find_video
from src.actions.shot_dataset.window_cache import load_or_build_game_windows, score_shots
from src.core.console import step
from train_shooting_model import prebuild_windows

BEFORE_S = 1.5    # o trecho começa 1,5 s antes do disparo
AFTER_S = 1.0     # e termina 1 s depois
DEFAULT_CSV = Path("outputs/checkpoint_2026-11-18/review_shot_atual.csv")

STATUS_STYLE: Dict[str, Tuple[str, RGB]] = {
    STATUS_HIT: ("ACERTOU · é arremesso de verdade", (80, 200, 120)),
    STATUS_MISS: ("ERROU · não é arremesso", (235, 80, 80)),
    STATUS_UNLABELED: ("SEM RÓTULO · ninguém anotou este trecho", (255, 180, 40)),
    STATUS_UNSURE: ("INCERTO · o anotador marcou como incerto", MUTED),
}
WRONG_TARGET_STYLE: Tuple[str, RGB] = ("ERROU · alvo errado: o arremesso é de outro jogador", (255, 120, 60))
OUTCOME_NAMES = {OUTCOME_MAKE: "cesta", OUTCOME_MISS: "errou o arremesso", OUTCOME_UNSURE: "resultado incerto"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset-dir", type=Path, default=ShotDatasetLayout().root)
    parser.add_argument("--model", type=Path, default=Path(DEFAULT_SHOOTING_MODEL_PATH))
    parser.add_argument("--split", choices=("val", "train", "test"), default="val")
    parser.add_argument("--games", nargs="+", default=None, help="Só estes jogos do split.")
    parser.add_argument("--status", nargs="+", choices=STATUSES, default=list(STATUSES),
                        help="Mostra só estes status (padrão: todos).")
    parser.add_argument("--tolerance", type=float, default=1.0, help="Segundos.")
    parser.add_argument("--min-crop-height", type=int, default=64)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--video-dir", type=Path, default=None,
                        help="Procura o vídeo por nome aqui, se o caminho gravado no cache não existir.")
    parser.add_argument("--speed", type=float, default=0.75)
    parser.add_argument("--width", type=int, default=1600)
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV, help="Lista das previsões com o status.")
    parser.add_argument("--no-window", action="store_true", help="Só imprime a tabela e grava o CSV.")
    parser.add_argument("--annotator", default=None,
                        help="Seu nome: liga as teclas de correção, que gravam no clips.csv do --dataset-dir.")
    return parser.parse_args()


def score_games(layout: ShotDatasetLayout, games: Sequence[str], bundle: ShootingModelBundle,
                clips: List[Clip], args: argparse.Namespace) -> List[Tuple[GameTracks, PredictionReview]]:
    prebuild_windows(layout, games, bundle.window_size, args.min_crop_height, args.workers)
    found = []
    with step("Pontuando os jogos com o modelo", spinner=False):
        for game_id in games:
            tracks = GameTracks.load(layout.tracks_path(game_id))
            windows = load_or_build_game_windows(layout, game_id, bundle.window_size, args.min_crop_height)
            events = detect_events(tracks, score_shots(windows, bundle.model), bundle.enter_score,
                                   bundle.exit_score, refractory_frames=bundle.refractory_frames)
            tol = int(round(args.tolerance * tracks.fps))
            found += [(tracks, r) for r in review_predictions(tracks, events, clips, tol)]
    return found


def describe(review: PredictionReview) -> Tuple[str, str, RGB]:
    """Faixa do topo: título, detalhes e cor do status."""
    title, color = STATUS_STYLE[review.status]
    if review.reason in WRONG_TARGET:
        title, color = WRONG_TARGET_STYLE
    clip = review.clip
    parts = []
    if review.status == STATUS_HIT and clip is not None:
        parts.append(f"tipo: {SHOT_TYPE_NAMES.get(clip.shot_type, 'sem tipo')}")
        if clip.outcome:
            parts.append(OUTCOME_NAMES.get(clip.outcome, clip.outcome))
    elif review.status == STATUS_MISS:
        parts.append(review.reason_text)
    parts.append(f"score {review.event.score:.2f}")
    if clip is not None:
        parts.append(f"lance {clip.clip_id}")
    if review.other is not None:
        parts.append(f"arremesso certo {review.other.clip_id}")
    return title, "   ·   ".join(parts), color


def display_clip(tracks: GameTracks, review: PredictionReview, labeled: Optional[Clip]) -> Clip:
    """Clipe só para exibir: centrado no disparo, com o rótulo do lance (casado ou corrigido)."""
    e, fps = review.event, tracks.fps
    clip = Clip(e.game_id, e.track_id, e.frame_id, max(0, e.frame_id - int(BEFORE_S * fps)),
                e.frame_id + int(AFTER_S * fps), source="review", rule_score=round(e.score, 4))
    if labeled is not None:
        clip.label = labeled.label
        if labeled.label == LABEL_SHOT:
            clip.shot_type, clip.outcome = labeled.shot_type, labeled.outcome
    return clip


def print_table(found: List[Tuple[GameTracks, PredictionReview]]) -> None:
    print(f"\n    {'jogo':<14} {'track':>5} {'frame':>6} {'tempo':>8}  {'score':>5}  {'status':<10} detalhe")
    for tracks, r in found:
        tenths = int(round(r.event.frame_id / tracks.fps * 10))
        minutes, rest = divmod(tenths, 600)
        detail = describe(r)[1].rsplit("   ·   score", 1)[0] if r.status != STATUS_UNLABELED else ""
        print(f"    {r.event.game_id:<14} {r.event.track_id:>5} {r.event.frame_id:>6} "
              f"{minutes:>4}:{rest / 10:04.1f}  {r.event.score:.2f}  {r.status:<10} {detail}")
    counts = Counter(r.status for _, r in found)
    print("\n[*] " + "   ".join(f"{s}: {counts.get(s, 0)}" for s in STATUSES) + f"   (total {len(found)})")


def write_csv(path: Path, found: List[Tuple[GameTracks, PredictionReview]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["game_id", "track_id", "frame_id", "tempo_s", "score", "status", "motivo",
                         "clip_id", "rotulo", "tipo", "resultado"])
        for tracks, r in found:
            c = r.clip
            writer.writerow([r.event.game_id, r.event.track_id, r.event.frame_id,
                             round(r.event.frame_id / tracks.fps, 2), round(r.event.score, 4), r.status,
                             r.reason, c.clip_id if c else "", c.label if c else "",
                             c.shot_type if c else "", c.outcome if c else ""])
    print(f"[*] lista: {path}")


@dataclass
class Edit:
    """Uma correção gravada: o bastante para desfazer."""
    pos: int
    clip: Clip
    before: Optional[Dict[str, object]]   # None = o clipe foi criado na correção


class Reviewer:
    """Fila de previsões na tela; com --annotator, corrige o gabarito no clips.csv."""

    def __init__(self, found: List[Tuple[GameTracks, PredictionReview]], videos: Dict[str, Path],
                 clips: List[Clip], layout: ShotDatasetLayout, args: argparse.Namespace):
        self.found, self.videos, self.clips, self.layout = found, videos, clips, layout
        self.annotator: str = args.annotator or ""
        self.tolerance_s = args.tolerance
        self.ui = AnnotatorUI(width=args.width)
        self.window = Window(self.ui)
        self.session = Session()
        self.speed = _next_speed(args.speed, 0)
        self.games: Dict[str, GameIndex] = {}
        self.targets: Dict[int, Clip] = {}       # posição -> clipe corrigido (inclusive os criados)
        self.history: List[Edit] = []

    def run(self) -> None:
        pos = 0
        while 0 <= pos < len(self.found):
            action = self.show(pos)
            if action == "quit":
                break
            if isinstance(action, int):
                pos = action
            else:
                pos = max(0, pos - 1) if action == "back" else pos + 1
        cv2.destroyAllWindows()
        if self.history:
            print(f"[*] {len(self.history)} correções gravadas em {self.layout.clips_csv}")

    def banner(self, pos: int) -> Tuple[str, str, RGB]:
        review = self.found[pos][1]
        corrected = self.targets.get(pos)
        if corrected is None:
            title, sub, color = describe(review)
        else:
            style = LABEL_STYLES[corrected.label]
            kind = f" ({SHOT_TYPE_NAMES[corrected.shot_type]})" if corrected.shot_type else ""
            title, sub, color = f"CORRIGIDO → {style.name}{kind}", f"lance {corrected.clip_id}", style.color
        keys = ("A arremesso · N não · E rebote · U incerto · P próxima · Z desfaz" if self.annotator
                else "P próxima · B anterior (use --annotator para corrigir)")
        return title, f"{sub}   ·   {keys}", color

    def show(self, pos: int) -> Union[str, int]:
        tracks, review = self.found[pos]
        if tracks.game_id not in self.games:
            self.games[tracks.game_id] = GameIndex(tracks)
        clip = display_clip(tracks, review, self.targets.get(pos) or review.clip)
        frames = read_frames(self.videos[tracks.game_id], clip.start_frame, clip.end_frame)
        if not frames:
            print(f"[!] sem frames para {clip.clip_id}; pulando")
            return "next"
        target = ClipTarget(self.games[tracks.game_id], clip, [f for f, _ in frames], frames[0][1].shape[:2])
        state = ViewState(pos=pos, total=len(self.found), clip=clip, index=0, playing=True, speed=self.speed,
                          marking="", last="", session=self.session, banner=self.banner(pos))
        try:
            return self.loop(pos, frames, target, state, tracks.fps)
        finally:
            self.speed = state.speed

    def loop(self, pos: int, frames, target: ClipTarget, state: ViewState, fps: float) -> Union[str, int]:
        """Toca um trecho até o usuário pedir outro: "next", "back", "quit" ou uma posição (desfazer)."""
        ui, window = self.ui, self.window
        dirty, last_render = True, 0.0
        while True:
            t0 = time.monotonic()
            if dirty or state.playing or ui.toast_active or ui.toast_expired() or t0 - last_render > 1:
                window.show(ui.render(frames[state.index][1], target, state))
                last_render = t0
            busy_ms = (time.monotonic() - t0) * 1000
            wait = max(1, int(1000 / (fps * state.speed) - busy_ms)) if state.playing else IDLE_MS
            key = read_key(wait)
            dirty = bool(key)
            if window.closed or key == "q":
                return "quit"
            if window.seek is not None:
                state.index, window.seek = window.seek, None
                state.playing, dirty = False, True
            action = self.handle_key(pos, key, frames, target, state)
            if action is not None:
                return action

    def handle_key(self, pos: int, key: str, frames, target: ClipTarget,
                   state: ViewState) -> Optional[Union[str, int]]:
        """Aplica uma tecla; devolve a ação que encerra o trecho, ou None para continuar."""
        ui = self.ui
        if key in KEY_LABELS or key in KEY_SHOT_TYPES or (key == "enter" and state.marking):
            return "next" if self.label(pos, key, target.frame_ids[state.index], state) else None
        if key == "esc" and state.marking:
            state.marking = ""
        elif key == "z":
            return self.undo()
        elif key in ("p", "enter"):
            return "next"
        elif key == "b":
            return "back"
        elif key == "space":
            state.playing = not state.playing
        elif key == "r":
            state.index = 0
        elif key in ("left", "right"):
            state.playing = False
            state.index = int(np.clip(state.index + (-1 if key == "left" else 1), 0, len(frames) - 1))
        elif key in ("-", "+"):
            state.speed = _next_speed(state.speed, -1 if key == "-" else 1)
        elif key == "f":
            ui.focus = not ui.focus
        elif key == "o":
            ui.others = not ui.others
        elif key == "k":
            ui.skeleton = not ui.skeleton
        elif state.playing and not key:
            state.index = (state.index + 1) % len(frames)
        return None

    def label(self, pos: int, key: str, frame_id: int, state: ViewState) -> bool:
        """Trata uma tecla de rótulo; True quando a correção foi gravada."""
        if not self.annotator:
            self.ui.toast("Só visualização: rode com --annotator <nome> para corrigir", WARN)
            return False
        state.marking, label, shot_type = label_key(key, state.marking)
        if label is None:
            state.playing = False   # armou a marcação do instante (arremesso/rebote)
            return False
        tracks, review = self.found[pos]
        tol = int(round(self.tolerance_s * tracks.fps))
        try:
            if pos in self.targets:
                clip, created = self.targets[pos], False
            else:
                clip, created = correction_target(review, self.clips, tol, tracks.fps)
            before = None if created else snapshot(clip)
            apply_label(clip, label, shot_type, frame_id, self.annotator)   # valida antes de mudar o clipe
        except CorrectionRefused as err:
            self.ui.toast(str(err), WARN, seconds=3)
            return False
        if created:
            self.clips.append(clip)
        update_clips(self.layout.clips_csv, [clip])
        self.targets[pos] = clip
        self.history.append(Edit(pos, clip, before))
        style = LABEL_STYLES[label]
        kind = f" ({SHOT_TYPE_NAMES[shot_type]})" if shot_type else ""
        self.ui.toast(f"Corrigido: {style.name}{kind}", style.color)
        print(f"[{pos + 1}/{len(self.found)}] {clip.clip_id} -> {label}{kind}{' (clipe novo)' if created else ''}")
        return True

    def undo(self) -> Optional[int]:
        """Desfaz a última correção e devolve a posição dela na fila."""
        if not self.history:
            self.ui.toast("Nada para desfazer", WARN)
            return None
        edit = self.history.pop()
        if edit.before is None:
            self.clips.remove(edit.clip)
            remove_clip(self.layout.clips_csv, edit.clip)
        else:
            restore(edit.clip, edit.before)
            update_clips(self.layout.clips_csv, [edit.clip])
        if not any(e.pos == edit.pos for e in self.history):
            self.targets.pop(edit.pos, None)
        print(f"    desfeito: {edit.clip.clip_id}")
        self.ui.toast("Correção desfeita", RELEASE)
        return edit.pos


def locate_videos(found: List[Tuple[GameTracks, PredictionReview]], video_dir: Optional[Path]) -> Dict[str, Path]:
    """Vídeo de cada jogo da fila; avisa os que não estão na máquina (ficam de fora)."""
    videos: Dict[str, Path] = {}
    seen = set()
    for tracks, _ in found:
        if tracks.game_id in seen:
            continue
        seen.add(tracks.game_id)
        path = find_video(tracks, video_dir)
        if path is None:
            print(f"[!] vídeo de {tracks.game_id} não encontrado ({tracks.video_path}); "
                  "o jogo fica de fora (use --video-dir)")
        else:
            print(f"[*] {tracks.game_id}: {path}")
            videos[tracks.game_id] = path
    return videos


def main() -> int:
    args = parse_args()
    layout = ShotDatasetLayout(args.dataset_dir)
    if args.annotator and "checkpoint" in str(args.dataset_dir).lower():
        print(f"ERROR: {args.dataset_dir} é uma cópia congelada para comparar modelos; as correções vão "
              "para o dataset vivo. Tire o --dataset-dir (padrão data/shooting).", file=sys.stderr)
        return 1
    games = GameSplit.load(layout.splits_json).games(args.split)
    if args.games:
        outside = set(args.games) - set(games)
        if outside:
            print(f"ERROR: jogos fora do split {args.split}: {sorted(outside)}", file=sys.stderr)
            return 1
        games = sorted(args.games)
    if not args.model.exists():
        print(f"ERROR: modelo {args.model} não encontrado.", file=sys.stderr)
        return 1
    bundle = ShootingModelBundle.load(args.model)
    LearnedShootingClassifier.from_bundle(bundle)       # recusa features que não batem com as atuais
    clips = load_clips(layout.clips_csv)
    pending = sum(c.label == LABEL_PENDING for c in clips if c.game_id in games)
    if pending:
        print(f"[!] {pending} clipes pendentes nos jogos revisados: eles contam como sem rótulo.")
    print(f"[*] modelo {args.model} (enter {bundle.enter_score}, exit {bundle.exit_score:.3f}); "
          f"jogos ({args.split}): {games}")

    found = score_games(layout, games, bundle, clips, args)
    print_table(found)
    write_csv(args.csv, found)

    if args.no_window:
        return 0
    shown = [(t, r) for t, r in found if r.status in args.status]
    videos = locate_videos(shown, args.video_dir)
    shown = [(t, r) for t, r in shown if t.game_id in videos]
    if not shown:
        print("[*] Nenhuma previsão para mostrar (status escolhido ou vídeos ausentes).")
        return 0
    print(f"[*] mostrando {len(shown)} previsões ({', '.join(args.status)}); q sai")
    Reviewer(shown, videos, clips, layout, args).run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
