"""Rotulagem manual dos clipes candidatos (arremesso / não arremesso / rebote).

Mostra cada clipe pendente de clips.csv em loop. O jogador alvo fica
marcado pelos cantos amarelos, com a quadra em volta escurecida, e aparece
ampliado no painel lateral. A linha do tempo embaixo mostra onde o alvo é
detectado. A interface está em scripts/annotation_ui.py.

A pergunta é: ESTE jogador tenta um arremesso neste clipe? Passe, toco e
bandeja abortada são "não". Rebote (o jogador disputa ou pega a bola depois
de um arremesso que ERROU) é "rebote": também é um "não" para o modelo de
arremesso, mas fica separado para medir e contar. Depois de uma CESTA não há
rebote: no 3x3 o outro time recebe a bola embaixo da cesta, e isso é "não". Troca de ID no meio do clipe, ou
jogador cortado/escondido no instante do arremesso, é "incerto". A origem
do candidato e o score da regra ficam escondidos para não influenciar o
rótulo (use --show-score só para depurar).

Arremesso pede o frame do release: o primeiro "a" pausa o vídeo; ajuste
com ← → (ou , .) até a bola sair da mão e aperte "a" de novo (Esc cancela).
Rebote pede o frame da posse do mesmo jeito: o primeiro "e" pausa; ajuste
até o jogador pegar a bola e aperte "e" de novo. Esse frame vira o centro
do clipe: é nele que o treino ancora as janelas positivas e a avaliação
mede o acerto no tempo.

Jogador errado em destaque (ex.: quem pegou o rebote é outro)? Aperte "t" e
clique no jogador certo: ele ganha um clipe próprio (mesma janela,
source=manual), que entra logo depois do atual. O clipe atual continua
valendo para o jogador dele (em geral "não").

Teclas (também na tela e na ajuda, tecla h):
    a  arremesso (2x)     n  não arremesso      e  rebote (2x)      u  incerto
    espaço  reproduz/pausa       ← → , .  frame anterior/seguinte
    - +  velocidade              clique na linha do tempo: vai ao frame
    z  desfaz o último rótulo (repetível) e volta àquele clipe
    t  outro jogador: clique nele para criar um clipe dele (Esc cancela)
    r  recomeça o clipe   b  volta ao clipe anterior       p  pula (mantém o rótulo atual)
    f  foco (escurece a quadra)  o  boxes dos outros jogadores  k  esqueleto
    h  ajuda              q  sai (tudo já está salvo)

Cada rótulo é impresso no terminal com o id do clipe; para corrigir um
depois de fechar a ferramenta, use --clip <id>.

Uso:
    uv run python scripts/annotate_shot_clips.py --annotator maria
    uv run python scripts/annotate_shot_clips.py --annotator maria --game LPB1_Jogo11 --speed 0.5
    uv run python scripts/annotate_shot_clips.py --annotator maria --game LPB1_Jogo1 --label shot   # revisa os arremessos
    uv run python scripts/annotate_shot_clips.py --annotator maria --clip LPB1_Jogo1:107:648        # revisa um clipe
    uv run python scripts/annotate_shot_clips.py --annotator maria --rebound-review                 # separa os rebotes
    uv run python scripts/annotate_shot_clips.py --annotator maria --rebound-audit                  # rebotes fora da regra
    uv run python scripts/annotate_shot_clips.py --annotator maria --width 1280                     # tela menor

--rebound-review revisa os clipes "não" com chance de serem rebote: os que
caem de 0,5 a 4 s depois de um arremesso de outro jogador e os que
receberam um falso positivo do modelo (de --false-events, o relatório do
analyze_shooting_errors.py).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# scripts/ esta fora do PYTHONPATH default — adiciona a raiz do projeto.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np

from annotation_ui import (
    LABEL_STYLES,
    SPEEDS,
    WARN,
    AnnotatorUI,
    ClipTarget,
    GameIndex,
    Session,
    ViewState,
    read_key,
)
from src.actions.shot_dataset import (
    LABEL_NO_SHOT,
    LABEL_PENDING,
    LABEL_REBOUND,
    LABEL_SHOT,
    LABEL_UNSURE,
    MOMENT_LABELS,
    NO_RIM_FRAME,
    SHOT_TYPE_DUNK,
    SHOT_TYPE_FREE_THROW,
    SHOT_TYPE_JUMP_SHOT,
    SHOT_TYPE_LAYUP,
    SHOT_TYPE_NAMES,
    SOURCE_MANUAL,
    VALID_LABELS,
    Clip,
    GameTracks,
    ShotDatasetLayout,
    load_clips,
    rebound_review_queue,
    update_clips,
)
from src.actions.shot_dataset.rebound import suspicious_rebounds
from src.actions.shot_dataset.videos import find_video

KEY_LABELS = {"a": LABEL_SHOT, "n": LABEL_NO_SHOT, "e": LABEL_REBOUND, "u": LABEL_UNSURE}
# Marcando o release, o tipo confirma o arremesso já classificado (o 2º "a" grava sem tipo).
KEY_SHOT_TYPES = {"1": SHOT_TYPE_JUMP_SHOT, "2": SHOT_TYPE_LAYUP, "3": SHOT_TYPE_DUNK, "l": SHOT_TYPE_FREE_THROW}
WINDOW = "Anotacao de arremessos"
IDLE_MS = 30     # pausado: ainda acorda para o mouse e para o aviso sumir


def label_key(key: str, marking: str) -> Tuple[str, Optional[str], str]:
    """Tecla de rótulo -> (novo modo de marcação, rótulo a gravar ou None, tipo do arremesso).

    Arremesso e rebote pedem o instante (MOMENT_LABELS): o primeiro "a"/"e"
    só arma a marcação, e a mesma tecla (ou Enter) grava. Outra tecla de
    instante troca o que está sendo marcado; "n"/"u" gravam direto. Marcando
    o release, 1/2/3/l gravam o arremesso com o tipo; fora disso são ignoradas.
    """
    if key in KEY_SHOT_TYPES:
        if marking == LABEL_SHOT:
            return "", LABEL_SHOT, KEY_SHOT_TYPES[key]
        return marking, None, ""
    if key == "enter":
        return ("", marking, "") if marking else (marking, None, "")
    label = KEY_LABELS.get(key)
    if label is None:
        return marking, None, ""
    if label in MOMENT_LABELS and marking != label:
        return label, None, ""
    return "", label, ""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--annotator", required=True, help="Seu nome (fica registrado em cada rótulo).")
    parser.add_argument("--dataset-dir", type=Path, default=ShotDatasetLayout().root)
    parser.add_argument("--video-dir", type=Path, default=None,
                        help="Procura o vídeo por nome aqui, se o caminho gravado no cache não existir.")
    parser.add_argument("--game", default=None, help="Só clipes deste jogo.")
    parser.add_argument("--relabel", action="store_true", help="Inclui clipes já rotulados.")
    parser.add_argument("--label", choices=(LABEL_SHOT, LABEL_NO_SHOT, LABEL_REBOUND, LABEL_UNSURE), default=None,
                        help="Revisa só os clipes com este rótulo (ex.: shot, para conferir os releases).")
    parser.add_argument("--clip", nargs="+", default=None,
                        help="Revisa só estes clipes (clip_id, ex.: LPB1_Jogo1:107:648).")
    parser.add_argument("--rebound-review", action="store_true",
                        help="Revisa os clipes 'não' que podem ser rebote (ver acima).")
    parser.add_argument("--rebound-audit", action="store_true",
                        help="Revisa os rebotes depois de cesta ou sem arremesso antes (shot_dataset.py "
                             "audit-rebounds). Pula os jogos sem vídeo na máquina; aceita --game.")
    parser.add_argument("--false-events", type=Path, default=Path("outputs/shooting/error_analysis.json"),
                        help="Relatório com os falsos positivos do modelo (usado por --rebound-review).")
    parser.add_argument("--speed", type=float, default=1.0, help="0.5 = câmera lenta (muda com - e +).")
    parser.add_argument("--width", type=int, default=1600, help="Largura da janela em px (ex.: 1280 em tela menor).")
    parser.add_argument("--show-score", action="store_true")
    return parser.parse_args()


def _snapshot(clip: Clip) -> Dict[str, object]:
    """Campos que a anotação altera — o suficiente para desfazer."""
    fields = ("label", "center_frame", "annotator", "labeled_at", "moment_marked",
              "shot_type", "outcome", "rim_frame", "outcome_annotator", "outcome_at")
    return {f: getattr(clip, f) for f in fields}


def read_frames(video_path: Path, start: int, end: int) -> List[Tuple[int, np.ndarray]]:
    cap = cv2.VideoCapture(str(video_path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    frames = []
    for frame_id in range(start, end + 1):
        ok, frame = cap.read()
        if not ok:
            break
        frames.append((frame_id, frame))
    cap.release()
    return frames


def resolve_video(tracks: GameTracks, video_dir: Optional[Path]) -> Path:
    """Vídeo do jogo (ver find_video: aceita o arquivo renomeado ou movido dentro de videos/)."""
    path = find_video(tracks, video_dir)
    if path is None:
        raise FileNotFoundError(f"Vídeo de {tracks.game_id} não encontrado: {tracks.video_path} (use --video-dir)")
    return path


def rebound_audit_queue(layout: ShotDatasetLayout, clips: List[Clip], game: Optional[str],
                        video_dir: Optional[Path]) -> List[Clip]:
    """Rebotes fora da regra (depois de cesta ou sem arremesso antes), só dos jogos com vídeo."""
    queue: List[Clip] = []
    games = [game] if game else sorted({c.game_id for c in clips if c.label == LABEL_REBOUND})
    for game_id in games:
        tracks = GameTracks.load(layout.tracks_path(game_id))
        issues = suspicious_rebounds(clips, game_id, tracks.fps)
        if not issues:
            continue
        if find_video(tracks, video_dir) is None:
            print(f"[!] {game_id}: {len(issues)} rebotes para revisar, mas o vídeo não está na máquina; pulei.")
            continue
        for issue in issues:
            print(f"    {issue.clip.clip_id:<28} {issue.reason}")
        queue.extend(issue.clip for issue in issues)
    return queue


def _load_false_events(path: Path) -> List[Tuple[str, int, int]]:
    """(jogo, track, frame) dos falsos positivos do analyze_shooting_errors.py; vazio sem relatório."""
    if not path.exists():
        print(f"[!] {path} não existe: a fila usa só a janela depois dos arremessos.")
        return []
    report = json.loads(path.read_text(encoding="utf-8"))
    return [(e["game_id"], int(e["track_id"]), int(e["frame_id"])) for e in report.get("false_events", [])]


def _next_speed(speed: float, step: int) -> float:
    i = min(range(len(SPEEDS)), key=lambda j: abs(SPEEDS[j] - speed))
    return SPEEDS[int(np.clip(i + step, 0, len(SPEEDS) - 1))]


def _screen_fit(width: int, height: int) -> Tuple[float, float]:
    """Escala para a janela caber na tela (Windows); fora do Windows, 1."""
    try:
        import ctypes
        user32 = ctypes.windll.user32
        return 0.96 * user32.GetSystemMetrics(0) / width, 0.88 * user32.GetSystemMetrics(1) / height
    except (AttributeError, OSError):
        return 1.0, 1.0


class Window:
    """Janela do OpenCV: tamanho inicial, clique na linha do tempo e fechar no X."""

    def __init__(self, ui: AnnotatorUI):
        self.ui = ui
        self.seek: Optional[int] = None
        self.picking = False                      # modo "outro jogador": clique no vídeo
        self.click: Optional[Tuple[int, int]] = None
        self._sized = False
        self._can_detect_close = True
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO | cv2.WINDOW_GUI_NORMAL)
        cv2.setMouseCallback(WINDOW, self._on_mouse)

    def _on_mouse(self, event, x, y, flags, _param) -> None:
        if self.picking and event == cv2.EVENT_LBUTTONDOWN and self.ui.timeline_index(x, y) is None:
            self.click = (x, y)
            return
        dragging = event == cv2.EVENT_MOUSEMOVE and flags & cv2.EVENT_FLAG_LBUTTON
        if event == cv2.EVENT_LBUTTONDOWN or dragging:
            i = self.ui.timeline_index(x, y)
            if i is not None:
                self.seek = i

    def show(self, image: np.ndarray) -> None:
        cv2.imshow(WINDOW, image)
        if not self._sized:
            scale = min(1.0, *_screen_fit(image.shape[1], image.shape[0]))
            cv2.resizeWindow(WINDOW, int(image.shape[1] * scale), int(image.shape[0] * scale))
            # Alguns backends (ex.: macOS) não informam a visibilidade: aí não dá para detectar o X.
            self._can_detect_close = cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) >= 1
            self._sized = True

    @property
    def closed(self) -> bool:
        return self._can_detect_close and cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1


def main() -> int:
    args = parse_args()
    layout = ShotDatasetLayout(args.dataset_dir)
    clips = load_clips(layout.clips_csv)
    if args.clip:
        unknown = set(args.clip) - {c.clip_id for c in clips}
        if unknown:
            print(f"ERROR: clipes não encontrados: {sorted(unknown)}", file=sys.stderr)
            # Sugere os clipes do mesmo jogador: o id muda quando o release é
            # remarcado, e é fácil perder um dígito ao copiar.
            for clip_id in sorted(unknown):
                prefix = clip_id.rsplit(":", 1)[0] + ":"
                similar = [c.clip_id for c in clips if c.clip_id.startswith(prefix)]
                if similar:
                    print(f"       {clip_id}: quis dizer {' ou '.join(similar)}?", file=sys.stderr)
            return 1
        queue = [c for c in clips if c.clip_id in args.clip]
    elif args.rebound_audit:
        queue = rebound_audit_queue(layout, clips, args.game, args.video_dir)
    elif args.rebound_review:
        queue = rebound_review_queue(clips, _load_false_events(args.false_events))
        if args.game:
            queue = [c for c in queue if c.game_id == args.game]
    else:
        wanted = {args.label} if args.label else ({LABEL_PENDING} if not args.relabel else VALID_LABELS)
        queue = [
            c for c in clips
            if c.label in wanted and (args.game is None or c.game_id == args.game)
        ]
    if not queue:
        print("[*] Nada para anotar.")
        return 0
    print(f"[*] {len(queue)} clipes para anotar ({args.annotator})")

    ui = AnnotatorUI(width=args.width)
    window = Window(ui)
    session = Session()
    games: Dict[str, Tuple[GameIndex, Path]] = {}
    history: List[Tuple[int, Clip, Dict[str, object]]] = []  # (posição, clipe, estado anterior)
    speed = _next_speed(args.speed, 0)

    def last_text() -> str:
        if not history:
            return ""
        clip = history[-1][1]
        style = LABEL_STYLES.get(clip.label)
        return f"{clip.clip_id} → {style.name if style else 'pendente'}"

    def undo() -> int:
        """Restaura o último clipe rotulado e devolve a posição dele na fila."""
        undo_pos, undo_clip, before = history.pop()
        if session.counts[undo_clip.label] > 0:
            session.counts[undo_clip.label] -= 1
        for field, value in before.items():
            setattr(undo_clip, field, value)
        update_clips(layout.clips_csv, [undo_clip])
        print(f"    desfeito: {undo_clip.clip_id} volta a '{undo_clip.label or 'pendente'}'")
        ui.toast("Rótulo desfeito", (255, 159, 26))
        return undo_pos

    def add_player_clip(clip: Clip, track_id: int, frame_id: int, pos: int) -> None:
        """Clipe do outro jogador na mesma janela, logo depois do atual na fila."""
        new = Clip(game_id=clip.game_id, track_id=track_id, center_frame=frame_id,
                   start_frame=clip.start_frame, end_frame=clip.end_frame, source=SOURCE_MANUAL)
        # Um clipe do mesmo jogador cobrindo este lance (ex.: o da regra) já vale:
        # outro criaria o mesmo arremesso duas vezes no gabarito.
        if any(c.game_id == new.game_id and c.track_id == track_id
               and c.start_frame <= new.end_frame and new.start_frame <= c.end_frame for c in clips):
            ui.toast(f"O jogador #{track_id} já tem um clipe neste lance", WARN)
            print(f"    jogador #{track_id} já tem clipe neste lance; nada criado")
            return
        clips.append(new)
        queue.insert(pos + 1, new)
        update_clips(layout.clips_csv, [new])
        ui.toast(f"Clipe do jogador #{track_id} criado: vem logo depois deste", LABEL_STYLES[LABEL_REBOUND].color)
        print(f"    + {new.clip_id} (manual, depois de {clip.clip_id})")

    pos = 0
    state: Optional[ViewState] = None
    while pos >= 0:
        if pos >= len(queue):
            end_state = state or ViewState(0, len(queue), queue[-1], 0, False, speed, "", "", session)
            end_state.last = last_text()
            window.show(ui.end_screen(len(queue), end_state))
            key = read_key(IDLE_MS)
            if window.closed or key == "q":
                break
            if key == "z" and history:
                pos = undo()
            elif key == "b":
                pos = len(queue) - 1
            continue

        clip = queue[pos]
        if clip.game_id not in games:
            tracks = GameTracks.load(layout.tracks_path(clip.game_id))
            games[clip.game_id] = (GameIndex(tracks), resolve_video(tracks, args.video_dir))
        game, video = games[clip.game_id]
        frames = read_frames(video, clip.start_frame, clip.end_frame)
        if not frames:
            print(f"[!] sem frames para {clip.clip_id}; pulando")
            pos += 1
            continue
        target = ClipTarget(game, clip, [f for f, _ in frames], frames[0][1].shape[:2])

        state = ViewState(pos=pos, total=len(queue), clip=clip, index=0, playing=True, speed=speed,
                          marking="", last=last_text(), session=session, show_score=args.show_score)
        window.picking, window.click = False, None
        action = None
        dirty = True
        last_render = 0.0
        while action is None:
            t0 = time.monotonic()
            # Pausado, redesenha só quando algo muda (e 1x/s, para o relógio da sessão).
            if dirty or state.playing or ui.toast_active or ui.toast_expired() or t0 - last_render > 1:
                window.show(ui.render(frames[state.index][1], target, state))
                last_render = t0
            frame_ms = 1000 / (game.tracks.fps * state.speed)
            busy_ms = (time.monotonic() - t0) * 1000
            wait = max(1, int(frame_ms - busy_ms)) if state.playing and not ui.show_help else IDLE_MS
            key = read_key(wait)
            dirty = bool(key)
            if window.closed:
                action = "quit"
                break

            if window.seek is not None:
                state.index, window.seek = window.seek, None
                state.playing, dirty = False, True

            if window.click is not None:
                point, window.click = ui.video_point(*window.click, frames[0][1].shape), None
                track_id = None if point is None else target.track_at(state.index, *point)
                if track_id is None:
                    ui.toast("Clique dentro de um box laranja", WARN)
                else:
                    add_player_clip(clip, track_id, target.frame_ids[state.index], pos)
                    state.total = len(queue)
                    state.picking = window.picking = False
                dirty = True

            if ui.show_help:
                if key in ("h", "esc"):
                    ui.show_help = False
                elif key == "q":
                    action = "quit"
                continue

            if state.picking:
                if key in ("esc", "t"):
                    state.picking = window.picking = False
                elif key in ("left", "right"):
                    step = -1 if key == "left" else 1
                    state.index = int(np.clip(state.index + step, 0, len(frames) - 1))
                elif key == "q":
                    action = "quit"
                continue

            if key == "t" and not state.marking:
                state.playing, state.picking = False, True
                window.picking = True
            elif key in KEY_LABELS or key in KEY_SHOT_TYPES or (key == "enter" and state.marking):
                state.marking, label, shot_type = label_key(key, state.marking)
                if label is None:
                    state.playing = False
                    continue
                history.append((pos, clip, _snapshot(clip)))
                if label != LABEL_SHOT:
                    clip.clear_outcome()   # deixou de ser arremesso: resultado e tipo não valem mais
                elif shot_type:
                    clip.shot_type = shot_type
                clip.moment_marked = label in MOMENT_LABELS
                if clip.moment_marked:
                    clip.center_frame = target.frame_ids[state.index]
                else:
                    # resultado e tipo só existem em arremesso: deixou de ser, apaga
                    clip.outcome, clip.shot_type, clip.rim_frame = "", "", NO_RIM_FRAME
                    clip.outcome_annotator = clip.outcome_at = ""
                clip.label = label
                clip.annotator = args.annotator
                clip.labeled_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
                update_clips(layout.clips_csv, [clip])
                session.counts[label] += 1
                style = LABEL_STYLES[label]
                kind = f" ({SHOT_TYPE_NAMES[shot_type]})" if shot_type else ""
                ui.toast(f"Salvo: {style.name}{kind}", style.color)
                print(f"[{pos + 1}/{len(queue)}] {clip.clip_id} -> {clip.label}{kind}")
                action = "next"
            elif key == "esc" and state.marking:
                state.marking = ""
            elif key == "z" and history:
                pos = undo()
                action = "goto"
            elif key == "q":
                action = "quit"
            elif key == "b":
                action = "back"
            elif key == "p" and not state.marking:
                action = "next"
            elif key == "space" and not state.marking:
                state.playing = not state.playing
            elif key == "r":
                state.index = 0
            elif key in ("left", "right"):
                state.playing = False
                step = -1 if key == "left" else 1
                state.index = int(np.clip(state.index + step, 0, len(frames) - 1))
            elif key in ("-", "+"):
                speed = state.speed = _next_speed(state.speed, -1 if key == "-" else 1)
            elif key == "f":
                ui.focus = not ui.focus
            elif key == "o":
                ui.others = not ui.others
            elif key == "k":
                ui.skeleton = not ui.skeleton
            elif key == "h":
                ui.show_help, state.playing = True, False
            elif state.playing and not key:
                state.index = (state.index + 1) % len(frames)

        if action == "quit":
            break
        if action == "back":
            pos = max(pos - 1, 0)
        elif action == "next":
            pos += 1

    cv2.destroyAllWindows()
    done = sum(c.label != LABEL_PENDING for c in clips)
    print(f"[*] {done}/{len(clips)} clipes rotulados em {layout.clips_csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
