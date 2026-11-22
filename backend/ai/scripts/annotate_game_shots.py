"""Varredura do jogo inteiro: marque cada arremesso e rebote enquanto assiste.

Os clipes candidatos só cobrem o que a regra, o detector ou as amostras
aleatórias acharam; um arremesso que nenhuma fonte pegou nunca aparece em
annotate_shot_clips.py. Aqui você assiste ao vídeo todo e marca cada lance:

    a   arremesso: pausa; ajuste com ← → até a bola sair da mão, clique no
        arremessador e confirme o tipo com 1 (arremesso), 2 (bandeja),
        3 (enterrada) ou l (lance livre); "a" de novo grava sem tipo
    e   rebote: pausa; ajuste até o jogador pegar a bola, clique nele e
        aperte "e" de novo (ou Enter). Só depois de arremesso que ERROU:
        depois de uma cesta, o outro time pega a bola embaixo da cesta para
        sair jogando (3x3), e isso não é rebote
    Esc cancela a marcação

Cada marcação vira um clipe em clips.csv (ver src/actions/shot_dataset/sweep.py):
se um candidato do mesmo jogador já cobre o lance, ele é rotulado (ou
corrigido); se não, nasce um clipe source=manual. Os lances já rotulados
aparecem na linha do tempo (verde = arremesso, azul = rebote) e no vídeo,
para não marcar duas vezes. O acerto/erro continua no
annotate_shot_outcomes.py --outcome.

Outras teclas:
    espaço  reproduz/pausa        ← → , .  frame a frame       j k  −5 s / +5 s
    - +     velocidade            clique na linha do tempo: vai ao ponto
    z       desfaz a última marcação (repetível)
    h       ajuda                 q  sai (tudo já está salvo)

O ponto em que você parou fica em data/shooting/sweeps.json; a próxima
sessão do mesmo jogo recomeça dali (--start-s muda isso).

Uso:
    uv run python scripts/annotate_game_shots.py --annotator carlos --game LPB1_Jogo2 --video-dir videos/lpb_corte/limpas/LPB1
    uv run python scripts/annotate_game_shots.py --annotator carlos --game LPB1_Jogo2 --start-s 0
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import Counter, OrderedDict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np

from annotate_shot_clips import KEY_SHOT_TYPES, _next_speed, _screen_fit, resolve_video
from annotation_ui import (
    BG, BORDER, LABEL_STYLES, MUTED, PANEL, RELEASE, TARGET, TEXT, TYPE_KEYS_TEXT, WARN,
    GameIndex, TextPainter, _bgr, _rect, box_at, read_key,
)
from src.actions.shot_dataset import (
    LABEL_REBOUND, LABEL_SHOT, SHOT_TYPE_NAMES, GameTracks, ShotDatasetLayout, load_clips, update_clips,
)
from src.actions.shot_dataset.sweep import (
    STATUS_CORRECTED, STATUS_CREATED, SweepMark, SweepProgress, apply_sweep_mark, load_sweeps, remove_clip,
    save_sweep, undo_sweep_mark,
)
from src.detectors.players.classes import PLAYER_CLASS_IDS

WINDOW = "Varredura do jogo"
IDLE_MS = 30
JUMP_S = 5.0
CACHE_FRAMES = 90            # frames decodificados guardados para voltar sem reabrir o vídeo
NEAR_LABEL_S = 0.5           # lance já rotulado aparece no vídeo até 0,5 s do instante marcado
TOPBAR, BOTTOM = 64, 86
MARK_KEYS = {"a": LABEL_SHOT, "e": LABEL_REBOUND}
MOMENT_TEXT = {LABEL_SHOT: ("O RELEASE", "a bola sai da mão"), LABEL_REBOUND: ("A POSSE", "o jogador pega a bola")}


class VideoReader:
    """Leitura sequencial com um cache curto, para andar frame a frame nos dois sentidos."""

    def __init__(self, path: Path):
        self.cap = cv2.VideoCapture(str(path))
        if not self.cap.isOpened():
            raise FileNotFoundError(f"Não abriu o vídeo: {path}")
        self.n_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self._next = 0                                     # próximo frame que o cap devolve
        self._cache: "OrderedDict[int, np.ndarray]" = OrderedDict()

    def get(self, index: int) -> Optional[np.ndarray]:
        index = int(np.clip(index, 0, max(0, self.n_frames - 1)))
        if index in self._cache:
            return self._cache[index]
        if index != self._next:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, index)
            self._next = index
        ok, frame = self.cap.read()
        if not ok:
            return None
        self._next = index + 1
        self._cache[index] = frame
        while len(self._cache) > CACHE_FRAMES:
            self._cache.popitem(last=False)
        return frame

    def release(self) -> None:
        self.cap.release()


@dataclass
class SweepState:
    index: int
    playing: bool = True
    speed: float = 1.0
    marking: str = ""                 # rótulo cujo instante está sendo marcado ("" = nenhum)
    selected: Optional[int] = None    # track_id clicado durante a marcação
    show_help: bool = False
    counts: Counter = field(default_factory=Counter)
    toast: str = ""
    toast_color: Tuple[int, int, int] = TEXT
    toast_until: float = 0.0

    def notify(self, text: str, color: Tuple[int, int, int] = TEXT, seconds: float = 1.6) -> None:
        self.toast, self.toast_color, self.toast_until = text, color, time.monotonic() + seconds


class SweepUI:
    """Vídeo com os boxes dos jogadores, barra de estado em cima e linha do tempo embaixo."""

    def __init__(self, width: int, frame_shape: Tuple[int, int], n_frames: int, fps: float):
        h, w = frame_shape
        self.width = width
        self.scale = width / w
        self.vh = int(round(h * self.scale))
        self.height = TOPBAR + self.vh + BOTTOM
        self.n_frames, self.fps = n_frames, fps
        self.paint = TextPainter()
        self.tl_x0, self.tl_x1 = 16, width - 16
        self.tl_y0, self.tl_y1 = TOPBAR + self.vh + 12, TOPBAR + self.vh + 34

    # ----- coordenadas -----

    def timeline_frame(self, x: int, y: int) -> Optional[int]:
        if not (self.tl_y0 - 6 <= y <= self.tl_y1 + 6 and self.tl_x0 <= x <= self.tl_x1):
            return None
        return int((x - self.tl_x0) / (self.tl_x1 - self.tl_x0) * (self.n_frames - 1))

    def video_point(self, x: int, y: int) -> Optional[Tuple[float, float]]:
        if not (TOPBAR <= y < TOPBAR + self.vh):
            return None
        return x / self.scale, (y - TOPBAR) / self.scale

    def _clock(self, frame: int) -> str:
        s = int(frame / self.fps)
        return f"{s // 60:02d}:{s % 60:02d}"

    # ----- desenho -----

    def render(self, frame: np.ndarray, s: SweepState, players: List[Tuple[int, np.ndarray]],
               near: Dict[int, str], ticks: List[Tuple[int, str]]) -> np.ndarray:
        canvas = np.full((self.height, self.width, 3), _bgr(BG), dtype=np.uint8)
        canvas[TOPBAR:TOPBAR + self.vh] = cv2.resize(frame, (self.width, self.vh), interpolation=cv2.INTER_AREA)
        self._players(canvas, s, players, near)
        self._topbar(canvas, s)
        self._timeline(canvas, s, ticks)
        if s.show_help:
            self._help(canvas)
        return self.paint.flush(canvas)

    def _players(self, canvas: np.ndarray, s: SweepState, players: List[Tuple[int, np.ndarray]],
                 near: Dict[int, str]) -> None:
        for track_id, box in players:
            x1, y1, x2, y2 = (box * self.scale).astype(int)
            y1, y2 = y1 + TOPBAR, y2 + TOPBAR
            if track_id == s.selected:
                color, thick = TARGET, 3
            elif track_id in near:
                color, thick = LABEL_STYLES[near[track_id]].color, 2
            else:
                color, thick = (RELEASE if s.marking else (170, 170, 180)), 1
            _rect(canvas, x1, y1, x2, y2, color, thick)
            tag = f"#{track_id}"
            if track_id in near:
                tag += f" {LABEL_STYLES[near[track_id]].name}"
            self.paint.text((x1, max(TOPBAR, y1 - 18)), tag, 13, color, track_id == s.selected)

    def _topbar(self, canvas: np.ndarray, s: SweepState) -> None:
        p = self.paint
        marking = bool(s.marking)
        _rect(canvas, 0, 0, self.width, TOPBAR, (70, 44, 10) if marking else PANEL)
        p.text((16, 10), f"{self._clock(s.index)} / {self._clock(self.n_frames)}", 20, TEXT, True)
        p.text((16, 38), f"frame {s.index}  ·  {s.speed:g}x  ·  {'Reproduzindo' if s.playing else 'Pausado'}",
               13, MUTED)
        cx = self.width // 2
        if marking:
            moment, when = MOMENT_TEXT[s.marking]
            who = f"jogador #{s.selected}" if s.selected is not None else "CLIQUE NO JOGADOR"
            confirm = f"{TYPE_KEYS_TEXT}  (A sem tipo)" if s.marking == LABEL_SHOT else "E ou Enter confirma"
            p.text((cx, 18), f"MARQUE {moment}  ·  {who}", 20, RELEASE, True, "mm")
            p.text((cx, 46), f"← → até o frame em que {when}  ·  {confirm}  ·  Esc cancela", 13, TEXT, False, "mm")
        else:
            p.text((cx, 18), "A arremesso  ·  E rebote  ·  espaço play/pausa  ·  J K ±5 s", 18, TEXT, True, "mm")
            p.text((cx, 46), "Z desfaz  ·  H ajuda  ·  Q sai (tudo é salvo a cada marcação)", 13, MUTED, False, "mm")
        n_shot, n_reb = s.counts[LABEL_SHOT], s.counts[LABEL_REBOUND]
        p.text((self.width - 16, 12), f"nesta sessão: {n_shot} arremessos · {n_reb} rebotes", 13, TEXT, True, "ra")
        if s.toast and time.monotonic() < s.toast_until:
            p.text((self.width - 16, 36), s.toast, 14, s.toast_color, True, "ra")

    def _timeline(self, canvas: np.ndarray, s: SweepState, ticks: List[Tuple[int, str]]) -> None:
        _rect(canvas, 0, TOPBAR + self.vh, self.width, self.height, PANEL)
        x0, x1, y0, y1 = self.tl_x0, self.tl_x1, self.tl_y0, self.tl_y1
        _rect(canvas, x0, y0, x1, y1, BORDER)
        span = max(1, self.n_frames - 1)
        for frame, label in ticks:
            x = x0 + int(frame / span * (x1 - x0))
            _rect(canvas, x - 1, y0, x + 1, y1, LABEL_STYLES[label].color)
        cur = x0 + int(s.index / span * (x1 - x0))
        _rect(canvas, cur - 2, y0 - 6, cur + 2, y1 + 6, TARGET)
        self.paint.text((x0, y1 + 14), "verde = arremesso já rotulado  ·  azul = rebote  ·  "
                        "clique ou arraste para ir ao ponto", 13, MUTED)

    def _help(self, canvas: np.ndarray) -> None:
        p = self.paint
        w, h = 860, 360
        x, y = (self.width - w) // 2, (self.height - h) // 2
        _rect(canvas, x, y, x + w, y + h, PANEL)
        _rect(canvas, x, y, x + w, y + h, BORDER, 1)
        p.text((x + 24, y + 18), "Varredura do jogo inteiro", 22, TEXT, True)
        lines = [
            "Marque TODO arremesso (air ball também) e TODO rebote (quem pega a bola depois de um que ERROU).",
            "Depois de uma CESTA não há rebote: pegar a bola embaixo da cesta para sair jogando não conta.",
            "Arremesso: A pausa → ← → até a bola sair da mão → clique no arremessador →",
            f"     {TYPE_KEYS_TEXT}  (ou A para gravar sem tipo).",
            "Rebote: E pausa → ← → até o jogador pegar a bola → clique nele → E (ou Enter).",
            "Box verde/azul = lance já rotulado nesse jogador: não precisa marcar de novo.",
            "Jogador sem box no frame do lance (detector perdeu): pule, não dá para marcar.",
            "Z desfaz a última marcação; Esc cancela a marcação em andamento.",
            "O ponto em que você parou é salvo; a próxima sessão recomeça dali.",
        ]
        for i, line in enumerate(lines):
            p.text((x + 24, y + 64 + i * 30), line, 15, MUTED if line.startswith("     ") else TEXT)
        p.text((x + w - 24, y + 22), "H ou Esc fecha", 13, MUTED, False, "ra")


class SweepWindow:
    def __init__(self, ui: SweepUI):
        self.ui = ui
        self.seek: Optional[int] = None
        self.click: Optional[Tuple[int, int]] = None
        self._sized = False
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO | cv2.WINDOW_GUI_NORMAL)
        cv2.setMouseCallback(WINDOW, self._on_mouse)

    def _on_mouse(self, event, x, y, flags, _param) -> None:
        dragging = event == cv2.EVENT_MOUSEMOVE and flags & cv2.EVENT_FLAG_LBUTTON
        if event == cv2.EVENT_LBUTTONDOWN or dragging:
            frame = self.ui.timeline_frame(x, y)
            if frame is not None:
                self.seek = frame
            elif event == cv2.EVENT_LBUTTONDOWN:
                self.click = (x, y)

    def show(self, image: np.ndarray) -> None:
        cv2.imshow(WINDOW, image)
        if not self._sized:
            scale = min(1.0, *_screen_fit(image.shape[1], image.shape[0]))
            cv2.resizeWindow(WINDOW, int(image.shape[1] * scale), int(image.shape[0] * scale))
            self._sized = True

    @property
    def closed(self) -> bool:
        return cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--annotator", required=True, help="Seu nome (fica registrado em cada rótulo).")
    parser.add_argument("--game", required=True, help="Jogo a varrer (ex.: LPB1_Jogo2).")
    parser.add_argument("--dataset-dir", type=Path, default=ShotDatasetLayout().root)
    parser.add_argument("--video-dir", type=Path, default=None,
                        help="Procura o vídeo por nome aqui, se o caminho gravado no cache não existir.")
    parser.add_argument("--start-s", type=float, default=None,
                        help="Começa neste segundo (padrão: onde a última sessão parou).")
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--width", type=int, default=1600, help="Largura da janela em px.")
    return parser.parse_args()


def _players_at(game: GameIndex, frame: int) -> List[Tuple[int, np.ndarray]]:
    tracks = game.tracks
    rows = [int(r) for r in game.by_frame.get(frame, [])
            if tracks.track_ids[r] >= 0 and int(tracks.class_ids[r]) in PLAYER_CLASS_IDS]
    return [(int(tracks.track_ids[r]), tracks.boxes[r]) for r in rows]


def _confirm_type(key: str, marking: str) -> Tuple[bool, str]:
    """(confirma?, tipo) para a tecla apertada durante a marcação."""
    if marking == LABEL_SHOT and key in KEY_SHOT_TYPES:
        return True, KEY_SHOT_TYPES[key]
    if key == "enter" or MARK_KEYS.get(key) == marking:
        return True, ""
    return False, ""


def main() -> int:
    args = parse_args()
    layout = ShotDatasetLayout(args.dataset_dir)
    tracks = GameTracks.load(layout.tracks_path(args.game))
    game = GameIndex(tracks)
    video = VideoReader(resolve_video(tracks, args.video_dir))
    clips = [c for c in load_clips(layout.clips_csv) if c.game_id == args.game]
    sweeps = load_sweeps(layout.sweeps_json)
    progress = sweeps.get(args.game, SweepProgress())
    start = int(args.start_s * tracks.fps) if args.start_s is not None else progress.last_frame
    near_frames = int(round(NEAR_LABEL_S * tracks.fps))

    first = video.get(start)
    if first is None:
        print(f"ERROR: não leu o frame {start} de {args.game}", file=sys.stderr)
        return 1
    ui = SweepUI(args.width, first.shape[:2], video.n_frames, tracks.fps)
    window = SweepWindow(ui)
    s = SweepState(index=start, speed=_next_speed(args.speed, 0))
    history: List[SweepMark] = []
    print(f"[*] {args.game}: {video.n_frames} frames, começando em {ui._clock(start)} ({args.annotator})")

    def labeled_moments() -> List[Tuple[int, int, str]]:
        """(frame, track, rótulo) dos lances já rotulados: todo arremesso e os rebotes com posse marcada."""
        return [(c.center_frame, c.track_id, c.label) for c in clips
                if c.label == LABEL_SHOT or (c.label == LABEL_REBOUND and c.moment_marked)]

    def twin_warning(mark: SweepMark) -> str:
        """Mesmo lance já rotulado em outro track (troca de ID): avisa, a avaliação conta um só."""
        twins = [t for f, t, lb in labeled_moments()
                 if lb == mark.clip.label and t != mark.clip.track_id and abs(f - mark.clip.center_frame) <= near_frames]
        return f"  ·  já havia {LABEL_STYLES[mark.clip.label].name.lower()} em #{twins[0]} aqui: duplicata?" if twins else ""

    def save_progress() -> None:
        finished = progress.finished or s.index >= video.n_frames - 1
        save_sweep(layout.sweeps_json, args.game, SweepProgress(
            last_frame=s.index, finished=finished, annotator=args.annotator,
            updated_at=datetime.now(timezone.utc).isoformat(timespec="seconds")))

    def confirm(shot_type: str) -> None:
        if s.selected is None:
            s.notify("Clique no jogador antes de confirmar", WARN)
            return
        present = {t for t, _ in _players_at(game, s.index)}
        if s.selected not in present:
            s.notify(f"#{s.selected} não aparece neste frame: escolha outro frame ou jogador", WARN)
            return
        mark = apply_sweep_mark(clips, args.game, s.selected, s.index, s.marking, shot_type,
                                args.annotator, tracks.fps)
        update_clips(layout.clips_csv, [mark.clip])
        history.append(mark)
        s.counts[mark.clip.label] += 1
        kind = f" ({SHOT_TYPE_NAMES[shot_type]})" if shot_type else ""
        what = LABEL_STYLES[mark.clip.label].name + kind
        extra = {STATUS_CREATED: "novo", STATUS_CORRECTED: f"corrigido, era {mark.previous_label}"}.get(mark.status, "")
        twin = twin_warning(mark)
        s.notify(f"Salvo: {what} #{s.selected}" + (f" ({extra})" if extra else "") + twin,
                 WARN if twin else LABEL_STYLES[mark.clip.label].color, 3 if twin else 1.6)
        print(f"  {ui._clock(s.index)}  {mark.clip.clip_id} -> {mark.clip.label}{kind}  [{mark.status}]{twin}")
        s.marking, s.selected = "", None
        save_progress()

    def undo() -> None:
        mark = history.pop()
        s.counts[mark.clip.label] -= 1          # rótulo gravado pela marcação, antes de restaurar
        frame = mark.clip.center_frame
        undo_sweep_mark(clips, mark)
        if mark.before is None:
            remove_clip(layout.clips_csv, mark.clip)
        else:
            update_clips(layout.clips_csv, [mark.clip])
        label = mark.before["label"] if mark.before else ""
        s.index, s.playing = frame, False
        s.notify("Marcação desfeita", RELEASE)
        print(f"    desfeito: {mark.clip.clip_id} ({mark.status}) volta a '{label or 'pendente'}'")

    dirty, last_render = True, 0.0
    try:
        while True:
            t0 = time.monotonic()
            if dirty or s.playing or t0 - last_render > 0.5:
                frame = video.get(s.index)
                if frame is None:                           # fim do vídeo
                    s.index, s.playing = video.n_frames - 1, False
                    s.notify("Fim do jogo: tudo salvo. Q sai.", TARGET, 5)
                    save_progress()
                    frame = video.get(s.index)
                    if frame is None:
                        break
                near = {t: lb for f, t, lb in labeled_moments() if abs(f - s.index) <= near_frames}
                ticks = [(f, lb) for f, _, lb in labeled_moments()]
                window.show(ui.render(frame, s, _players_at(game, s.index), near, ticks))
                last_render = t0
            frame_ms = 1000 / (tracks.fps * s.speed)
            wait = max(1, int(frame_ms - (time.monotonic() - t0) * 1000)) if s.playing else IDLE_MS
            key = read_key(wait)
            dirty = bool(key)
            if window.closed:
                break

            if window.seek is not None:
                s.index, window.seek, s.playing, dirty = window.seek, None, False, True
            if window.click is not None:
                point, window.click = ui.video_point(*window.click), None
                dirty = True
                if s.marking and point is not None:
                    players = _players_at(game, s.index)
                    j = box_at(np.array([b for _, b in players]), *point) if players else None
                    if j is None:
                        s.notify("Clique dentro de um box de jogador", WARN)
                    else:
                        s.selected = players[j][0]
                elif point is not None:
                    s.notify("Aperte A (arremesso) ou E (rebote) antes de clicar no jogador", MUTED)

            if s.show_help:
                if key in ("h", "esc"):
                    s.show_help = False
                elif key == "q":
                    break
                continue

            if s.marking:
                ok, shot_type = _confirm_type(key, s.marking)
                if ok:
                    confirm(shot_type)
                elif key in MARK_KEYS:                     # troca o que está sendo marcado
                    s.marking = MARK_KEYS[key]
                elif key == "esc":
                    s.marking, s.selected = "", None
                elif key in ("left", "right"):
                    s.index = int(np.clip(s.index + (1 if key == "right" else -1), 0, video.n_frames - 1))
                elif key == "q":
                    break
                continue

            if key in MARK_KEYS:
                s.marking, s.selected, s.playing = MARK_KEYS[key], None, False
            elif key == "space":
                s.playing = not s.playing
            elif key in ("left", "right"):
                s.playing = False
                s.index = int(np.clip(s.index + (1 if key == "right" else -1), 0, video.n_frames - 1))
            elif key in ("j", "k"):
                step = int(JUMP_S * tracks.fps) * (1 if key == "k" else -1)
                s.index = int(np.clip(s.index + step, 0, video.n_frames - 1))
            elif key in ("-", "+"):
                s.speed = _next_speed(s.speed, -1 if key == "-" else 1)
            elif key == "z":
                if history:
                    undo()
                else:
                    s.notify("Nada para desfazer", MUTED)
            elif key == "h":
                s.show_help, s.playing = True, False
            elif key == "q":
                break
            elif s.playing and not key:
                s.index += 1
    finally:
        save_progress()
        video.release()
        cv2.destroyAllWindows()

    total = Counter(c.label for c in clips if c.moment_marked)
    print(f"[*] parou em {ui._clock(s.index)}. Sessão: {s.counts[LABEL_SHOT]} arremessos, "
          f"{s.counts[LABEL_REBOUND]} rebotes. No jogo: {total[LABEL_SHOT]} arremessos e "
          f"{total[LABEL_REBOUND]} rebotes com instante marcado.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
