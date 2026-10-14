"""Rotulagem manual dos clipes candidatos (arremesso / não arremesso).

Mostra cada clipe pendente de clips.csv em loop: o jogador alvo em
amarelo (com esqueleto) no frame inteiro e ampliado ao lado. A borda fica
vermelha no instante central do candidato.

A pergunta é: ESTE jogador (caixa amarela) tenta um arremesso neste
clipe? Passe, rebote, toco e bandeja abortada são "não". Troca de ID no
meio do clipe ou jogador cortado/escondido no instante do arremesso é
"incerto". A origem do candidato e o score da regra ficam escondidos para
não influenciar o rótulo (use --show-score só para depurar).

Arremesso pede o frame do release: o primeiro "a" pausa o vídeo; ajuste
com , . até a bola sair da mão e aperte "a" de novo. Esse frame vira o
centro do clipe — é nele que o treino ancora as janelas positivas e a
avaliação mede o acerto no tempo.

Teclas:
    a  arremesso (2x)     n  não arremesso      u  incerto
    espaço  pausa         , .  frame anterior/seguinte (pausado)
    z  desfaz o último rótulo (repetível) e volta àquele clipe
    r  recomeça o clipe   b  volta ao clipe anterior       p  pula (mantém o rótulo atual)
    q  sai (tudo já está salvo)

Cada rótulo é impresso no terminal com o id do clipe; para corrigir um
depois de fechar a ferramenta, use --clip <id>.

Modo --outcome (resultado dos clipes já rotulados como arremesso):
toca do release até ~3 s depois, com o aro ampliado no painel lateral.
Na primeira vez em cada jogo, clique no centro do aro (+ e - ajustam o
recorte, enter confirma); a região fica em rims.json. "m"/"e" pedem o
frame em que a bola chega ao aro, como o "a" pede o release.

    m  acertou (2x)    e  errou (2x)    u  incerto (aro/bola escondidos, corte antes do fim)
    l  marca/desmarca lance livre       k  remarca o aro deste jogo
    z p b r espaço , . q como acima

Uso:
    uv run python scripts/annotate_shot_clips.py --annotator maria
    uv run python scripts/annotate_shot_clips.py --annotator maria --game LPB1_Jogo11 --speed 0.5
    uv run python scripts/annotate_shot_clips.py --annotator maria --game LPB1_Jogo1 --label shot   # revisa os arremessos
    uv run python scripts/annotate_shot_clips.py --annotator maria --clip LPB1_Jogo1:107:648        # revisa um clipe
    uv run python scripts/annotate_shot_clips.py --annotator maria --outcome --game LPB1_Jogo11     # acerto/erro
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# scripts/ esta fora do PYTHONPATH default — adiciona a raiz do projeto.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np

from src.actions.shot_dataset import (
    LABEL_NO_SHOT,
    LABEL_PENDING,
    LABEL_SHOT,
    LABEL_UNSURE,
    OUTCOME_MAKE,
    OUTCOME_MISS,
    OUTCOME_PENDING,
    OUTCOME_UNSURE,
    SHOT_TYPE_FREE_THROW,
    VALID_LABELS,
    Clip,
    GameTracks,
    RimRegion,
    ShotDatasetLayout,
    load_clips,
    load_rims,
    save_clips,
    save_rims,
)
from src.core.coco_skeleton import COCO_SKELETON_EDGES

KEY_LABELS = {ord("a"): LABEL_SHOT, ord("n"): LABEL_NO_SHOT, ord("u"): LABEL_UNSURE}
KEY_OUTCOMES = {ord("m"): OUTCOME_MAKE, ord("e"): OUTCOME_MISS, ord("u"): OUTCOME_UNSURE}
KEY_ENTER = (13, 10)
TARGET_COLOR = (0, 255, 255)
OTHER_COLOR = (160, 160, 160)
CENTER_COLOR = (0, 0, 255)
RIM_COLOR = (0, 200, 0)
DISPLAY_WIDTH = 1280
RELEASE_HINT = "ARREMESSO: , . ate o release (bola saindo da mao) e aperte [a] | [n] [u] mudam o rotulo"
RIM_ARRIVAL_HINT = ", . ate a bola chegar ao aro (entra, ou bate e sai) e aperte [{key}] de novo | [u] incerto"
RIM_SETUP_HINT = "{game}: clique no centro do aro  [+][-] tamanho  [enter] confirma  [q] sai"
ZOOM_PANEL = 360       # lado (px) do painel com o jogador ampliado
OUTCOME_PRE_S = 0.5    # contexto antes do release no modo --outcome


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--annotator", required=True, help="Seu nome (fica registrado em cada rótulo).")
    parser.add_argument("--dataset-dir", type=Path, default=ShotDatasetLayout().root)
    parser.add_argument("--video-dir", type=Path, default=None,
                        help="Procura o vídeo por nome aqui, se o caminho gravado no cache não existir.")
    parser.add_argument("--game", default=None, help="Só clipes deste jogo.")
    parser.add_argument("--relabel", action="store_true", help="Inclui clipes já rotulados.")
    parser.add_argument("--label", choices=(LABEL_SHOT, LABEL_NO_SHOT, LABEL_UNSURE), default=None,
                        help="Revisa só os clipes com este rótulo (ex.: shot, para conferir os releases).")
    parser.add_argument("--clip", nargs="+", default=None,
                        help="Revisa só estes clipes (clip_id, ex.: LPB1_Jogo1:107:648).")
    parser.add_argument("--speed", type=float, default=1.0, help="0.5 = câmera lenta.")
    parser.add_argument("--show-score", action="store_true")
    parser.add_argument("--outcome", action="store_true",
                        help="Anota o resultado (acerto/erro) dos clipes rotulados como arremesso.")
    parser.add_argument("--outcome-seconds", type=float, default=3.0,
                        help="Quanto tempo depois do release o modo --outcome mostra.")
    args = parser.parse_args()
    if args.outcome and args.label:
        parser.error("--outcome só anota clipes 'shot'; não combine com --label.")
    return args


class ClipRenderer:
    """Desenha um frame do clipe: alvo em destaque + painel ampliado."""

    def __init__(self, tracks: GameTracks):
        self.tracks = tracks
        self._rows: Dict[Tuple[int, int], int] = {
            (int(f), int(t)): i for i, (f, t) in enumerate(zip(tracks.frame_ids, tracks.track_ids))
        }
        self._by_frame = tracks.indices_by_frame()

    def render(
        self, frame: np.ndarray, clip: Clip, frame_id: int, header: str, footer: str = "",
        rim: Optional[RimRegion] = None, mark_frame: Optional[int] = None,
    ) -> np.ndarray:
        """Com `rim`, o painel lateral mostra o aro ampliado em cima e o jogador embaixo."""
        canvas = frame.copy()
        for i in self._by_frame.get(frame_id, []):
            if int(self.tracks.track_ids[i]) != clip.track_id:
                x1, y1, x2, y2 = self.tracks.boxes[i].astype(int)
                cv2.rectangle(canvas, (x1, y1), (x2, y2), OTHER_COLOR, 1)

        target = self._rows.get((frame_id, clip.track_id))
        zoom = np.zeros((ZOOM_PANEL, ZOOM_PANEL, 3), dtype=np.uint8)
        if target is not None:
            box = self.tracks.boxes[target]
            zoom = self._zoom(frame, box)
            self._draw_skeleton(canvas, self.tracks.keypoints[target])
            x1, y1, x2, y2 = box.astype(int)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), TARGET_COLOR, 3)
        else:
            cv2.putText(zoom, "jogador fora de quadro", (20, ZOOM_PANEL // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

        rim_zoom = None
        if rim is not None:
            rim_zoom = self._zoom_rim(frame, rim)
            h = rim.half_size
            cv2.rectangle(canvas, (int(rim.x - h), int(rim.y - h)), (int(rim.x + h), int(rim.y + h)),
                          RIM_COLOR, 1)

        scale = DISPLAY_WIDTH / canvas.shape[1]
        canvas = cv2.resize(canvas, (DISPLAY_WIDTH, int(canvas.shape[0] * scale)))
        panel = np.zeros((max(canvas.shape[0], ZOOM_PANEL), ZOOM_PANEL, 3), dtype=np.uint8)
        if rim_zoom is None:
            panel[:ZOOM_PANEL] = zoom
        else:
            panel[:ZOOM_PANEL] = rim_zoom
            if panel.shape[0] >= 2 * ZOOM_PANEL:
                panel[ZOOM_PANEL:2 * ZOOM_PANEL] = zoom
        if panel.shape[0] > canvas.shape[0]:
            canvas = np.vstack([canvas, np.zeros((panel.shape[0] - canvas.shape[0], *canvas.shape[1:]),
                                                 dtype=np.uint8)])
        out = np.hstack([canvas, panel])

        if abs(frame_id - clip.center_frame) <= 2:
            cv2.rectangle(out, (0, 0), (out.shape[1] - 1, out.shape[0] - 1), CENTER_COLOR, 8)
        elif mark_frame is not None and abs(frame_id - mark_frame) <= 2:
            cv2.rectangle(out, (0, 0), (out.shape[1] - 1, out.shape[0] - 1), RIM_COLOR, 8)
        _text_bar(out, header, top=True)
        if footer:
            _text_bar(out, footer, top=False)
        return out

    @staticmethod
    def _zoom(frame: np.ndarray, box: np.ndarray) -> np.ndarray:
        """Recorte quadrado em volta do jogador (1.4x o maior lado do box) ampliado."""
        cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        half = 0.7 * max(box[3] - box[1], box[2] - box[0])
        x1, y1 = int(max(0, cx - half)), int(max(0, cy - half))
        x2, y2 = int(min(frame.shape[1], cx + half)), int(min(frame.shape[0], cy + half))
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            return np.zeros((ZOOM_PANEL, ZOOM_PANEL, 3), dtype=np.uint8)
        crop = crop.copy()
        cv2.rectangle(crop, (int(box[0]) - x1, int(box[1]) - y1), (int(box[2]) - x1, int(box[3]) - y1),
                      TARGET_COLOR, 1)
        return cv2.resize(crop, (ZOOM_PANEL, ZOOM_PANEL), interpolation=cv2.INTER_CUBIC)

    @staticmethod
    def _zoom_rim(frame: np.ndarray, rim: RimRegion) -> np.ndarray:
        """Recorte quadrado fixo em volta do aro, ampliado (preenche com preto fora do frame)."""
        size = max(2, int(round(2 * rim.half_size)))
        x1, y1 = int(round(rim.x - rim.half_size)), int(round(rim.y - rim.half_size))
        crop = np.zeros((size, size, 3), dtype=np.uint8)
        fx1, fy1 = max(0, x1), max(0, y1)
        fx2, fy2 = min(frame.shape[1], x1 + size), min(frame.shape[0], y1 + size)
        if fx2 > fx1 and fy2 > fy1:
            crop[fy1 - y1:fy2 - y1, fx1 - x1:fx2 - x1] = frame[fy1:fy2, fx1:fx2]
        return cv2.resize(crop, (ZOOM_PANEL, ZOOM_PANEL), interpolation=cv2.INTER_CUBIC)

    @staticmethod
    def _draw_skeleton(image: np.ndarray, kpts: np.ndarray) -> None:
        for a, b in COCO_SKELETON_EDGES:
            pa, pb = kpts[a, :2], kpts[b, :2]
            if np.isfinite(pa).all() and np.isfinite(pb).all():
                cv2.line(image, tuple(pa.astype(int)), tuple(pb.astype(int)), TARGET_COLOR, 1)


def _text_bar(image: np.ndarray, text: str, top: bool) -> None:
    y0 = 0 if top else image.shape[0] - 34
    cv2.rectangle(image, (0, y0), (image.shape[1], y0 + 34), (0, 0, 0), -1)
    cv2.putText(image, text, (10, y0 + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1)


SNAPSHOT_FIELDS = (
    "label", "center_frame", "annotator", "labeled_at",
    "outcome", "rim_frame", "shot_type", "outcome_annotator", "outcome_labeled_at",
)


def _snapshot(clip: Clip) -> Dict[str, object]:
    """Campos que a anotação altera — o suficiente para desfazer."""
    return {f: getattr(clip, f) for f in SNAPSHOT_FIELDS}


def _end_screen(window: str, n: int, footer: str) -> int:
    """Tela de fim da fila: mantém a janela aberta para ainda dar para desfazer."""
    screen = np.zeros((360, 1000, 3), dtype=np.uint8)
    _text_bar(screen, f"Fim: {n} clipes na fila.  [z] desfaz o ultimo  [b] volta  [q] sai", top=True)
    if footer:
        _text_bar(screen, footer, top=False)
    cv2.imshow(window, screen)
    return cv2.waitKey(0) & 0xFF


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
    path = Path(tracks.video_path)
    if path.exists():
        return path
    if video_dir is not None and (video_dir / path.name).exists():
        return video_dir / path.name
    raise FileNotFoundError(f"Vídeo de {tracks.game_id} não encontrado: {path} (use --video-dir)")


def main() -> int:
    args = parse_args()
    layout = ShotDatasetLayout(args.dataset_dir)
    clips = load_clips(layout.clips_csv)
    if args.outcome:
        return annotate_outcomes(args, layout, clips)
    if args.clip:
        unknown = set(args.clip) - {c.clip_id for c in clips}
        if unknown:
            print(f"ERROR: clipes não encontrados: {sorted(unknown)}", file=sys.stderr)
            return 1
        queue = [c for c in clips if c.clip_id in args.clip]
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

    games: Dict[str, Tuple[GameTracks, ClipRenderer, Path]] = {}
    window = "anotacao de arremessos"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)

    history: List[Tuple[int, Clip, Dict[str, object]]] = []  # (posição, clipe, estado anterior)

    def footer() -> str:
        if not history:
            return ""
        last = history[-1][1]
        return f"ultimo: {last.clip_id} = {last.label}   ([z] desfaz)"

    def undo() -> int:
        """Restaura o último clipe rotulado e devolve a posição dele na fila."""
        undo_pos, undo_clip, before = history.pop()
        for field, value in before.items():
            setattr(undo_clip, field, value)
        save_clips(layout.clips_csv, clips)
        print(f"    desfeito: {undo_clip.clip_id} volta a '{undo_clip.label or 'pendente'}'")
        return undo_pos

    pos = 0
    while pos >= 0:
        if pos >= len(queue):
            key = _end_screen(window, len(queue), footer())
            if key == ord("z") and history:
                pos = undo()
            elif key == ord("b"):
                pos = len(queue) - 1
            elif key == ord("q"):
                break
            continue

        clip = queue[pos]
        if clip.game_id not in games:
            tracks = GameTracks.load(layout.tracks_path(clip.game_id))
            games[clip.game_id] = (tracks, ClipRenderer(tracks), resolve_video(tracks, args.video_dir))
        tracks, renderer, video = games[clip.game_id]
        frames = read_frames(video, clip.start_frame, clip.end_frame)
        if not frames:
            print(f"[!] sem frames para {clip.clip_id}; pulando")
            pos += 1
            continue

        extra = f" | regra {clip.rule_score:.2f} ({clip.source})" if args.show_score else ""
        current = f" | atual: {clip.label}" if clip.label else ""
        header = (f"{pos + 1}/{len(queue)} {clip.clip_id}{current}{extra}"
                  "  [a]rremesso [n]ao [u]ncerto [p]ula [z]desfaz  espaco , . r b q")
        delay = max(1, int(1000 / (tracks.fps * args.speed)))

        i, paused, marking_release, action = 0, False, False, None
        while action is None:
            frame_id, frame = frames[i]
            title = RELEASE_HINT if marking_release else header
            cv2.imshow(window, renderer.render(frame, clip, frame_id, title, footer()))
            key = cv2.waitKey(0 if paused else delay) & 0xFF
            if key == ord("a") and not marking_release:
                paused, marking_release = True, True
            elif key in KEY_LABELS:
                history.append((pos, clip, _snapshot(clip)))
                if KEY_LABELS[key] == LABEL_SHOT:
                    clip.center_frame = frame_id
                else:
                    clip.clear_outcome()   # deixou de ser arremesso: o resultado não vale mais
                clip.label = KEY_LABELS[key]
                clip.annotator = args.annotator
                clip.labeled_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
                save_clips(layout.clips_csv, clips)
                print(f"[{pos + 1}/{len(queue)}] {clip.clip_id} -> {clip.label}")
                action = "next"
            elif key == ord("z") and history:
                pos = undo()
                action = "goto"
            elif key == ord("q"):
                action = "quit"
            elif key == ord("b"):
                action = "back"
            elif key == ord("p") and not marking_release:
                action = "next"
            elif key == ord(" ") and not marking_release:
                paused = not paused
            elif key == ord("r"):
                i = 0
            elif key == ord(",") and paused:
                i = max(0, i - 1)
            elif key == ord(".") and paused:
                i = min(len(frames) - 1, i + 1)
            elif not paused:
                i = (i + 1) % len(frames)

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


def setup_rim(window: str, frame: np.ndarray, game_id: str,
              current: Optional[RimRegion]) -> Optional[RimRegion]:
    """Marca a região do aro de um jogo com um clique. None se o usuário sair."""
    scale = DISPLAY_WIDTH / frame.shape[1]
    region = current or RimRegion(x=-1.0, y=-1.0, half_size=round(0.12 * frame.shape[0], 1))
    clicked: List[Tuple[float, float]] = []

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and x < DISPLAY_WIDTH:
            clicked.append((x / scale, y / scale))

    cv2.setMouseCallback(window, on_mouse)
    try:
        while True:
            if clicked:
                x, y = clicked.pop()
                region = RimRegion(x=round(x, 1), y=round(y, 1), half_size=region.half_size)
            canvas = frame.copy()
            if region.x >= 0:
                h = region.half_size
                cv2.rectangle(canvas, (int(region.x - h), int(region.y - h)),
                              (int(region.x + h), int(region.y + h)), RIM_COLOR, 1)
            canvas = cv2.resize(canvas, (DISPLAY_WIDTH, int(canvas.shape[0] * scale)))
            _text_bar(canvas, RIM_SETUP_HINT.format(game=game_id), top=True)
            cv2.imshow(window, canvas)
            key = cv2.waitKey(30) & 0xFF
            if key in KEY_ENTER and region.x >= 0:
                return region
            if key in (ord("+"), ord("=")):
                region = RimRegion(region.x, region.y, round(region.half_size * 1.15, 1))
            elif key == ord("-"):
                region = RimRegion(region.x, region.y, round(max(8.0, region.half_size / 1.15), 1))
            elif key == ord("q"):
                return None
    finally:
        cv2.setMouseCallback(window, lambda *a: None)


def annotate_outcomes(args: argparse.Namespace, layout: ShotDatasetLayout, clips: List[Clip]) -> int:
    """Modo --outcome: acerto/erro (e o frame em que a bola chega ao aro) dos clipes 'shot'."""
    if args.clip:
        chosen = [c for c in clips if c.clip_id in args.clip]
        unknown = set(args.clip) - {c.clip_id for c in chosen}
        not_shot = [c.clip_id for c in chosen if c.label != LABEL_SHOT]
        if unknown or not_shot:
            print(f"ERROR: clipes não encontrados {sorted(unknown)} ou que não são 'shot' {not_shot}",
                  file=sys.stderr)
            return 1
        queue = chosen
    else:
        queue = [
            c for c in clips
            if c.label == LABEL_SHOT
            and (args.relabel or c.outcome == OUTCOME_PENDING)
            and (args.game is None or c.game_id == args.game)
        ]
    if not queue:
        print("[*] Nada para anotar.")
        return 0
    print(f"[*] {len(queue)} arremessos para anotar o resultado ({args.annotator})")

    rims = load_rims(layout.rims_json)
    games: Dict[str, Tuple[GameTracks, ClipRenderer, Path]] = {}
    window = "resultado dos arremessos"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    history: List[Tuple[int, Clip, Dict[str, object]]] = []

    def footer() -> str:
        if not history:
            return ""
        last = history[-1][1]
        return f"ultimo: {last.clip_id} = {last.outcome}   ([z] desfaz)"

    def undo() -> int:
        undo_pos, undo_clip, before = history.pop()
        for field, value in before.items():
            setattr(undo_clip, field, value)
        save_clips(layout.clips_csv, clips)
        print(f"    desfeito: {undo_clip.clip_id} volta a '{undo_clip.outcome or 'pendente'}'")
        return undo_pos

    pos = 0
    while pos >= 0:
        if pos >= len(queue):
            key = _end_screen(window, len(queue), footer())
            if key == ord("z") and history:
                pos = undo()
            elif key == ord("b"):
                pos = len(queue) - 1
            elif key == ord("q"):
                break
            continue

        clip = queue[pos]
        if clip.game_id not in games:
            tracks = GameTracks.load(layout.tracks_path(clip.game_id))
            games[clip.game_id] = (tracks, ClipRenderer(tracks), resolve_video(tracks, args.video_dir))
        tracks, renderer, video = games[clip.game_id]
        start = max(0, clip.center_frame - int(round(OUTCOME_PRE_S * tracks.fps)))
        frames = read_frames(video, start, clip.center_frame + int(round(args.outcome_seconds * tracks.fps)))
        if not frames:
            print(f"[!] sem frames para {clip.clip_id}; pulando")
            pos += 1
            continue

        if clip.game_id not in rims:
            release = next((f for fid, f in frames if fid >= clip.center_frame), frames[0][1])
            region = setup_rim(window, release, clip.game_id, None)
            if region is None:
                break
            rims[clip.game_id] = region
            save_rims(layout.rims_json, rims)
            print(f"[*] aro de {clip.game_id}: {region}")

        free_throw = clip.shot_type == SHOT_TYPE_FREE_THROW
        delay = max(1, int(1000 / (tracks.fps * args.speed)))
        i, paused, marking, action = 0, False, None, None
        while action is None:
            frame_id, frame = frames[i]
            if marking:
                title = RIM_ARRIVAL_HINT.format(key="m" if marking == OUTCOME_MAKE else "e")
            else:
                current = f" | atual: {clip.outcome}" if clip.outcome else ""
                title = (f"{pos + 1}/{len(queue)} {clip.clip_id}{current}"
                         f"{' | LANCE LIVRE' if free_throw else ''}"
                         "  [m]acertou [e]rrou [u]incerto [l]ance livre [k]aro [p]ula [z]desfaz  espaco , . r b q")
            image = renderer.render(frame, clip, frame_id, title, footer(),
                                    rim=rims[clip.game_id], mark_frame=clip.rim_frame)
            cv2.imshow(window, image)
            key = cv2.waitKey(0 if paused else delay) & 0xFF

            outcome = KEY_OUTCOMES.get(key)
            if outcome in (OUTCOME_MAKE, OUTCOME_MISS) and marking != outcome:
                paused, marking = True, outcome          # 1º toque: pausa e pede o frame no aro
            elif outcome is not None:
                history.append((pos, clip, _snapshot(clip)))
                clip.outcome = outcome
                clip.rim_frame = frame_id if outcome != OUTCOME_UNSURE else None
                clip.shot_type = SHOT_TYPE_FREE_THROW if free_throw else ""
                clip.outcome_annotator = args.annotator
                clip.outcome_labeled_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
                save_clips(layout.clips_csv, clips)
                print(f"[{pos + 1}/{len(queue)}] {clip.clip_id} -> {clip.outcome}"
                      f"{f' (aro no frame {clip.rim_frame})' if clip.rim_frame is not None else ''}"
                      f"{' [lance livre]' if free_throw else ''}")
                action = "next"
            elif key == ord("l"):
                free_throw = not free_throw
            elif key == ord("k"):
                region = setup_rim(window, frame, clip.game_id, rims[clip.game_id])
                if region is not None:
                    rims[clip.game_id] = region
                    save_rims(layout.rims_json, rims)
                    print(f"[*] aro de {clip.game_id}: {region}")
            elif key == ord("z") and history:
                pos = undo()
                action = "goto"
            elif key == ord("q"):
                action = "quit"
            elif key == ord("b"):
                action = "back"
            elif key == ord("p") and not marking:
                action = "next"
            elif key == ord(" ") and not marking:
                paused = not paused
            elif key == ord("r"):
                i = 0
            elif key == ord(",") and paused:
                i = max(0, i - 1)
            elif key == ord(".") and paused:
                i = min(len(frames) - 1, i + 1)
            elif not paused:
                i = (i + 1) % len(frames)

        if action == "quit":
            break
        if action == "back":
            pos = max(pos - 1, 0)
        elif action == "next":
            pos += 1

    cv2.destroyAllWindows()
    shots = [c for c in clips if c.label == LABEL_SHOT]
    done = sum(c.outcome != OUTCOME_PENDING for c in shots)
    print(f"[*] {done}/{len(shots)} arremessos com resultado em {layout.clips_csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
