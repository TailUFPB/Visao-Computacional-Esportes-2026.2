"""Rotulagem manual dos clipes candidatos (arremesso / não arremesso / rebote).

Mostra cada clipe pendente de clips.csv em loop: o jogador alvo em
amarelo (com esqueleto) no frame inteiro e ampliado ao lado. A borda fica
vermelha no instante central do candidato.

A pergunta é: ESTE jogador (caixa amarela) tenta um arremesso neste
clipe? Passe, toco e bandeja abortada são "não"; rebote (o jogador disputa
ou pega a bola depois de um arremesso) é "rebote", também um "não" para o
modelo de arremesso, mas separado para medir e contar. Troca de ID no
meio do clipe ou jogador cortado/escondido no instante do arremesso é
"incerto". A origem do candidato e o score da regra ficam escondidos para
não influenciar o rótulo (use --show-score só para depurar).

Arremesso pede o frame do release: o primeiro "a" pausa o vídeo; ajuste
com , . até a bola sair da mão e aperte "a" de novo. Esse frame vira o
centro do clipe — é nele que o treino ancora as janelas positivas e a
avaliação mede o acerto no tempo.

Teclas:
    a  arremesso (2x)     n  não arremesso      e  rebote      u  incerto
    espaço  pausa         , .  frame anterior/seguinte (pausado)
    z  desfaz o último rótulo (repetível) e volta àquele clipe
    r  recomeça o clipe   b  volta ao clipe anterior       p  pula (mantém o rótulo atual)
    q  sai (tudo já está salvo)

Cada rótulo é impresso no terminal com o id do clipe; para corrigir um
depois de fechar a ferramenta, use --clip <id>.

Uso:
    uv run python scripts/annotate_shot_clips.py --annotator maria
    uv run python scripts/annotate_shot_clips.py --annotator maria --game LPB1_Jogo11 --speed 0.5
    uv run python scripts/annotate_shot_clips.py --annotator maria --game LPB1_Jogo1 --label shot   # revisa os arremessos
    uv run python scripts/annotate_shot_clips.py --annotator maria --clip LPB1_Jogo1:107:648        # revisa um clipe
    uv run python scripts/annotate_shot_clips.py --annotator maria --rebound-review                 # separa os rebotes

--rebound-review revisa os clipes "não" com chance de serem rebote: os que
caem de 0,5 a 4 s depois de um arremesso de outro jogador e os que
receberam um falso positivo do modelo (de --false-events, o relatório do
analyze_shooting_errors.py).
"""

from __future__ import annotations

import argparse
import json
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
    LABEL_REBOUND,
    LABEL_SHOT,
    LABEL_UNSURE,
    VALID_LABELS,
    Clip,
    GameTracks,
    ShotDatasetLayout,
    load_clips,
    rebound_review_queue,
    save_clips,
)
from src.core.coco_skeleton import COCO_SKELETON_EDGES

KEY_LABELS = {ord("a"): LABEL_SHOT, ord("n"): LABEL_NO_SHOT, ord("e"): LABEL_REBOUND, ord("u"): LABEL_UNSURE}
TARGET_COLOR = (0, 255, 255)
OTHER_COLOR = (160, 160, 160)
CENTER_COLOR = (0, 0, 255)
DISPLAY_WIDTH = 1280
RELEASE_HINT = "ARREMESSO: , . ate o release (bola saindo da mao) e aperte [a] | [n] [e] [u] mudam o rotulo"
ZOOM_PANEL = 360       # lado (px) do painel com o jogador ampliado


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
    parser.add_argument("--false-events", type=Path, default=Path("outputs/shooting/error_analysis.json"),
                        help="Relatório com os falsos positivos do modelo (usado por --rebound-review).")
    parser.add_argument("--speed", type=float, default=1.0, help="0.5 = câmera lenta.")
    parser.add_argument("--show-score", action="store_true")
    return parser.parse_args()


class ClipRenderer:
    """Desenha um frame do clipe: alvo em destaque + painel ampliado."""

    def __init__(self, tracks: GameTracks):
        self.tracks = tracks
        self._rows: Dict[Tuple[int, int], int] = {
            (int(f), int(t)): i for i, (f, t) in enumerate(zip(tracks.frame_ids, tracks.track_ids))
        }
        self._by_frame = tracks.indices_by_frame()

    def render(self, frame: np.ndarray, clip: Clip, frame_id: int, header: str, footer: str = "") -> np.ndarray:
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

        scale = DISPLAY_WIDTH / canvas.shape[1]
        canvas = cv2.resize(canvas, (DISPLAY_WIDTH, int(canvas.shape[0] * scale)))
        panel = np.zeros((canvas.shape[0], ZOOM_PANEL, 3), dtype=np.uint8)
        panel[:ZOOM_PANEL] = zoom
        out = np.hstack([canvas, panel])

        if abs(frame_id - clip.center_frame) <= 2:
            cv2.rectangle(out, (0, 0), (out.shape[1] - 1, out.shape[0] - 1), CENTER_COLOR, 8)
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
    def _draw_skeleton(image: np.ndarray, kpts: np.ndarray) -> None:
        for a, b in COCO_SKELETON_EDGES:
            pa, pb = kpts[a, :2], kpts[b, :2]
            if np.isfinite(pa).all() and np.isfinite(pb).all():
                cv2.line(image, tuple(pa.astype(int)), tuple(pb.astype(int)), TARGET_COLOR, 1)


def _text_bar(image: np.ndarray, text: str, top: bool) -> None:
    y0 = 0 if top else image.shape[0] - 34
    cv2.rectangle(image, (0, y0), (image.shape[1], y0 + 34), (0, 0, 0), -1)
    cv2.putText(image, text, (10, y0 + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1)


def _snapshot(clip: Clip) -> Dict[str, object]:
    """Campos que a anotação altera — o suficiente para desfazer."""
    return {f: getattr(clip, f) for f in ("label", "center_frame", "annotator", "labeled_at")}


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


def _load_false_events(path: Path) -> List[Tuple[str, int, int]]:
    """(jogo, track, frame) dos falsos positivos do analyze_shooting_errors.py; vazio sem relatório."""
    if not path.exists():
        print(f"[!] {path} não existe: a fila usa só a janela depois dos arremessos.")
        return []
    report = json.loads(path.read_text(encoding="utf-8"))
    return [(e["game_id"], int(e["track_id"]), int(e["frame_id"])) for e in report.get("false_events", [])]


def main() -> int:
    args = parse_args()
    layout = ShotDatasetLayout(args.dataset_dir)
    clips = load_clips(layout.clips_csv)
    if args.clip:
        unknown = set(args.clip) - {c.clip_id for c in clips}
        if unknown:
            print(f"ERROR: clipes não encontrados: {sorted(unknown)}", file=sys.stderr)
            return 1
        queue = [c for c in clips if c.clip_id in args.clip]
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
                  "  [a]rremesso [n]ao r[e]bote [u]ncerto [p]ula [z]desfaz  espaco , . r b q")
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


if __name__ == "__main__":
    sys.exit(main())
