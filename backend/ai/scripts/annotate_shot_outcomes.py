"""Anotação do resultado dos arremessos (--outcome: acertou / errou) e rotulagem legada.

Versão do Pedro/João (branch deteccao-arremesso). A rotulagem arremesso/não/rebote
com a interface nova fica em scripts/annotate_shot_clips.py; use este script para --outcome.

Mostra cada clipe pendente de clips.csv em loop: o jogador alvo em
amarelo (com esqueleto) no frame inteiro e ampliado ao lado. A borda fica
vermelha no instante central do candidato.

A pergunta é: ESTE jogador (caixa amarela) tenta um arremesso neste
clipe? Passe, toco e bandeja abortada são "não"; rebote (o jogador disputa
ou pega a bola depois de um arremesso que errou; depois de cesta é "não") é "rebote", também um "não" para o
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

Resultado do arremesso (--outcome): passa pelos clipes label=shot, do
release até release + 3 s, com o aro ampliado no painel de cima e o
arremessador no de baixo. A pergunta é: a bola passou pela cesta? Aro ou
bola escondidos, ou o vídeo corta antes, é "incerto".

    m  acertou (2x)       e  errou (2x)         u  incerto
    1  arremesso          2  bandeja            3  enterrada
    l  lance livre        k  remarca o aro (clique)
    z , . espaço r b p q  como acima

O tipo é obrigatório: sem ele, a ferramenta não grava o resultado. Apertar
de novo a tecla do tipo escolhido limpa a escolha.

Para dar tipo aos arremessos que já têm resultado, use --type-review: cada
tecla de tipo grava e passa para o próximo, sem mudar o resultado.

O primeiro m/e pausa: ajuste com , . até o frame em que a bola chega ao
aro (entra, ou bate e sai) e aperte m/e de novo. Se a bola nem chega ao
aro (air ball, toco), aperte [n] no lugar do segundo m/e. Esc cancela.
A borda fica vermelha no release e verde no frame do aro já marcado.

Na primeira vez em cada jogo, a ferramenta pede um clique no centro do aro
(Enter aceita o palpite desenhado) e grava em data/shooting/rims.json.
Se a transmissão troca de câmera no meio do vídeo (camera_cuts.py), o aro
é pedido de novo em cada trecho novo. [k] corrige o aro só do trecho de
câmera do frame que está na tela.

    uv run python scripts/annotate_shot_outcomes.py --annotator maria --outcome --game LPB1_Jogo1 LPB1_Jogo2
    uv run python scripts/annotate_shot_outcomes.py --annotator maria --outcome --relabel --game LPB1_Jogo4  # revisa
    uv run python scripts/annotate_shot_outcomes.py --annotator maria --type-review --game LPB1_Jogo4
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple, Union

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
    NO_RIM_FRAME,
    OUTCOME_MAKE,
    OUTCOME_MISS,
    OUTCOME_PENDING,
    OUTCOME_UNSURE,
    SHOT_TYPE_DUNK,
    SHOT_TYPE_FREE_THROW,
    SHOT_TYPE_JUMP_SHOT,
    SHOT_TYPE_LAYUP,
    SHOT_TYPE_NAMES,
    VALID_LABELS,
    Clip,
    GameTracks,
    RimPosition,
    RimTimeline,
    ShotDatasetLayout,
    guess_rim,
    load_clips,
    load_rims,
    rebound_review_queue,
    same_shot_twins,
    save_clips,
    save_rims,
    shot_type_review_queue,
    update_clips,
)
from src.actions.shot_dataset.camera_cuts import find_camera_cuts, load_cuts, save_cuts, take_bounds
from src.actions.shot_dataset.rebound import rebound_after_shot
from src.actions.shot_dataset.rims import SOURCE_INHERITED
from src.core.coco_skeleton import COCO_SKELETON_EDGES

from annotate_shot_clips import _next_speed, _screen_fit, resolve_video
from annotation_ui import ClipTarget, GameIndex, read_key
from outcome_ui import RELEASE, RESULT_NAMES, RIM_GREEN, OutcomeChoice, OutcomeUI, OutcomeView, Save

KEY_LABELS = {ord("a"): LABEL_SHOT, ord("n"): LABEL_NO_SHOT, ord("e"): LABEL_REBOUND, ord("u"): LABEL_UNSURE}
TARGET_COLOR = (0, 255, 255)
OTHER_COLOR = (160, 160, 160)
CENTER_COLOR = (0, 0, 255)
DISPLAY_WIDTH = 1280
RELEASE_HINT = "ARREMESSO: , . ate o release (bola saindo da mao) e aperte [a] | [n] [e] [u] mudam o rotulo"
ZOOM_PANEL = 360       # lado (px) do painel com o jogador ampliado
RIM_FRAME_COLOR = (0, 200, 0)
RIM_CROP_WIDTHS = 8.0  # o recorte do aro tem 8 larguras de aro de lado
KEY_OUTCOMES = {ord("m"): OUTCOME_MAKE, ord("e"): OUTCOME_MISS}
OUTCOME_HINT = ("{}: , . ate a bola chegar ao aro e aperte [{}] | [n] nao chegou ao aro | "
                "[m] [e] trocam  [esc] cancela")
KEY_ESC, KEY_ENTER, KEY_NONE = 27, 13, 255
KEY_SHOT_TYPES = {ord("1"): SHOT_TYPE_JUMP_SHOT, ord("2"): SHOT_TYPE_LAYUP, ord("3"): SHOT_TYPE_DUNK,
                  ord("l"): SHOT_TYPE_FREE_THROW}
KEYS_CHANGING_OUTCOME = (ord("m"), ord("e"), ord("n"), ord("u"))  # desligadas no --type-review
OUTCOME_WINDOW = "Resultado dos arremessos"
TYPE_HINT = "ESCOLHA O TIPO: [1] arremesso [2] bandeja [3] enterrada [l] livre"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--annotator", required=True, help="Seu nome (fica registrado em cada rótulo).")
    parser.add_argument("--dataset-dir", type=Path, default=ShotDatasetLayout().root)
    parser.add_argument("--video-dir", type=Path, default=None,
                        help="Procura o vídeo por nome aqui, se o caminho gravado no cache não existir.")
    parser.add_argument("--game", nargs="+", default=None, help="Só clipes destes jogos.")
    parser.add_argument("--relabel", action="store_true", help="Inclui clipes já rotulados.")
    parser.add_argument("--label", choices=(LABEL_SHOT, LABEL_NO_SHOT, LABEL_REBOUND, LABEL_UNSURE), default=None,
                        help="Revisa só os clipes com este rótulo (ex.: shot, para conferir os releases).")
    parser.add_argument("--clip", nargs="+", default=None,
                        help="Revisa só estes clipes (clip_id, ex.: LPB1_Jogo1:107:648).")
    parser.add_argument("--rebound-review", action="store_true",
                        help="Revisa os clipes 'não' que podem ser rebote (ver acima).")
    parser.add_argument("--false-events", type=Path, default=Path("outputs/shooting/error_analysis.json"),
                        help="Relatório com os falsos positivos do modelo (usado por --rebound-review).")
    parser.add_argument("--outcome", action="store_true",
                        help="Anota o resultado (acerto/erro) dos clipes label=shot (ver acima).")
    parser.add_argument("--type-review", action="store_true",
                        help="Dá tipo aos arremessos que já têm resultado, sem mudar o resultado (ver acima).")
    parser.add_argument("--outcome-seconds", type=float, default=3.0,
                        help="No --outcome, quanto mostrar depois do release.")
    parser.add_argument("--speed", type=float, default=1.0, help="0.5 = câmera lenta.")
    parser.add_argument("--show-score", action="store_true")
    parser.add_argument("--width", type=int, default=1600, help="Largura da tela do --outcome (px).")
    args = parser.parse_args()
    args.outcome = args.outcome or args.type_review
    if args.outcome and (args.label or args.rebound_review):
        parser.error("--outcome só anota clipes 'shot'; não combine com --label nem --rebound-review.")
    return args


class ClipRenderer:
    """Desenha um frame do clipe: alvo em destaque + painel ampliado."""

    def __init__(self, tracks: GameTracks):
        self.tracks = tracks
        self._rows: Dict[Tuple[int, int], int] = {
            (int(f), int(t)): i for i, (f, t) in enumerate(zip(tracks.frame_ids, tracks.track_ids))
        }
        self._by_frame = tracks.indices_by_frame()

    def render(self, frame: np.ndarray, clip: Clip, frame_id: int, header: str, footer: str = "",
               rim: Optional[RimPosition] = None, rim_frame: int = NO_RIM_FRAME) -> np.ndarray:
        """Com rim, o painel mostra o aro ampliado em cima e o jogador embaixo."""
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
        panel = np.zeros((max(canvas.shape[0], ZOOM_PANEL), ZOOM_PANEL, 3), dtype=np.uint8)
        if rim is None:
            panel[:ZOOM_PANEL] = zoom
        else:
            panel[:ZOOM_PANEL] = self._rim_zoom(frame, rim)
            if panel.shape[0] >= 2 * ZOOM_PANEL:
                panel[ZOOM_PANEL:2 * ZOOM_PANEL] = zoom
        if canvas.shape[0] < panel.shape[0]:
            canvas = np.vstack([canvas, np.zeros((panel.shape[0] - canvas.shape[0],) + canvas.shape[1:], np.uint8)])
        out = np.hstack([canvas, panel])

        if abs(frame_id - clip.center_frame) <= 2:
            cv2.rectangle(out, (0, 0), (out.shape[1] - 1, out.shape[0] - 1), CENTER_COLOR, 8)
        elif rim_frame != NO_RIM_FRAME and abs(frame_id - rim_frame) <= 1:
            cv2.rectangle(out, (0, 0), (out.shape[1] - 1, out.shape[0] - 1), RIM_FRAME_COLOR, 8)
        if rim is not None:
            # no --outcome as barras ficam fora da imagem: o placar (embaixo) ajuda a conferir
            out = cv2.copyMakeBorder(out, TEXT_BAR, TEXT_BAR, 0, 0, cv2.BORDER_CONSTANT)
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
    def _rim_zoom(frame: np.ndarray, rim: RimPosition) -> np.ndarray:
        """Recorte fixo em volta do aro (um pouco acima, por onde a bola chega), ampliado."""
        side = max(RIM_CROP_WIDTHS * rim.width, 40.0)
        cx, cy = rim.x, rim.y - 0.2 * side
        x1, y1 = int(round(cx - side / 2)), int(round(cy - side / 2))
        x2, y2 = x1 + int(round(side)), y1 + int(round(side))
        # preenche com preto o que cai fora do frame (aro perto da borda)
        pad = max(0, -x1, -y1, x2 - frame.shape[1], y2 - frame.shape[0])
        padded = cv2.copyMakeBorder(frame, pad, pad, pad, pad, cv2.BORDER_CONSTANT) if pad else frame
        crop = padded[y1 + pad:y2 + pad, x1 + pad:x2 + pad]
        zoom = cv2.resize(crop, (ZOOM_PANEL, ZOOM_PANEL), interpolation=cv2.INTER_CUBIC)
        # marcas nas bordas, na altura do aro: não tampam a bola
        scale = ZOOM_PANEL / (x2 - x1)
        ry = int((rim.y - y1) * scale)
        rx1, rx2 = int((rim.x - rim.width / 2 - x1) * scale), int((rim.x + rim.width / 2 - x1) * scale)
        cv2.line(zoom, (0, ry), (12, ry), RIM_FRAME_COLOR, 2)
        cv2.line(zoom, (ZOOM_PANEL - 13, ry), (ZOOM_PANEL - 1, ry), RIM_FRAME_COLOR, 2)
        cv2.line(zoom, (rx1, ZOOM_PANEL - 10), (rx1, ZOOM_PANEL - 1), RIM_FRAME_COLOR, 2)
        cv2.line(zoom, (rx2, ZOOM_PANEL - 10), (rx2, ZOOM_PANEL - 1), RIM_FRAME_COLOR, 2)
        return zoom

    @staticmethod
    def _draw_skeleton(image: np.ndarray, kpts: np.ndarray) -> None:
        for a, b in COCO_SKELETON_EDGES:
            pa, pb = kpts[a, :2], kpts[b, :2]
            if np.isfinite(pa).all() and np.isfinite(pb).all():
                cv2.line(image, tuple(pa.astype(int)), tuple(pb.astype(int)), TARGET_COLOR, 1)


TEXT_BAR = 34


def _text_bar(image: np.ndarray, text: str, top: bool) -> None:
    y0 = 0 if top else image.shape[0] - TEXT_BAR
    cv2.rectangle(image, (0, y0), (image.shape[1], y0 + TEXT_BAR), (0, 0, 0), -1)
    cv2.putText(image, text, (10, y0 + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1)


# o resultado entra porque um clipe que deixa de ser shot perde o resultado
LABEL_FIELDS = ("label", "center_frame", "annotator", "labeled_at",
                "outcome", "rim_frame", "shot_type", "outcome_annotator", "outcome_at")


def _snapshot(clip: Clip, fields: Tuple[str, ...] = LABEL_FIELDS) -> Dict[str, object]:
    """Campos que a anotação altera — o suficiente para desfazer."""
    return {f: getattr(clip, f) for f in fields}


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


def _load_false_events(path: Path) -> List[Tuple[str, int, int]]:
    """(jogo, track, frame) dos falsos positivos do analyze_shooting_errors.py; vazio sem relatório."""
    if not path.exists():
        print(f"[!] {path} não existe: a fila usa só a janela depois dos arremessos.")
        return []
    report = json.loads(path.read_text(encoding="utf-8"))
    return [(e["game_id"], int(e["track_id"]), int(e["frame_id"])) for e in report.get("false_events", [])]


OUTCOME_FIELDS = ("outcome", "rim_frame", "shot_type", "outcome_annotator", "outcome_at")


def confirm_rim(window: str, frame: np.ndarray, guess: RimPosition, game_id: str,
                click: Dict[str, Tuple[int, int]], take: str = "") -> Optional[RimPosition]:
    """Pede um clique no centro do aro; Enter confirma, + e - ajustam a largura. None se sair."""
    rim = RimPosition(guess.x, guess.y, guess.width, guess.source)
    scale = DISPLAY_WIDTH / frame.shape[1]
    click.pop("xy", None)
    while True:
        if "xy" in click:
            x, y = click.pop("xy")
            if x < DISPLAY_WIDTH:  # clique no painel ampliado não vale
                rim = RimPosition(x / scale, y / scale, rim.width, "manual")
        canvas = frame.copy()
        half = rim.width / 2
        cv2.rectangle(canvas, (int(rim.x - half), int(rim.y - 2)), (int(rim.x + half), int(rim.y + 2)),
                      RIM_FRAME_COLOR, 1)
        canvas = cv2.resize(canvas, (DISPLAY_WIDTH, int(canvas.shape[0] * scale)))
        panel = np.zeros((max(canvas.shape[0], ZOOM_PANEL), ZOOM_PANEL, 3), dtype=np.uint8)
        panel[:ZOOM_PANEL] = ClipRenderer._rim_zoom(frame, rim)
        if canvas.shape[0] < panel.shape[0]:
            canvas = np.vstack([canvas, np.zeros((panel.shape[0] - canvas.shape[0],) + canvas.shape[1:], np.uint8)])
        out = np.hstack([canvas, panel])
        _text_bar(out, f"{game_id}{take}: clique no centro do aro ({rim.source})  [+][-] largura  "
                       "[Enter] confirma  [q] sai", top=True)
        cv2.imshow(window, out)
        key = cv2.waitKey(30) & 0xFF
        if key in (KEY_ENTER, 10):
            return RimPosition(rim.x, rim.y, rim.width, "manual")
        if key in (ord("+"), ord("=")):
            rim.width *= 1.1
        elif key == ord("-"):
            rim.width /= 1.1
        elif key == ord("q"):
            return None


class OutcomeWindow:
    """Janela do --outcome: clique nos botões vira tecla; clique/arraste na linha do tempo muda o frame."""

    def __init__(self, ui: OutcomeUI):
        self.ui = ui
        self.seek: Optional[int] = None
        self.pressed: Optional[str] = None
        self.rim_click: Dict[str, Tuple[int, int]] = {}   # usado por confirm_rim (K)
        self._sized = False
        cv2.namedWindow(OUTCOME_WINDOW, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO | cv2.WINDOW_GUI_NORMAL)
        cv2.setMouseCallback(OUTCOME_WINDOW, self._on_mouse)

    def _on_mouse(self, event, x, y, flags, _param) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            self.rim_click["xy"] = (x, y)
            key = self.ui.button_at(x, y)
            if key is not None:
                self.pressed = key
                return
        dragging = event == cv2.EVENT_MOUSEMOVE and flags & cv2.EVENT_FLAG_LBUTTON
        if event == cv2.EVENT_LBUTTONDOWN or dragging:
            i = self.ui.timeline_index(x, y)
            if i is not None:
                self.seek = i

    def show(self, image: np.ndarray) -> None:
        cv2.imshow(OUTCOME_WINDOW, image)
        if not self._sized:
            scale = min(1.0, *_screen_fit(image.shape[1], image.shape[0]))
            cv2.resizeWindow(OUTCOME_WINDOW, int(image.shape[1] * scale), int(image.shape[0] * scale))
            self._sized = True

    def key(self, delay_ms: int) -> str:
        key = read_key(delay_ms)
        if not key and self.pressed:
            key, self.pressed = self.pressed, None
        return key

    @property
    def closed(self) -> bool:
        return cv2.getWindowProperty(OUTCOME_WINDOW, cv2.WND_PROP_VISIBLE) < 1


def _rim_panel(rim: RimPosition) -> Callable[[np.ndarray, int], np.ndarray]:
    return lambda frame, size: cv2.resize(ClipRenderer._rim_zoom(frame, rim), (size, size))


def game_cuts(layout: ShotDatasetLayout, cuts: Dict[str, List[int]], game_id: str, video: Path) -> List[int]:
    """Trocas de câmera do jogo; na primeira vez lê o vídeo inteiro e guarda em camera_cuts.json."""
    if game_id not in cuts:
        print(f"[*] {game_id}: procurando trocas de câmera no vídeo (só na primeira vez, ~40 s)...")
        cuts[game_id] = find_camera_cuts(video)
        save_cuts(layout.camera_cuts_json, cuts)
        print(f"    {len(cuts[game_id])} trocas: frames {cuts[game_id] or '-'}")
    return cuts[game_id]


def take_confirmed(timeline: Optional[RimTimeline], take_start: int, has_cuts: bool) -> bool:
    """O aro deste trecho de câmera já foi conferido pelo anotador.

    Um aro só no jogo inteiro (formato antigo) não diz em que trecho foi
    marcado: com trocas de câmera, todos os trechos pedem confirmação.
    """
    if timeline is None:
        return False
    if has_cuts and len(timeline.changes) == 1:
        return False
    return any(s == take_start and r.source == "manual" for s, r in timeline.changes)


def _rim_base(timeline: Optional[RimTimeline], rim: RimPosition, has_cuts: bool) -> RimTimeline:
    """Linha do tempo antes de gravar o aro de um trecho.

    O aro antigo (um ponto só) não diz em que trecho foi marcado: com troca
    de câmera, ele continua valendo nos outros trechos, mas como herdado, para
    que cada trecho ainda peça confirmação.
    """
    if timeline is None:
        return RimTimeline.single(rim)
    if has_cuts and len(timeline.changes) == 1:
        return RimTimeline.single(replace(timeline.changes[0][1], source=SOURCE_INHERITED))
    return timeline


def _clock(frame: int, fps: float) -> str:
    seconds = int(frame / fps)
    return f"{seconds // 60:02d}:{seconds % 60:02d}"


def run_outcome(args: argparse.Namespace, layout: ShotDatasetLayout, clips: List[Clip]) -> int:
    """Anotação do resultado (acerto/erro) e do tipo dos clipes label=shot."""
    queue = _outcome_queue(args, clips)
    if queue is None:
        return 1
    if not queue:
        print("[*] Nada para anotar.")
        return 0
    task = "dar o tipo" if args.type_review else "anotar o resultado"
    print(f"[*] {len(queue)} arremessos para {task} ({args.annotator})")

    twins = same_shot_twins(clips)
    rims = load_rims(layout.rims_json)
    cuts = load_cuts(layout.camera_cuts_json)
    games: Dict[str, Tuple[GameTracks, GameIndex, Path]] = {}
    ui = OutcomeUI(width=args.width)
    window = OutcomeWindow(ui)
    history: List[Tuple[int, Clip, Dict[str, object]]] = []
    speed = _next_speed(args.speed, 0)

    def last_text() -> str:
        if not history:
            return ""
        return f"{_describe(history[-1][1])}   (Z desfaz)"

    def undo() -> int:
        undo_pos, undo_clip, before = history.pop()
        for name, value in before.items():
            setattr(undo_clip, name, value)
        update_clips(layout.clips_csv, [undo_clip])
        print(f"    desfeito: {undo_clip.clip_id} volta a '{undo_clip.outcome or 'pendente'}'")
        ui.toast("Desfeito", RELEASE)
        return undo_pos

    def set_rim(game_id: str, frame: np.ndarray, frame_id: int, guess: RimPosition) -> bool:
        """Aro do trecho de câmera que contém frame_id (o vídeo inteiro, sem trocas de câmera)."""
        tracks = games[game_id][0]
        start, end = take_bounds(cuts[game_id], frame_id)
        take = "" if not cuts[game_id] else (
            f" [camera {_clock(start, tracks.fps)}-{_clock(end, tracks.fps) if end is not None else 'fim'}]")
        rim = confirm_rim(OUTCOME_WINDOW, frame, guess, game_id, window.rim_click, take)
        if rim is None:
            return False
        rims[game_id] = _rim_base(rims.get(game_id), rim, bool(cuts[game_id])).with_take(start, end, rim)
        save_rims(layout.rims_json, rims)
        print(f"    aro de {game_id}{take}: ({rim.x:.0f}, {rim.y:.0f}), largura {rim.width:.0f} px")
        return True

    pos = 0
    while pos >= 0:
        if pos >= len(queue):
            key = _end_screen(OUTCOME_WINDOW, len(queue), last_text())
            if key == ord("z") and history:
                pos = undo()
            elif key == ord("b"):
                pos = len(queue) - 1
            elif key == ord("q") or window.closed:
                break
            continue

        clip = queue[pos]
        if clip.game_id not in games:
            tracks = GameTracks.load(layout.tracks_path(clip.game_id))
            games[clip.game_id] = (tracks, GameIndex(tracks), resolve_video(tracks, args.video_dir))
            game_cuts(layout, cuts, clip.game_id, games[clip.game_id][2])
        tracks, index, video = games[clip.game_id]
        start = max(0, clip.center_frame - int(round(0.3 * tracks.fps)))
        frames = read_frames(video, start, clip.center_frame + int(round(args.outcome_seconds * tracks.fps)))
        if not frames:
            print(f"[!] sem frames para {clip.clip_id}; pulando")
            pos += 1
            continue
        release_i = min(clip.center_frame - start, len(frames) - 1)
        take_start, _ = take_bounds(cuts[clip.game_id], clip.center_frame)
        timeline = rims.get(clip.game_id)
        if not take_confirmed(timeline, take_start, bool(cuts[clip.game_id])):
            guess = timeline.at(clip.center_frame) if timeline else guess_rim(tracks)
            if not set_rim(clip.game_id, frames[release_i][1], clip.center_frame, guess):
                break
        frame_ids = [f for f, _ in frames]
        target = ClipTarget(index, clip, frame_ids, frames[0][1].shape[:2])
        ui.rim_zoom = _rim_panel(rims[clip.game_id].at(clip.center_frame))
        choice, hint = _initial_choice(clips, clip, tracks.fps, args.type_review)
        view = OutcomeView(pos, len(queue), clip, release_i if hint else 0, frame_ids, not hint, speed,
                           choice, args.type_review, twins.get(clip.clip_id, []), last_text(), hint)
        action = _play_clip(window, ui, target, frames, view, tracks.fps)
        speed = view.speed

        if isinstance(action, Save):
            history.append((pos, clip, _snapshot(clip, OUTCOME_FIELDS)))
            _apply_save(clip, action, args.annotator)
            update_clips(layout.clips_csv, [clip])
            print(f"[{pos + 1}/{len(queue)}] {_describe(clip)}")
            ui.toast(_describe(clip).split(" → ")[1], RIM_GREEN)
            pos += 1
        elif action == "rim":
            frame_id, frame = frames[view.index]
            if not set_rim(clip.game_id, frame, frame_id, rims[clip.game_id].at(frame_id)):
                break
        elif action == "undo":
            pos = undo() if history else pos
        elif action == "back":
            pos = max(pos - 1, 0)
        elif action == "next":
            pos += 1
        else:
            break

    cv2.destroyAllWindows()
    _print_outcome_summary(clips, sorted({c.game_id for c in queue}))
    return 0


def _initial_choice(clips: List[Clip], clip: Clip, fps: float, type_review: bool) -> Tuple[OutcomeChoice, str]:
    """Com um rebote logo depois, o arremesso errou: abre marcando "errou", parado no release.

    Falta só o frame em que a bola bate no aro (ou N, se não chegou). Esc
    volta ao normal, se o rebote estiver errado.
    """
    choice = OutcomeChoice(shot_type=clip.shot_type)
    if type_review or clip.outcome != OUTCOME_PENDING:
        return choice, ""
    rebound = rebound_after_shot(clips, clip, fps)
    if rebound is None:
        return choice, ""
    choice.marking = OUTCOME_MISS
    gap_s = (rebound.center_frame - clip.center_frame) / fps
    return choice, f"rebote do #{rebound.track_id} {gap_s:.1f} s depois".replace(".", ",")


def _describe(clip: Clip) -> str:
    kind = SHOT_TYPE_NAMES.get(clip.shot_type, "sem tipo")
    result = RESULT_NAMES.get(clip.outcome, "pendente")
    aro = f" (aro {clip.rim_frame})" if clip.rim_frame != NO_RIM_FRAME else ""
    return f"{clip.clip_id} → {kind}, {result}{aro}"


def _outcome_queue(args: argparse.Namespace, clips: List[Clip]) -> Optional[List[Clip]]:
    if args.clip:
        unknown = set(args.clip) - {c.clip_id for c in clips if c.label == LABEL_SHOT}
        if unknown:
            print(f"ERROR: clipes shot não encontrados: {sorted(unknown)}", file=sys.stderr)
            return None
        return [c for c in clips if c.clip_id in args.clip]
    if args.type_review:
        return shot_type_review_queue(clips, args.game)
    return [
        c for c in clips
        if c.label == LABEL_SHOT and (args.game is None or c.game_id in args.game)
        and (args.relabel or c.outcome == OUTCOME_PENDING)
    ]


def _apply_save(clip: Clip, save: Save, annotator: str) -> None:
    clip.shot_type = save.shot_type
    if save.outcome is not None:
        clip.outcome, clip.rim_frame = save.outcome, save.rim_frame
        clip.outcome_annotator = annotator
        clip.outcome_at = datetime.now(timezone.utc).isoformat(timespec="seconds")


NAV_ACTIONS = {"z": "undo", "b": "back", "p": "next", "k": "rim", "q": "quit"}


def _play_clip(window: OutcomeWindow, ui: OutcomeUI, target: ClipTarget,
               frames: List[Tuple[int, np.ndarray]], view: OutcomeView, fps: float) -> Union[Save, str]:
    """Toca o clipe em loop até ele ficar completo (Save) ou o usuário navegar (nome da ação)."""
    choice, n = view.choice, len(frames)
    while True:
        tick = time.monotonic()
        if window.seek is not None:
            view.index, window.seek, view.playing = window.seek, None, False
        window.show(ui.render(frames[view.index][1], target, view))
        busy_ms = (time.monotonic() - tick) * 1000
        wait = max(1, int(1000 / (fps * view.speed) - busy_ms)) if view.playing else 30
        key = window.key(wait)
        if window.closed:
            return "quit"
        if key in NAV_ACTIONS and not (key == "p" and choice.marking):
            return NAV_ACTIONS[key]
        if key in ("left", "right"):
            view.playing = False
            view.index = int(np.clip(view.index + (1 if key == "right" else -1), 0, n - 1))
        elif key == "space":
            view.playing = not view.playing
        elif key in ("+", "-"):
            view.speed = _next_speed(view.speed, 1 if key == "+" else -1)
        elif key == "r":
            view.index, view.playing = 0, True
        elif not key and view.playing:
            view.index = (view.index + 1) % n

        was_marking = bool(choice.marking)
        save = choice.press(key, frames[view.index][0], view.clip.center_frame, view.type_review) if key else None
        if choice.marking and not was_marking:
            view.playing = False
        if save is not None:
            return save


def _print_outcome_summary(clips: List[Clip], game_ids: List[str]) -> None:
    print("[*] resultado por jogo (acerto/erro/incerto/pendente):")
    for game_id in game_ids:
        shots = [c for c in clips if c.game_id == game_id and c.label == LABEL_SHOT]
        n = {o: sum(c.outcome == o for c in shots)
             for o in (OUTCOME_MAKE, OUTCOME_MISS, OUTCOME_UNSURE, OUTCOME_PENDING)}
        decided = n[OUTCOME_MAKE] + n[OUTCOME_MISS]
        fg = f"  FG {n[OUTCOME_MAKE] / decided:.0%}" if decided else ""
        print(f"    {game_id:14s} {n[OUTCOME_MAKE]}/{n[OUTCOME_MISS]}/{n[OUTCOME_UNSURE]}/{n[OUTCOME_PENDING]}{fg}")


def main() -> int:
    args = parse_args()
    layout = ShotDatasetLayout(args.dataset_dir)
    clips = load_clips(layout.clips_csv)
    if args.outcome:
        return run_outcome(args, layout, clips)
    if args.clip:
        unknown = set(args.clip) - {c.clip_id for c in clips}
        if unknown:
            print(f"ERROR: clipes não encontrados: {sorted(unknown)}", file=sys.stderr)
            return 1
        queue = [c for c in clips if c.clip_id in args.clip]
    elif args.rebound_review:
        queue = rebound_review_queue(clips, _load_false_events(args.false_events))
        if args.game:
            queue = [c for c in queue if c.game_id in args.game]
    else:
        wanted = {args.label} if args.label else ({LABEL_PENDING} if not args.relabel else VALID_LABELS)
        queue = [
            c for c in clips
            if c.label in wanted and (args.game is None or c.game_id in args.game)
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


if __name__ == "__main__":
    sys.exit(main())
