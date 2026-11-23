"""Clipes candidatos a arremesso e seus rótulos (clips.csv).

Um clipe é uma janela curta (~2 s) de UM jogador rastreado. O mesmo CSV
guarda candidatos pendentes e rótulos manuais: a mineração só acrescenta
linhas novas, a anotação só preenche label/annotator/labeled_at.

Nos clipes label=shot, a anotação de resultado (--outcome) preenche
outcome/rim_frame/shot_type/outcome_annotator/outcome_at, sem mexer no
rótulo de arremesso.
"""

import csv
import numpy as np
import os

from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union

from ...detectors.players.classes import SHOOTING_CLASS_IDS
from .replay import ReplayResult
from .tracks import GameTracks

LABEL_SHOT = "shot"
LABEL_NO_SHOT = "no_shot"
LABEL_UNSURE = "unsure"     # troca de ID no meio do clipe, jogador cortado, etc.
LABEL_REBOUND = "rebound"   # não arremesso: disputa/pega a bola depois de um arremesso que errou (cesta: no_shot)
LABEL_PENDING = ""
VALID_LABELS = {LABEL_SHOT, LABEL_NO_SHOT, LABEL_UNSURE, LABEL_REBOUND, LABEL_PENDING}
# Negativos do modelo de arremesso (o rebote é separado só para medir e, no futuro, contar)
NEGATIVE_LABELS = (LABEL_NO_SHOT, LABEL_REBOUND)
# Rótulos cujo center_frame é um instante marcado à mão: o release do arremesso
# e a posse do rebote. É nele que o treino ancora as janelas positivas.
MOMENT_LABELS = (LABEL_SHOT, LABEL_REBOUND)

# Resultado do arremesso (só em label=shot)
OUTCOME_MAKE = "make"
OUTCOME_MISS = "miss"
OUTCOME_UNSURE = "unsure"   # aro ou bola escondidos, ou o vídeo corta antes
OUTCOME_PENDING = ""
VALID_OUTCOMES = {OUTCOME_MAKE, OUTCOME_MISS, OUTCOME_UNSURE, OUTCOME_PENDING}
SHOT_TYPE_JUMP_SHOT = "jump_shot"
SHOT_TYPE_LAYUP = "layup"
SHOT_TYPE_DUNK = "dunk"
SHOT_TYPE_FREE_THROW = "free_throw"
# Nome mostrado na anotação. Rebote não é tipo de arremesso: é o rótulo LABEL_REBOUND.
SHOT_TYPE_NAMES = {
    SHOT_TYPE_JUMP_SHOT: "arremesso",
    SHOT_TYPE_LAYUP: "bandeja",
    SHOT_TYPE_DUNK: "enterrada",
    SHOT_TYPE_FREE_THROW: "lance livre",
}
VALID_SHOT_TYPES = {"", *SHOT_TYPE_NAMES}
NO_RIM_FRAME = -1           # não marcado, ou a bola não chegou ao aro (air ball, toco)

# Origem do candidato (combinadas com "+" quando coincidem)
SOURCE_RULE = "rule"        # pico do score da regra
SOURCE_PRIOR = "prior"      # detector marcou jump-shot/layup-dunk
SOURCE_RANDOM = "random"    # amostra aleatória: mede o que a regra deixa passar
SOURCE_MANUAL = "manual"    # arremesso perdido, adicionado à mão
SOURCE_POST_SHOT = "post_shot"  # outro jogador logo depois de um arremesso rotulado (candidato a rebote)


@dataclass
class Clip:
    game_id: str
    track_id: int
    center_frame: int       # instante do arremesso (release aproximado)
    start_frame: int
    end_frame: int
    source: str
    rule_score: float = 0.0
    label: str = LABEL_PENDING
    annotator: str = ""
    labeled_at: str = ""
    notes: str = ""
    outcome: str = OUTCOME_PENDING
    rim_frame: int = NO_RIM_FRAME   # frame em que a bola chega ao aro (entra, ou bate e sai)
    shot_type: str = ""             # "" (sem tipo) ou uma chave de SHOT_TYPE_NAMES
    outcome_annotator: str = ""
    outcome_at: str = ""
    # center_frame foi marcado à mão no instante do lance (MOMENT_LABELS). Os
    # rebotes rotulados antes da marcação da posse ficam False e não ancoram o treino.
    moment_marked: bool = False

    @property
    def clip_id(self) -> str:
        return f"{self.game_id}:{self.track_id}:{self.center_frame}"

    def clear_outcome(self) -> None:
        """Descarta o resultado (o clipe deixou de ser arremesso)."""
        self.outcome, self.rim_frame, self.shot_type = OUTCOME_PENDING, NO_RIM_FRAME, ""
        self.outcome_annotator = self.outcome_at = ""


CLIP_COLUMNS = ["clip_id"] + [f.name for f in fields(Clip)]


def load_clips(path: Union[str, Path]) -> List[Clip]:
    path = Path(path)
    if not path.exists():
        return []
    clips = []
    with path.open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            clip = Clip(
                game_id=row["game_id"],
                track_id=int(row["track_id"]),
                center_frame=int(row["center_frame"]),
                start_frame=int(row["start_frame"]),
                end_frame=int(row["end_frame"]),
                source=row["source"],
                rule_score=float(row["rule_score"] or 0.0),
                label=row["label"].strip(),
                annotator=row.get("annotator", ""),
                labeled_at=row.get("labeled_at", ""),
                notes=row.get("notes", ""),
                # colunas de resultado: CSVs antigos não têm
                outcome=(row.get("outcome") or "").strip(),
                rim_frame=int(row.get("rim_frame") or NO_RIM_FRAME),
                shot_type=(row.get("shot_type") or "").strip(),
                outcome_annotator=row.get("outcome_annotator") or "",
                # outcome_labeled_at: nome da coluna na primeira versão do --outcome
                outcome_at=row.get("outcome_at") or row.get("outcome_labeled_at") or "",
                # coluna nova: CSVs antigos não têm (rebotes sem posse marcada)
                moment_marked=(row.get("moment_marked") or "").strip().lower() in ("true", "1"),
            )
            if clip.label not in VALID_LABELS:
                raise ValueError(f"{path}: label inválido {clip.label!r} em {clip.clip_id}")
            if clip.outcome not in VALID_OUTCOMES:
                raise ValueError(f"{path}: outcome inválido {clip.outcome!r} em {clip.clip_id}")
            if clip.shot_type not in VALID_SHOT_TYPES:
                raise ValueError(f"{path}: shot_type inválido {clip.shot_type!r} em {clip.clip_id}")
            if clip.outcome and clip.label != LABEL_SHOT:
                raise ValueError(f"{path}: outcome em clipe que não é arremesso: {clip.clip_id}")
            clips.append(clip)
    return clips


def save_clips(path: Union[str, Path], clips: Iterable[Clip]) -> None:
    """Escrita atômica (arquivo temporário + rename): não corrompe o CSV se cair no meio."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    ordered = sorted(clips, key=lambda c: (c.game_id, c.center_frame, c.track_id))
    with tmp.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=CLIP_COLUMNS)
        writer.writeheader()
        for clip in ordered:
            writer.writerow({"clip_id": clip.clip_id, **asdict(clip)})
    os.replace(tmp, path)


def clip_key(clip: Clip) -> Tuple[str, int, int, int]:
    """Identidade estável do clipe: o clip_id muda quando o release é marcado, a janela não."""
    return clip.game_id, clip.track_id, clip.start_frame, clip.end_frame


def update_clips(path: Union[str, Path], changed: Iterable[Clip]) -> None:
    """Grava só os clipes alterados, relendo o arquivo antes.

    Assim, o anotador aberto não apaga o que outro processo (ex.: `mine` de
    um jogo novo) gravou depois que ele leu o CSV.
    """
    changed_by_key = {clip_key(c): c for c in changed}
    on_disk = load_clips(path)
    keys = {clip_key(c) for c in on_disk}
    merged = [changed_by_key.get(clip_key(c), c) for c in on_disk]
    merged += [c for k, c in changed_by_key.items() if k not in keys]
    save_clips(path, merged)


def merge_new_clips(existing: List[Clip], new: Iterable[Clip], merge_frames: int) -> List[Clip]:
    """Acrescenta só os candidatos que não coincidem (mesmo jogador, ±merge_frames) com um existente."""
    merged = list(existing)
    for clip in new:
        if find_nearby(merged, clip.game_id, clip.track_id, clip.center_frame, merge_frames) is None:
            merged.append(clip)
    return merged


def find_nearby(
    clips: Iterable[Clip], game_id: str, track_id: int, frame: int, tolerance: int
) -> Optional[Clip]:
    """Clipe mais próximo no tempo do mesmo jogador, dentro da tolerância."""
    best, best_dist = None, tolerance + 1
    for clip in clips:
        if clip.game_id != game_id or clip.track_id != track_id:
            continue
        dist = abs(clip.center_frame - frame)
        if dist < best_dist:
            best, best_dist = clip, dist
    return best


def rebound_review_queue(
    clips: Sequence[Clip],
    false_events: Iterable[Tuple[str, int, int]] = (),
    fps: float = 30.0,
    min_after_s: float = 0.5,
    max_after_s: float = 4.0,
    tolerance_frames: int = 30,
) -> List[Clip]:
    """Clipes negativos a revisar como possível rebote.

    - centro de 0,5 a 4 s depois do release de um arremesso rotulado de
      OUTRO jogador no mesmo jogo (janela típica de rebote);
    - clipes onde caiu um falso positivo do modelo (game_id, track_id, frame).
    """
    negatives = [c for c in clips if c.label in NEGATIVE_LABELS]
    releases: Dict[str, List[Tuple[int, int]]] = {}
    for c in clips:
        if c.label == LABEL_SHOT:
            releases.setdefault(c.game_id, []).append((c.center_frame, c.track_id))
    lo, hi = min_after_s * fps, max_after_s * fps

    queue = {
        c.clip_id: c for c in negatives
        if any(lo <= c.center_frame - frame <= hi and track != c.track_id
               for frame, track in releases.get(c.game_id, ()))
    }
    for game_id, track_id, frame in false_events:
        near = find_nearby(negatives, game_id, track_id, frame, tolerance_frames)
        if near is not None:
            queue[near.clip_id] = near
    return sorted(queue.values(), key=lambda c: (c.game_id, c.center_frame, c.track_id))


def shot_type_review_queue(clips: Sequence[Clip], games: Optional[Sequence[str]] = None) -> List[Clip]:
    """Arremessos que já têm resultado, mas ainda não têm tipo (anotados antes dos tipos)."""
    return [
        c for c in clips
        if c.label == LABEL_SHOT and c.outcome != OUTCOME_PENDING and not c.shot_type
        and (games is None or c.game_id in games)
    ]


def same_shot_twins(clips: Sequence[Clip], tolerance_frames: int = 15) -> Dict[str, List[str]]:
    """clip_id -> outros clipes shot do mesmo jogo com release a ±tolerance (troca de ID).

    O mesmo arremesso rotulado em dois tracks conta duas vezes no aproveitamento.
    """
    shots = [c for c in clips if c.label == LABEL_SHOT]
    twins: Dict[str, List[str]] = {}
    for i, a in enumerate(shots):
        for b in shots[i + 1:]:
            if a.game_id == b.game_id and abs(a.center_frame - b.center_frame) <= tolerance_frames:
                twins.setdefault(a.clip_id, []).append(b.clip_id)
                twins.setdefault(b.clip_id, []).append(a.clip_id)
    return twins


OUTCOME_FIELDS = ("outcome", "rim_frame", "shot_type", "outcome_annotator", "outcome_at")
LABEL_MERGE_FIELDS = ("label", "center_frame", "annotator", "labeled_at", "notes", "moment_marked")


@dataclass
class LabelMergeReport:
    """O que merge_labels fez com cada clipe da outra cópia."""
    added: List[str] = field(default_factory=list)        # clipe que não existia aqui (ex.: jogo novo)
    labeled: List[str] = field(default_factory=list)      # pendente aqui: rótulo copiado
    refined: List[str] = field(default_factory=list)      # no_shot aqui, rebound lá: vira rebound
    conflicts: List[str] = field(default_factory=list)    # rótulos diferentes: fica o daqui


def take_games(target: Sequence[Clip], source: Sequence[Clip], games: Sequence[str]) -> Tuple[List[Clip], Dict[str, Tuple[int, int]]]:
    """Troca os clipes dos `games` pelos da outra cópia, inteiros; os demais jogos ficam como estão.

    Serve para um jogo reanotado lá do zero (critério novo), em que o merge_labels
    manteria o rótulo antigo daqui. Devolve a lista nova e, por jogo, (saíram, entraram).
    """
    games = set(games)
    kept = [c for c in target if c.game_id not in games]
    taken = [replace(c) for c in source if c.game_id in games]
    counts = {g: (sum(c.game_id == g for c in target), sum(c.game_id == g for c in taken)) for g in sorted(games)}
    return kept + taken, counts


def merge_labels(target: List[Clip], source: Sequence[Clip], tolerance_frames: int = 15) -> LabelMergeReport:
    """Copia para target os clipes e rótulos de outra cópia do clips.csv, sem sobrescrever rótulos.

    Clipes que só existem na outra cópia entram inteiros, com o resultado. Os
    demais casam pela janela (clip_key), que não muda quando o release é ajustado.
    """
    report = LabelMergeReport()
    by_key = {clip_key(c): c for c in target}
    for theirs in source:
        ours = by_key.get(clip_key(theirs))
        if ours is None:
            near = find_nearby(target, theirs.game_id, theirs.track_id, theirs.center_frame, tolerance_frames)
            if near is None:
                copy = replace(theirs)
                target.append(copy)
                by_key[clip_key(copy)] = copy
                report.added.append(copy.clip_id)
            continue
        if _gains_moment(ours, theirs):
            names = report.refined
        elif theirs.label in (LABEL_PENDING, ours.label):
            continue
        elif ours.label == LABEL_PENDING:
            names = report.labeled
        elif (ours.label, theirs.label) == (LABEL_NO_SHOT, LABEL_REBOUND):
            names = report.refined
        else:
            report.conflicts.append(f"{ours.clip_id}: aqui {ours.label}, lá {theirs.label}")
            continue
        for name in LABEL_MERGE_FIELDS:
            setattr(ours, name, getattr(theirs, name))
        names.append(ours.clip_id)
    return report


def _gains_moment(ours: Clip, theirs: Clip) -> bool:
    """Mesmo rótulo, mas só a outra cópia marcou o instante (ex.: posse do rebote)."""
    return ours.label == theirs.label != LABEL_PENDING and theirs.moment_marked and not ours.moment_marked


@dataclass
class OutcomeMergeReport:
    """O que merge_outcomes fez com cada arremesso com resultado da outra cópia."""
    copied: List[str] = field(default_factory=list)       # pendente aqui: copiado
    moved: List[str] = field(default_factory=list)        # "origem -> destino": release diferente
    typed: List[str] = field(default_factory=list)        # mesmo resultado, sem tipo aqui: tipo copiado
    same: List[str] = field(default_factory=list)         # já igual aqui
    conflicts: List[str] = field(default_factory=list)    # diferente aqui: fica o daqui
    unmatched: List[str] = field(default_factory=list)    # nenhum clipe shot correspondente aqui


def merge_outcomes(
    target: Sequence[Clip], source: Sequence[Clip], tolerance_frames: int = 15
) -> OutcomeMergeReport:
    """Copia os resultados de outra cópia do clips.csv (anotada por outra pessoa) para target.

    Casa pelo clip_id; se o release foi ajustado numa das cópias, pelo mesmo
    jogo e track com release a ±tolerance_frames. Nunca sobrescreve um
    resultado que já existe em target: as divergências vão para conflicts.
    """
    report = OutcomeMergeReport()
    shots = [c for c in target if c.label == LABEL_SHOT]
    by_id = {c.clip_id: c for c in shots}
    for theirs in source:
        if theirs.label != LABEL_SHOT or theirs.outcome == OUTCOME_PENDING:
            continue
        ours = by_id.get(theirs.clip_id) or find_nearby(
            shots, theirs.game_id, theirs.track_id, theirs.center_frame, tolerance_frames)
        if ours is None:
            report.unmatched.append(theirs.clip_id)
        elif ours.outcome == OUTCOME_PENDING:
            # o frame do aro é absoluto no vídeo: não depende do release
            for name in OUTCOME_FIELDS:
                setattr(ours, name, getattr(theirs, name))
            if ours.clip_id == theirs.clip_id:
                report.copied.append(ours.clip_id)
            else:
                report.moved.append(f"{theirs.clip_id} -> {ours.clip_id}")
        elif ours.outcome == theirs.outcome and abs(ours.rim_frame - theirs.rim_frame) <= 3 \
                and (not ours.shot_type or not theirs.shot_type or ours.shot_type == theirs.shot_type):
            if not ours.shot_type and theirs.shot_type:
                ours.shot_type = theirs.shot_type
                report.typed.append(ours.clip_id)
            else:
                report.same.append(ours.clip_id)
        else:
            report.conflicts.append(
                f"{ours.clip_id}: aqui {ours.outcome}/{ours.rim_frame}/{ours.shot_type or '-'}, "
                f"lá {theirs.outcome}/{theirs.rim_frame}/{theirs.shot_type or '-'}")
    return report


@dataclass(frozen=True)
class MiningConfig:
    """Parâmetros do pré-anotador. Limiar abaixo do enter da regra (0.6) para ganhar recall."""
    score_threshold: float = 0.45
    prior_min_frames: int = 3            # frames (quase) seguidos com classe de arremesso
    prior_max_gap_frames: int = 5
    merge_window_s: float = 1.0          # candidatos do mesmo jogador mais próximos que isso viram um
    clip_before_s: float = 1.0
    clip_after_s: float = 1.0
    random_per_minute: float = 2.0       # negativos "fáceis" + arremessos que nenhuma fonte achou
    seed: int = 0


def mine_candidates(
    tracks: GameTracks, replay: ReplayResult, config: MiningConfig = MiningConfig()
) -> List[Clip]:
    """Gera candidatos (pendentes) a partir do replay da regra sobre o jogo."""
    fps = tracks.fps
    merge_frames = int(round(config.merge_window_s * fps))
    found: List[Clip] = []

    for track_id in np.unique(tracks.track_ids[replay.evaluated]):
        idxs = np.flatnonzero(replay.evaluated & (tracks.track_ids == track_id))
        idxs = idxs[np.argsort(tracks.frame_ids[idxs], kind="stable")]
        frames, scores = tracks.frame_ids[idxs], replay.scores[idxs]

        for peak in _score_peaks(frames, scores, config.score_threshold, merge_frames):
            found.append(_make_clip(tracks, int(track_id), int(frames[peak]),
                                    SOURCE_RULE, float(scores[peak]), config))

        is_prior = np.isin(tracks.class_ids[idxs], list(SHOOTING_CLASS_IDS))
        for center in _prior_runs(frames[is_prior], config.prior_min_frames,
                                  config.prior_max_gap_frames):
            score = float(scores[np.argmin(np.abs(frames - center))])
            found.append(_make_clip(tracks, int(track_id), center, SOURCE_PRIOR, score, config))

    clips = _merge_sources(found, merge_frames)
    clips.extend(_random_clips(tracks, replay, clips, merge_frames, config))
    return clips


def _score_peaks(frames: np.ndarray, scores: np.ndarray, threshold: float, merge_frames: int) -> List[int]:
    """Índice do pico de cada trecho contínuo com score >= threshold."""
    peaks: List[int] = []
    above = scores >= threshold
    i = 0
    while i < len(scores):
        if not above[i]:
            i += 1
            continue
        j = i
        while j + 1 < len(scores) and above[j + 1] and frames[j + 1] - frames[j] <= merge_frames:
            j += 1
        peak = i + int(np.argmax(scores[i:j + 1]))
        if peaks and frames[peak] - frames[peaks[-1]] <= merge_frames:
            if scores[peak] > scores[peaks[-1]]:
                peaks[-1] = peak
        else:
            peaks.append(peak)
        i = j + 1
    return peaks


def _prior_runs(prior_frames: np.ndarray, min_frames: int, max_gap: int) -> List[int]:
    """Frame central de cada sequência de detecções de arremesso longa o suficiente."""
    centers: List[int] = []
    if prior_frames.size == 0:
        return centers
    runs = np.split(prior_frames, np.flatnonzero(np.diff(prior_frames) > max_gap) + 1)
    for run in runs:
        if len(run) >= min_frames:
            centers.append(int(run[len(run) // 2]))
    return centers


def _merge_sources(clips: List[Clip], merge_frames: int) -> List[Clip]:
    """Une candidatos do mesmo jogador próximos no tempo; o pico da regra define o centro."""
    merged: List[Clip] = []
    for clip in sorted(clips, key=lambda c: (c.source != SOURCE_RULE, c.game_id, c.center_frame)):
        other = find_nearby(merged, clip.game_id, clip.track_id, clip.center_frame, merge_frames)
        if other is None:
            merged.append(clip)
        elif clip.source not in other.source.split("+"):
            other.source = f"{other.source}+{clip.source}"
    return merged


def _random_clips(
    tracks: GameTracks, replay: ReplayResult, taken: List[Clip], merge_frames: int,
    config: MiningConfig,
) -> List[Clip]:
    has_pose = ~np.isnan(tracks.keypoints[:, :, 0]).all(axis=1)
    pool = np.flatnonzero(replay.evaluated & has_pose)
    if pool.size == 0:
        return []
    minutes = (tracks.frame_ids.max() - tracks.frame_ids.min() + 1) / tracks.fps / 60.0
    wanted = int(round(config.random_per_minute * minutes))
    rng = np.random.default_rng(config.seed)

    sampled: List[Clip] = []
    for i in rng.permutation(pool):
        if len(sampled) >= wanted:
            break
        track_id, frame = int(tracks.track_ids[i]), int(tracks.frame_ids[i])
        if find_nearby(taken + sampled, tracks.game_id, track_id, frame, 2 * merge_frames):
            continue
        sampled.append(_make_clip(tracks, track_id, frame, SOURCE_RANDOM,
                                  float(replay.scores[i]), config))
    return sampled


def _make_clip(
    tracks: GameTracks, track_id: int, center: int, source: str, score: float, config: MiningConfig
) -> Clip:
    return Clip(
        game_id=tracks.game_id,
        track_id=track_id,
        center_frame=center,
        start_frame=max(0, center - int(round(config.clip_before_s * tracks.fps))),
        end_frame=center + int(round(config.clip_after_s * tracks.fps)),
        source=source,
        rule_score=round(score, 4),
    )
