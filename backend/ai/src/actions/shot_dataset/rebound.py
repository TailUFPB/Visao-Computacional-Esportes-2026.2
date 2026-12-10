"""Detector de rebote: candidatos, features de contexto e classificador.

Rebote = o jogador toma posse da bola depois de um arremesso de OUTRO
jogador. A pose sozinha confunde rebote com arremesso (os dois sobem com os
braços), então o modelo de rebote usa as 36 features de pose do
WindowFeatureBuilder mais o contexto do lance, calculado do cache do jogo:

- distância do jogador ao aro (rims.json), em alturas do box;
- frames desde o último evento do MODELO de arremesso de outro jogador.
  Usar o modelo, e não os rótulos, faz o treino ver o mesmo sinal que a
  produção vê;
- posse de bola segundo o detector (player-in-possession).

Filtro de custo, como o do punho no arremesso: sem arremesso de outro
jogador nos últimos gate_s segundos não há rebote, e o modelo nem roda.

Os candidatos a anotar vêm de mine_rebound_candidates: os jogadores mais
perto do aro de 0,5 a 4 s depois de cada arremesso rotulado que não foi cesta.

Rebote só existe depois de arremesso que ERROU (inclui bola no ar e toco).
Air ball é arremesso que errou: o rebote depois dele vale.
No 3x3, depois de uma cesta o outro time recebe a bola embaixo da cesta e
sai jogando: parece rebote (perto do aro, logo depois do arremesso), mas
é "não". suspicious_rebounds acha os rótulos que fogem dessa regra.
"""

import hashlib
import json
import numpy as np

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

from ...detectors.players.classes import PLAYER_CLASS_IDS, PLAYER_IN_POSSESSION
from ..base_shooting_classifier import BaseShootingClassifier
from ..learned_shooting_classifier import LearnedShootingClassifier, ShootingModelBundle
from ..pose_features import PoseFeatures
from ..shooting_state_manager import ShootingStateManager
from ..window_features import WindowFeatureBuilder
from .clips import LABEL_REBOUND, LABEL_SHOT, OUTCOME_MAKE, SOURCE_POST_SHOT, Clip, find_nearby
from .events import ShotEvent, detect_events
from .replay import replay_game
from .layout import ShotDatasetLayout
from .rims import RimPosition, RimTimeline, load_rims
from .tracks import GameTracks
from .window_cache import load_or_build_game_windows, score_shots

DEFAULT_REBOUND_MODEL_PATH = "models/rebound/rebound_gbm.joblib"
REBOUND_TARGET = "rebound"   # metadata["target"] do bundle

CONTEXT_FEATURES = (
    "rim_dist_min",        # menor distância ao aro na janela (alturas do box)
    "rim_dist_last",
    "rim_dy_last",         # (y do aro - topo do box) / altura: > 0 com a cabeça acima do aro
    "possession_frac",     # fração dos frames com player-in-possession
    "possession_last",     # player-in-possession no último frame (1/0)
    "frames_since_shot",   # desde o último arremesso de outro jogador (NaN sem nenhum)
    "shooter_dist",        # distância até quem arremessou, no frame do arremesso (alturas do box)
)


def games_with_rebounds(clips: Sequence[Clip], game_ids: Sequence[str]) -> List[str]:
    """Jogos com pelo menos um rebote de posse marcada, na ordem de game_ids.

    Um jogo sem rebote anotado não é um jogo sem rebote: as janelas dele
    viram negativos falsos no treino e os disparos, falsos positivos no
    limiar. Mesmo critério do require_moment=True do match_events.
    """
    marked = {c.game_id for c in clips if c.label == LABEL_REBOUND and c.moment_marked}
    return [g for g in game_ids if g in marked]


@dataclass(frozen=True)
class ReboundMiningConfig:
    min_after_s: float = 0.5     # mesma janela do rebound_review_queue
    max_after_s: float = 4.0
    max_players: int = 3         # os mais perto do aro (todos, sem aro marcado)


def mine_rebound_candidates(
    tracks: GameTracks, clips: Sequence[Clip], rim: Optional[RimTimeline],
    config: ReboundMiningConfig = ReboundMiningConfig(),
) -> List[Clip]:
    """Um clipe por jogador próximo do aro logo depois de cada arremesso rotulado do jogo.

    Arremesso marcado como cesta não gera candidato: depois dele não há
    rebote (ver o docstring do módulo). Sem resultado marcado ainda, gera.
    O clipe cobre de min_after_s a max_after_s depois do release; o anotador
    marca a posse (e), e esse frame vira o centro. Jogadores que já têm um
    clipe com centro nessa janela ficam de fora.
    """
    fps = tracks.fps
    is_player = np.isin(tracks.class_ids, list(PLAYER_CLASS_IDS)) & (tracks.track_ids >= 0)
    shots = [c for c in clips if c.game_id == tracks.game_id and c.label == LABEL_SHOT
             and c.outcome != OUTCOME_MAKE]
    taken: List[Clip] = [c for c in clips if c.game_id == tracks.game_id]
    found: List[Clip] = []

    for shot in sorted(shots, key=lambda c: c.center_frame):
        lo = shot.center_frame + int(round(config.min_after_s * fps))
        hi = shot.center_frame + int(round(config.max_after_s * fps))
        mask = is_player & (tracks.frame_ids >= lo) & (tracks.frame_ids <= hi) & (tracks.track_ids != shot.track_id)
        rim_now = rim.at(shot.center_frame) if rim is not None else None
        for track_id in _closest_tracks(tracks, np.flatnonzero(mask), rim_now, config.max_players):
            center = (lo + hi) // 2
            if find_nearby(taken + found, tracks.game_id, track_id, center, (hi - lo) // 2):
                continue
            found.append(Clip(game_id=tracks.game_id, track_id=track_id, center_frame=center,
                              start_frame=lo, end_frame=hi, source=SOURCE_POST_SHOT))
    return found


REBOUND_AFTER_MAKE = "depois de cesta"
REBOUND_WITHOUT_SHOT = "sem arremesso antes"
REBOUND_AUDIT_S = 5.0   # o mesmo gate do detector (ReboundContext.gate_s)


@dataclass(frozen=True)
class ReboundIssue:
    clip: Clip                  # o rebote rotulado
    reason: str                 # REBOUND_AFTER_MAKE ou REBOUND_WITHOUT_SHOT
    shot: Optional[Clip]        # o último arremesso antes dele (None sem nenhum)


def suspicious_rebounds(
    clips: Sequence[Clip], game_id: str, fps: float, window_s: float = REBOUND_AUDIT_S,
) -> List[ReboundIssue]:
    """Rebotes rotulados que fogem da regra "só depois de arremesso que errou".

    - depois de cesta: o último arremesso nos window_s anteriores foi cesta;
    - sem arremesso antes: nenhum arremesso rotulado nos window_s anteriores
      (o arremesso não foi marcado, ou não era rebote).
    Vale o arremesso de qualquer jogador, inclusive o do próprio (rebote do
    próprio arremesso). Arremesso sem resultado marcado não acusa nada.
    """
    window = int(round(window_s * fps))
    shots = [c for c in clips if c.game_id == game_id and c.label == LABEL_SHOT]
    issues = []
    rebounds = sorted((c for c in clips if c.game_id == game_id and c.label == LABEL_REBOUND),
                      key=lambda c: c.center_frame)
    for rebound in rebounds:
        last = last_shot_before(shots, rebound, window)
        if last is None:
            issues.append(ReboundIssue(rebound, REBOUND_WITHOUT_SHOT, None))
        elif last.outcome == OUTCOME_MAKE:
            issues.append(ReboundIssue(rebound, REBOUND_AFTER_MAKE, last))
    return issues


def last_shot_before(shots: Sequence[Clip], rebound: Clip, window_frames: int) -> Optional[Clip]:
    """O arremesso a que o rebote pertence: o último nos window_frames antes dele."""
    before = [s for s in shots if s.game_id == rebound.game_id
              and 0 < rebound.center_frame - s.center_frame <= window_frames]
    return max(before, key=lambda s: s.center_frame) if before else None


def rebound_after_shot(
    clips: Sequence[Clip], shot: Clip, fps: float, window_s: float = REBOUND_AUDIT_S,
) -> Optional[Clip]:
    """O primeiro rebote rotulado que pertence a este arremesso (ver last_shot_before), ou None.

    Rebote só existe depois de arremesso que errou: com um rebote logo
    depois, o --outcome já abre o arremesso marcando "errou".
    """
    window = int(round(window_s * fps))
    shots = [c for c in clips if c.game_id == shot.game_id and c.label == LABEL_SHOT]
    rebounds = sorted((c for c in clips if c.game_id == shot.game_id and c.label == LABEL_REBOUND
                       and 0 < c.center_frame - shot.center_frame <= window), key=lambda c: c.center_frame)
    for rebound in rebounds:
        if last_shot_before(shots, rebound, window) is shot:
            return rebound
    return None


def _closest_tracks(
    tracks: GameTracks, idxs: np.ndarray, rim: Optional[RimPosition], limit: int
) -> List[int]:
    ids = np.unique(tracks.track_ids[idxs])
    if rim is None:
        return [int(t) for t in ids]
    dist = _rim_distance(tracks.boxes[idxs], rim)
    best = {int(t): float(np.min(dist[tracks.track_ids[idxs] == t])) for t in ids}
    return sorted(best, key=best.get)[:limit]


def _box_height(boxes: np.ndarray) -> np.ndarray:
    return np.maximum(boxes[:, 3] - boxes[:, 1], 1.0)


def _rim_distance(boxes: np.ndarray, rim: RimPosition) -> np.ndarray:
    cx, cy = (boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2
    return np.hypot(cx - rim.x, cy - rim.y) / _box_height(boxes)


class ReboundContext:
    """Features de contexto (CONTEXT_FEATURES) de um jogo, por (track_id, frame final da janela)."""

    feature_names = list(CONTEXT_FEATURES)

    def __init__(
        self, tracks: GameTracks, shot_events: Sequence[ShotEvent], rim: Optional[RimTimeline],
        window_size: int, gate_s: float = 5.0,
    ):
        self.window_size = window_size
        self.gate_frames = int(round(gate_s * tracks.fps))
        self._rim = rim
        is_player = np.isin(tracks.class_ids, list(PLAYER_CLASS_IDS)) & (tracks.track_ids >= 0)
        self._by_track: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
        for track_id in np.unique(tracks.track_ids[is_player]):
            idxs = np.flatnonzero(is_player & (tracks.track_ids == track_id))
            idxs = idxs[np.argsort(tracks.frame_ids[idxs], kind="stable")]
            self._by_track[int(track_id)] = (tracks.frame_ids[idxs], idxs)
        self._boxes, self._classes = tracks.boxes, tracks.class_ids
        self._shots = sorted(shot_events, key=lambda e: e.frame_id)
        self._shot_frames = np.array([e.frame_id for e in self._shots], dtype=np.int64)
        self._shooter_box = {e: self._box_at(e.track_id, e.frame_id) for e in self._shots}

    def _box_at(self, track_id: int, frame: int) -> Optional[np.ndarray]:
        frames, idxs = self._by_track.get(track_id, (np.empty(0), np.empty(0, dtype=np.int64)))
        if len(frames) == 0:
            return None
        k = int(np.clip(np.searchsorted(frames, frame), 0, len(frames) - 1))
        return self._boxes[idxs[k]]

    def last_shot(self, track_id: int, frame: int) -> Optional[ShotEvent]:
        """Último arremesso de OUTRO jogador até frame, dentro do gate."""
        k = int(np.searchsorted(self._shot_frames, frame, side="right"))
        for event in reversed(self._shots[max(0, k - 8):k]):
            if frame - event.frame_id > self.gate_frames:
                return None
            if event.track_id != track_id:
                return event
        return None

    def in_gate(self, track_id: int, frame: int) -> bool:
        return self.last_shot(track_id, frame) is not None

    def features(self, track_id: int, frame: int) -> np.ndarray:
        out = np.full(len(CONTEXT_FEATURES), np.nan, dtype=np.float32)
        frames, idxs = self._by_track.get(track_id, (np.empty(0), np.empty(0, dtype=np.int64)))
        sel = idxs[(frames > frame - self.window_size) & (frames <= frame)]
        if len(sel):
            boxes, classes = self._boxes[sel], self._classes[sel]
            if self._rim is not None:
                rim = self._rim.at(frame)
                dist = _rim_distance(boxes, rim)
                out[0], out[1] = dist.min(), dist[-1]
                out[2] = (rim.y - boxes[-1, 1]) / _box_height(boxes[-1:])[0]
            out[3] = float(np.mean(classes == PLAYER_IN_POSSESSION))
            out[4] = float(classes[-1] == PLAYER_IN_POSSESSION)
        shot = self.last_shot(track_id, frame)
        if shot is not None:
            out[5] = frame - shot.frame_id
            shooter, me = self._shooter_box.get(shot), self._box_at(track_id, shot.frame_id)
            if shooter is not None and me is not None:
                gap = np.hypot(*(((shooter[:2] + shooter[2:]) - (me[:2] + me[2:])) / 2))
                out[6] = gap / max(float(me[3] - me[1]), 1.0)
        return out


class ReboundContextFactory:
    """WindowContext do treino: o ReboundContext de cada jogo (ver training.build_window_dataset)."""

    feature_names = list(CONTEXT_FEATURES)

    def __init__(self, shot_events: Dict[str, List[ShotEvent]], rims: Dict[str, RimTimeline], window_size: int):
        self.shot_events, self.rims, self.window_size = shot_events, rims, window_size
        self._cache: Dict[str, ReboundContext] = {}

    def context(self, tracks: GameTracks) -> ReboundContext:
        if tracks.game_id not in self._cache:
            self._cache[tracks.game_id] = ReboundContext(
                tracks, self.shot_events.get(tracks.game_id, []), self.rims.get(tracks.game_id), self.window_size,
            )
        return self._cache[tracks.game_id]

    def for_game(self, tracks: GameTracks):
        return self.context(tracks).features


class ReboundClassifier(BaseShootingClassifier):
    """GBM sobre pose + contexto. Precisa saber de qual jogador e frame é a janela.

    O ReboundStateManager informa (track_id, frame) antes de cada janela.
    Só classifica janelas completas, com pose suficiente e dentro do gate.
    """

    def __init__(
        self, model: Any, context: ReboundContext, min_window_frames: int,
        feature_builder: Optional[WindowFeatureBuilder] = None, min_valid_frames_in_window: int = 5,
    ):
        self.model, self.context = model, context
        self.min_window_frames = min_window_frames
        self.feature_builder = feature_builder or WindowFeatureBuilder()
        self.min_valid_frames_in_window = min_valid_frames_in_window
        self.position: Tuple[int, int] = (-1, -1)

    def score_frame(self, features: PoseFeatures) -> float:
        return 0.0   # rebote é um lance no tempo: sem janela, sem score

    def score_window(self, window: Sequence[PoseFeatures], detector_prior: Sequence[bool]) -> float:
        track_id, frame = self.position
        if len(window) < self.min_window_frames or not self.context.in_gate(track_id, frame):
            return 0.0
        if sum(f.valid for f in window) < self.min_valid_frames_in_window:
            return 0.0
        x = np.concatenate([self.feature_builder.build(window, detector_prior),
                            self.context.features(track_id, frame)])[np.newaxis, :]
        return float(self.model.predict_proba(x)[0, 1])


class ReboundHeuristicClassifier(ReboundClassifier):
    """Baseline sem treino: o detector vê o jogador com a bola logo depois do arremesso de outro.

    Score 1 quando o último frame da janela é player-in-possession, dentro do
    gate e a pelo menos min_after_s do arremesso (antes disso a bola ainda
    está no ar). É o que o modelo precisa superar.
    """

    def __init__(self, context: ReboundContext, min_window_frames: int, fps: float, min_after_s: float = 0.5):
        super().__init__(model=None, context=context, min_window_frames=min_window_frames)
        self.min_after_frames = int(round(min_after_s * fps))

    def score_window(self, window: Sequence[PoseFeatures], detector_prior: Sequence[bool]) -> float:
        track_id, frame = self.position
        if len(window) < self.min_window_frames or not self.context.in_gate(track_id, frame):
            return 0.0
        ctx = self.context.features(track_id, frame)
        since, possession = ctx[CONTEXT_FEATURES.index("frames_since_shot")], ctx[CONTEXT_FEATURES.index("possession_last")]
        return float(possession == 1.0 and since >= self.min_after_frames)


class ReboundStateManager(ShootingStateManager):
    """ShootingStateManager que passa (track_id, frame) ao ReboundClassifier antes de classificar."""

    classifier: ReboundClassifier

    def register_and_classify(
        self, track_id: int, features: PoseFeatures, detector_prior: bool, frame_id: int
    ) -> Tuple[bool, float]:
        self.classifier.position = (track_id, frame_id)
        return super().register_and_classify(track_id, features, detector_prior, frame_id)


def rebound_manager(
    classifier: ReboundClassifier, window_size: int,
    enter_score: float = 0.5, exit_score: float = 0.3, refractory_frames: int = 0,
) -> ReboundStateManager:
    return ReboundStateManager(classifier, window_size=window_size, enter_score=enter_score,
                               exit_score=exit_score, refractory_frames=refractory_frames)


def shot_model_events(
    tracks: GameTracks, bundle: ShootingModelBundle, min_crop_height_px: int = 64,
    layout: Optional[ShotDatasetLayout] = None,
) -> List[ShotEvent]:
    """Eventos do modelo de arremesso no jogo inteiro, no ponto de operação do bundle.

    Com o layout, usa o cache de janelas do jogo (window_cache) em vez do replay.
    """
    if layout is not None:
        LearnedShootingClassifier.from_bundle(bundle)       # mesma checagem das features do bundle
        windows = load_or_build_game_windows(layout, tracks.game_id, bundle.window_size, min_crop_height_px)
        replay = score_shots(windows, bundle.model)
    else:
        classifier = LearnedShootingClassifier.from_bundle(bundle)
        manager = ShootingStateManager(classifier, window_size=bundle.window_size)
        replay = replay_game(tracks, manager, min_crop_height_px=min_crop_height_px)
    return detect_events(tracks, replay, bundle.enter_score, bundle.exit_score,
                         refractory_frames=bundle.refractory_frames)


def build_context_factory(
    layout: ShotDatasetLayout, game_ids: Sequence[str], shot_model_path: Union[str, Path], window_size: int,
    cache_dir: Union[str, Path] = "outputs/rebound/shot_events", on_game: Optional[Callable[[int, int], None]] = None,
) -> ReboundContextFactory:
    """Eventos do modelo de arremesso (com cache) e aros de cada jogo, prontos para o contexto."""
    path = Path(shot_model_path)
    bundle = ShootingModelBundle.load(path)
    tag = f"{path.name}:{hashlib.sha256(path.read_bytes()).hexdigest()[:16]}"
    events: Dict[str, List[ShotEvent]] = {}
    for i, game_id in enumerate(game_ids, start=1):
        tracks = GameTracks.load(layout.tracks_path(game_id))
        events[game_id] = load_or_detect_shot_events(tracks, bundle, cache_dir, tag, layout)
        if on_game is not None:
            on_game(i, len(game_ids))
    return ReboundContextFactory(events, load_rims(layout.rims_json), window_size)


def load_or_detect_shot_events(
    tracks: GameTracks, bundle: ShootingModelBundle, cache_dir: Union[str, Path], model_tag: str,
    layout: Optional[ShotDatasetLayout] = None,
) -> List[ShotEvent]:
    """shot_model_events com cache em disco por jogo e por modelo (o replay leva minutos).

    Um arquivo com ``"fixed": true`` vale para qualquer modelo: são eventos de outra fonte
    (arremessos rotulados, detector pose + aro) usados como contexto no lugar do modelo.
    """
    path = Path(cache_dir) / f"{tracks.game_id}.json"
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("fixed") or data.get("model") == model_tag:
            return [ShotEvent(**e) for e in data["events"]]
    events = shot_model_events(tracks, bundle, layout=layout)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"model": model_tag, "events": [e.__dict__ for e in events]}
    path.write_text(json.dumps(payload) + "\n", encoding="utf-8")
    return events
