"""Ciclo contínuo: achar, medir, trocar só se melhorar, desconfiar e se abster.

    PROCURANDO   sem câmera; buscas do zero em segundo plano
    AJUSTANDO    candidata achada; refina e confirma em vários frames
    TRAVADA      em uso; verificação em baixa frequência
    SUSPEITA     a verificação falhou ou houve corte; investiga antes de mexer
    INDISPONIVEL sem evidência; não emite metros e continua tentando, mais devagar

O trabalho pesado (busca, refino) roda num executor: `observe` só mede o
movimento, colhe resultados prontos e devolve a última homografia válida.
"""

from __future__ import annotations

from collections import deque
from concurrent.futures import Executor, Future
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Callable

import numpy as np

from .camera import Camera, camera_from_homography, disagreement_m
from .evidence import LineEvidence, quick_fit, to_work
from .motion import FrameMotion, KeyframeMemory
from .observations import SceneObservations, rim_error_m
from .quality import QualityReport, assess, judge, trusted_region
from .search import SearchResult, merge_results, refine_local, search_camera


class State(str, Enum):
    SEARCHING = "PROCURANDO"
    ADJUSTING = "AJUSTANDO"
    LOCKED = "TRAVADA"
    SUSPECT = "SUSPEITA"
    UNAVAILABLE = "INDISPONIVEL"


CAMERA_MOVING = "câmera em movimento: fora do modo de câmera parada"

# Só para acompanhar a busca (vídeo de demonstração): recebe cada leva de candidatas. Não muda o resultado.
_progress: Callable[[dict], None] | None = None


def set_progress(fn: Callable[[dict], None] | None) -> None:
    global _progress
    _progress = fn


@dataclass
class EngineConfig:
    fixed_camera: bool = True       # único modo suportado: câmera que se move perde a homografia até parar
    still_reach_px: float = 8.0     # câmera parada: deslocamento (imagem de 1280 px) tolerado para emitir
    still_drop_px: float = 20.0     # além disso a câmera saiu do lugar: descarta a homografia e espera parar
    still_s: float = 1.0            # sem movimento por este tempo = parada
    search_rounds: int = 4          # rodadas independentes por busca
    search_effort: float = 1.0
    clear_margin: float = 0.2       # vencedor folgado encerra a busca antes das outras rodadas
    check_interval_s: float = 1.0   # câmera parada e travada
    fast_check_interval_s: float = 0.4  # ajustando, suspeita ou câmera em movimento
    challenge_interval_s: float = 20.0  # busca do zero com a H travada, para achar rival melhor
    confirm_frames: int = 2
    max_adjust_checks: int = 5      # orçamento de refino antes de travar
    min_gain: float = 0.03          # melhora mínima da nota para trocar
    swap_confirmations: int = 3
    swap_cooldown_s: float = 8.0    # espera depois de uma troca; dobra a cada nova troca no mesmo plano
    confirm_tolerance_m: float = 0.4
    smooth_below_m: float = 0.5     # troca menor que isso é suavizada; maior muda de segmento
    smooth_s: float = 0.5
    occlusion_hold_s: float = 45.0
    rim_guard_m: float = 0.45       # aro fora do lugar por 2 detecções: segura a emissão
    slip_ratio: float = 0.65        # fração do encaixe rápido de referência abaixo da qual a projeção escorregou
    moving_reach_px: float = 25.0   # deslocamento desde a última verificação aceita; além disso não emite
    moving_hold_s: float = 1.2      # câmera em movimento sem verificação boa: para de emitir
    cut_grace_s: float = 1.0        # tempo só reconhecendo planos guardados depois do corte
    failed_searches_to_unavailable: int = 2
    search_backoff_s: float = 2.0
    background_every_s: float = 0.35
    background_frames: int = 9
    min_background: int = 5
    score_drop: float = 0.55        # fração da nota de travamento abaixo da qual suspeita


@dataclass
class EngineOutput:
    state: State
    homography: np.ndarray | None   # frame original -> metros; None = não use metros
    version: int                    # muda a cada troca de homografia
    segment: int                    # muda quando a posição no mapa pode saltar: interromper trajetórias
    timestamp: float
    verified_at: float              # última verificação boa
    reason: str
    quality: QualityReport | None = None
    camera: Camera | None = None
    region_m: np.ndarray | None = None  # área com marca confirmada; fora dela é extrapolação
    event: str | None = None


# ----------------------------------------------------------------- trabalhos pesados
def _background(frames: list[np.ndarray]) -> np.ndarray:
    return frames[0] if len(frames) == 1 else np.median(np.stack(frames), axis=0).astype(np.uint8)


def _prepare(frames, obs: SceneObservations):
    image = _background(frames)
    # no fundo mediano os jogadores já sumiram: mascarar só apagaria linhas boas
    mask_obs = obs if len(frames) == 1 else replace(obs, people=np.zeros((0, 4)))
    return image, LineEvidence(image, mask_obs.ignore_mask(image.shape[:2]))


@dataclass
class SearchJobResult:
    search: SearchResult
    quality: QualityReport | None
    incumbent: QualityReport | None  # nota da câmera em uso, na mesma imagem


def job_search(frames, obs: SceneObservations, seed: int, effort: float,
               incumbent: Camera | None = None) -> SearchJobResult:
    _, ev = _prepare(frames, obs)
    notify = None if _progress is None else lambda **info: _progress({"tipo": "busca", "rodada": seed, **info})
    r = search_camera(None, obs, seed, effort, evidence=ev, notify=notify)
    return SearchJobResult(r, None if r.camera is None else assess(ev, r.camera, obs, r.margin, len(frames) > 1),
                           None if incumbent is None else assess(ev, incumbent, obs, steady=len(frames) > 1))


@dataclass
class CheckResult:
    current: QualityReport
    camera: Camera
    quality: QualityReport
    shift_m: float
    region: np.ndarray


def job_check(frames, obs: SceneObservations, camera: Camera, reach_m: float, seed: int,
              margin: float = float("inf"), rival: Camera | None = None) -> CheckResult:
    """Mede a câmera atual e uma rival. Sem rival pendente, refina para criar uma."""
    _, ev = _prepare(frames, obs)
    current = assess(ev, camera, obs, margin, len(frames) > 1)
    new = rival if rival is not None else refine_local(ev, camera, obs, reach_m, seed)[0]
    if _progress is not None:
        _progress({"tipo": "ajuste", "atual": current.score, "candidatas": [(float(ev.score(new.params)[0]), new.params.tolist())]})
    return CheckResult(current, new, assess(ev, new, obs, margin, len(frames) > 1), disagreement_m(camera, new), trusted_region(ev, new))


class InlineExecutor(Executor):
    """Roda na hora, no mesmo processo. Para testes e para processar arquivo sem pressa."""

    def submit(self, fn, /, *args, **kwargs):
        f: Future = Future()
        try:
            f.set_result(fn(*args, **kwargs))
        except Exception as exc:  # devolvido a quem colher o resultado, como num executor real
            f.set_exception(exc)
        return f


@dataclass
class _Job:
    kind: str
    futures: list
    epoch: int
    acc: np.ndarray
    time: float
    frames: list
    obs: SceneObservations
    camera: Camera | None = None
    tag: str = ""

    @property
    def done(self) -> bool:
        return all(f.done() for f in self.futures)

    def results(self):
        return [f.result() for f in self.futures if f.done() and not f.cancelled() and f.exception() is None]

    def cancel(self) -> None:
        for f in self.futures:
            f.cancel()


def _best(results: list[SearchJobResult]) -> tuple[SearchResult, QualityReport | None]:
    merged = merge_results([r.search for r in results])
    if merged.camera is None:
        return merged, None
    owner = next(r for r in results if r.search.camera is merged.camera)
    return merged, judge(owner.quality, merged.margin)


@dataclass
class _Background:
    frames: deque = field(default_factory=deque)
    last: float = -1e9


class AutoHomographyEngine:
    def __init__(self, config: EngineConfig | None = None, executor: Executor | None = None,
                 initial: Camera | None = None, memory: KeyframeMemory | None = None):
        self.cfg, self.pool = config or EngineConfig(), executor or InlineExecutor()
        self.state, self.reason = State.SEARCHING, "início"
        self.version = self.segment = 0
        self.anchor: Camera | None = None          # câmera no instante `anchor_acc`
        self.anchor_acc = np.eye(3)
        self.trusted_acc = np.eye(3)
        self.home_acc = np.eye(3)                  # lugar da câmera quando a homografia foi conferida parada
        self.moving_since: float | None = None
        self.camera_moved = False
        self.acc, self.epoch = np.eye(3), 0
        self.motion, self.memory = FrameMotion(), memory or KeyframeMemory()
        self.lock_score, self.quality, self.region = 0.0, None, None
        self.candidate_score, self.margin = 0.0, float("inf")
        self.verified_at, self.state_since = -1e9, 0.0
        self.search_job: _Job | None = None
        self.check_job: _Job | None = None
        self.next_search = self.next_check = self.next_match = -1e9
        self.next_challenge = float("inf")
        self.confirms = self.adjust_checks = self.bad_checks = self.good_swaps = self.failed_searches = 0
        self.challenge_hits = self.rim_misses = self.slips = 0
        self.fit_reference: float | None = None
        self.rival: Camera | None = None  # candidata a substituir a atual, medida em frames seguidos
        self.no_swap_until, self.swap_wait = -1e9, 0.0
        self.seed = 0
        self.last_obs = SceneObservations()
        self.background = _Background()
        self.emitted: Camera | None = None
        self.blend: tuple[float, Camera] | None = None
        self.now, self.moving_until = 0.0, -1e9
        self.events: list[dict] = []
        self._event: str | None = None
        self._rims: deque = deque(maxlen=12)
        self._cached: tuple = (None, None)
        if initial is not None:
            self.anchor = initial
            self._to(State.ADJUSTING, "câmera inicial informada")

    # ------------------------------------------------------------------ utilidades
    def _to(self, state: State, reason: str) -> None:
        if state != self.state or reason != self.reason:
            self._event = f"{self.state.value} -> {state.value}: {reason}" if state != self.state else f"{state.value}: {reason}"
            self.events.append({"t": round(self.now, 2), "estado": state.value, "motivo": reason,
                                "versao": self.version, "segmento": self.segment,
                                "nota": None if self.quality is None else round(self.quality.score, 3)})
        if state != self.state:
            self.state_since = self.now
        self.state, self.reason = state, reason

    @property
    def moving(self) -> bool:
        return self.now < self.moving_until

    def _since_anchor(self) -> np.ndarray:
        return self.acc @ np.linalg.inv(self.anchor_acc)

    def _camera_now(self) -> Camera | None:
        if self.anchor is None:
            return None
        M = self._since_anchor()
        if np.allclose(M, np.eye(3), atol=1e-9):
            return self.anchor
        key = (id(self.anchor), M.tobytes())
        if self._cached[0] != key:
            self._cached = (key, self._propagate(M))
        return self._cached[1]

    def _propagate(self, M: np.ndarray) -> Camera | None:
        try:
            cam, err = camera_from_homography(self.anchor.image_to_court @ np.linalg.inv(M), self.anchor.size,
                                              start=self.anchor.params)
        except (ValueError, np.linalg.LinAlgError):
            return None
        return cam if err < 40 else None

    def _set_anchor(self, camera: Camera, acc: np.ndarray) -> None:
        self.anchor, self.anchor_acc = camera, acc.copy()

    def _snapshot(self, image, obs) -> tuple[list, SceneObservations]:
        bg = self.background.frames
        if len(bg) >= self.cfg.min_background and not self.moving:
            people = np.vstack([p for _, p in bg])
            if len(people) > 48:
                people = people[np.random.default_rng(len(people)).choice(len(people), 48, replace=False)]
            return [f for f, _ in bg], replace(obs, people=people, rims=self._rim_consensus(obs))
        return [image], obs

    def _rim_consensus(self, obs) -> np.ndarray:
        """Com a câmera parada, um aro visto em vários frames vale mais que o de um frame só."""
        every = [r for r in self._rims if len(r)]
        if not every:
            return obs.rims
        stacked, out = np.vstack(every), []
        while len(stacked):
            near = np.linalg.norm(stacked[:, :2] - stacked[np.argmax(stacked[:, 3]), :2], axis=1) < 15
            g = stacked[near]
            if len(g) >= 2:
                out.append([*np.median(g[:, :3], axis=0), float(min(0.95, g[:, 3].max() + 0.05 * (len(g) - 1)))])
            stacked = stacked[~near]
        return np.array(out).reshape(-1, 4) if out else obs.rims

    # -------------------------------------------------------------------- trabalhos
    def _submit_search(self, image, obs, tag="") -> None:
        frames, o = self._snapshot(image, obs)
        incumbent = self._camera_now() if tag == "desafio" else None
        futures = [self.pool.submit(job_search, frames, o, self.seed + i, self.cfg.search_effort, incumbent)
                   for i in range(self.cfg.search_rounds)]
        self.seed += self.cfg.search_rounds
        self.search_job = _Job("search", futures, self.epoch, self.acc.copy(), self.now, frames, o, tag=tag)

    def _submit_check(self, image, obs, camera, tag="") -> None:
        frames, o = self._snapshot(image, obs)
        reach = 0.8 if self.moving or tag == "memoria" else 0.4
        self.seed += 1
        rival = self.rival if self.state == State.LOCKED and not self.moving and not tag else None
        self.check_job = _Job("check", [self.pool.submit(job_check, frames, o, camera, reach, self.seed, self.margin, rival)],
                              self.epoch, self.acc.copy(), self.now, frames, o, camera, tag)
        self.next_check = self.now + (self.cfg.check_interval_s if self.state == State.LOCKED and not self.moving
                                      else self.cfg.fast_check_interval_s)

    # --------------------------------------------------------------------- observar
    def observe(self, image: np.ndarray, obs: SceneObservations | None = None, t: float = 0.0) -> EngineOutput:
        frame_size = (image.shape[1], image.shape[0])
        work = to_work(image)
        self.now, self._event = t, None
        if obs is not None:
            self.last_obs = obs
        obs_now = obs if obs is not None else self.last_obs
        self._track(work, obs_now)
        self._collect(work, obs_now)
        if obs is not None:
            self._rim_guard(obs)
        self._plan(work, obs_now)
        self._collect(work, obs_now)  # com executor imediato o resultado já está pronto
        self._slip_guard(work, obs_now)
        return self._emit(frame_size)

    def _track(self, work, obs) -> None:
        motion = self.motion.update(work, obs.people)
        if motion is None:
            pass
        elif motion.matrix is None:
            self._on_cut()
        elif not np.array_equal(motion.matrix, np.eye(3)):
            self.acc = motion.matrix @ self.acc
            self.acc /= self.acc[2, 2]
            if not self.moving:
                self.moving_since = self.now
            self.moving_until = self.now + (self.cfg.still_s if self.cfg.fixed_camera else 0.6)
            self.background.frames.clear()
            self._rims.clear()
            if self.cfg.fixed_camera:
                if self._travelled_px(self.home_acc) > self.cfg.still_drop_px:
                    self._on_camera_move()
                elif self.anchor is None and self.now - self.moving_since > 3 * self.cfg.still_s and not self.camera_moved:
                    self._on_camera_move()  # treme sem parar: não há fundo estável para medir
        if not self.moving and self.now - self.background.last >= self.cfg.background_every_s:
            self.background.frames.append((work, obs.people))
            self._rims.append(obs.rims)
            while len(self.background.frames) > self.cfg.background_frames:
                self.background.frames.popleft()
            self.background.last = self.now

    def _rim_guard(self, obs) -> None:
        """Conferência barata a cada detecção: o aro detectado está onde a câmera prevê?"""
        cam = self._camera_now()
        strong = obs.rims[obs.rims[:, 3] >= 0.5] if len(obs.rims) else obs.rims
        if cam is None or not len(strong) or np.isfinite(self.margin):
            return
        uv, _ = cam.rim()
        if not np.isfinite(uv).all() or (uv < 0).any() or (uv > np.array(cam.size)).any():
            return
        err = float(rim_error_m(cam.params, cam.size, strong)[0])
        # longe demais é outra cesta do ginásio, não erro de acompanhamento
        self.rim_misses = self.rim_misses + 1 if self.cfg.rim_guard_m < err < 2.5 else 0
        if self.rim_misses == 2:
            self.next_check = self.now

    def _slip_guard(self, work, obs) -> None:
        """Em movimento, a projeção ainda cai sobre as linhas? Compara com o encaixe logo após uma verificação."""
        cam = self._camera_now()
        if cam is None or self.state != State.LOCKED:
            self.fit_reference, self.slips = None, 0
            return
        if not self.moving and self.fit_reference is not None:
            self.slips = 0
            return
        fit, n = quick_fit(work, cam.params, obs.people)
        if n < 40:
            return
        if self.fit_reference is None or self.verified_at == self.now:
            # referência sobe na hora e desce devagar: um ajuste ruim não pode rebaixar a régua
            old = self.fit_reference if self.fit_reference is not None else fit
            self.fit_reference = max(fit, 0.9 * old)
        self.slips = self.slips + 1 if fit < self.cfg.slip_ratio * self.fit_reference else 0
        if self.slips == 3:
            self.next_check = self.now

    def _forget(self) -> None:
        """Larga a câmera atual e os trabalhos em andamento (são de outra vista)."""
        self.epoch += 1
        self.background.frames.clear()
        self._rims.clear()
        self.anchor, self.emitted, self.blend, self.region, self.rival = None, None, None, None, None
        self.confirms = self.adjust_checks = self.bad_checks = self.failed_searches = 0

    def _on_camera_move(self) -> None:
        self._forget()
        self.home_acc = self.trusted_acc = self.acc.copy()
        self.camera_moved = True
        self._to(State.UNAVAILABLE, CAMERA_MOVING)

    def _on_cut(self) -> None:
        self._forget()
        self.acc, self.trusted_acc, self.home_acc = np.eye(3), np.eye(3), np.eye(3)
        self.camera_moved = False
        self.next_match = self.now
        self.next_search = self.now + 0.4
        self.moving_until = -1e9
        self._to(State.SUSPECT, "corte de cena")
        self.state_since = self.now

    # ----------------------------------------------------------------------- planejar
    def _plan(self, work, obs) -> None:
        if self.cfg.fixed_camera and self.anchor is None:
            if self.moving:
                return
            if self.camera_moved:
                self.camera_moved = False
                self.next_search = self.next_match = self.now
                self._to(State.SEARCHING, "câmera parou")
        cam = self._camera_now()
        if cam is None and self.anchor is not None:
            self.anchor = None
            self._to(State.SEARCHING, "movimento levou a câmera para fora da quadra")
        # planos já conhecidos, depois de corte ou sem homografia
        if self.anchor is None and self.memory.items and self.check_job is None and self.now >= self.next_match:
            self.next_match = self.now + 0.3
            self._try_memory(work, obs)
        if self.anchor is None:
            if self.state == State.SUSPECT and self.now - self.state_since > self.cfg.cut_grace_s:
                self._to(State.SEARCHING, "plano novo depois do corte")
            enough = len(self.background.frames) >= self.cfg.min_background or not self.cfg.fixed_camera and (
                self.moving or self.now - self.state_since > 2.5)
            if self.search_job is None and self.now >= self.next_search and enough:
                self._submit_search(work, obs)
        elif self.check_job is None and self.now >= self.next_check:
            self._submit_check(work, obs, cam)
        if self.state == State.LOCKED and self.search_job is None and not self.moving and self.now >= self.next_challenge:
            self.next_challenge = self.now + self.cfg.challenge_interval_s
            self._submit_search(work, obs, tag="desafio")

    def _try_memory(self, work, obs) -> None:
        for _, M, camera in self.memory.match(work, obs.people)[:1]:
            try:
                cam, err = camera_from_homography(camera.image_to_court @ np.linalg.inv(M), camera.size, start=camera.params)
            except (ValueError, np.linalg.LinAlgError):
                continue
            if err < 25:
                self._submit_check(work, obs, cam, tag="memoria")

    # ------------------------------------------------------------------------ colher
    def _collect(self, work, obs) -> None:
        if self.check_job is not None and self.check_job.done:
            job, self.check_job = self.check_job, None
            if job.epoch == self.epoch:
                res = job.results()
                if res:
                    self._on_check(job, res[0], work, obs)
        job = self.search_job
        if job is None:
            return
        if job.epoch != self.epoch:  # houve corte: o resultado é de outra cena
            job.cancel()
            self.search_job = None
        elif job.done or self._clear_winner(job):
            job.cancel()
            self.search_job = None
            self._on_search(job)

    def _clear_winner(self, job: _Job) -> bool:
        """Com metade das rodadas prontas e um vencedor folgado, não espera as outras."""
        ready = job.results()
        if job.tag or len(ready) < max(1, len(job.futures) // 2):
            return False
        _, quality = _best(ready)
        return quality is not None and quality.accepted and quality.margin >= self.cfg.clear_margin

    def _on_search(self, job: _Job) -> None:
        results = job.results()
        result, quality = _best(results)
        if job.tag == "desafio":
            self._on_challenge(job, result, quality, results)
            return
        if self.anchor is not None:
            return  # outra via (memória) resolveu antes
        if quality is not None and quality.accepted:
            self._set_anchor(result.camera, job.acc)
            self.quality, self.candidate_score = quality, quality.score
            # a folga medida na busca só importa depois se um aro contradiz as linhas
            self.margin = quality.margin if quality.rim_denies else float("inf")
            self.confirms = self.adjust_checks = self.bad_checks = self.failed_searches = 0
            self.next_check = self.now
            self._to(State.ADJUSTING, f"candidata achada ({quality.reason})")
            return
        self.failed_searches += 1
        why = quality.reason if quality is not None else "nenhuma posição plausível"
        self.next_search = self.now + min(self.cfg.search_backoff_s * self.failed_searches, 6.0)
        if self.failed_searches >= self.cfg.failed_searches_to_unavailable:
            self._to(State.UNAVAILABLE, why)
        else:
            self._to(State.SEARCHING, why)

    def _on_challenge(self, job: _Job, result: SearchResult, quality, results) -> None:
        cam = self._camera_now()
        mine = next((r.incumbent for r in results if r.incumbent is not None), None)
        if cam is None or mine is None or quality is None or not quality.accepted or self.state != State.LOCKED:
            return
        if disagreement_m(cam, result.camera) < 0.8 or quality.score < mine.score + 2 * self.cfg.min_gain:
            self.challenge_hits = 0
            return
        self.challenge_hits += 1
        self.next_challenge = self.now  # confirma logo, em outro frame
        if self.challenge_hits >= 2:
            self.challenge_hits = 0
            self._set_anchor(result.camera, job.acc)
            self.quality, self.lock_score = quality, quality.score
            self.version += 1
            self.segment += 1
            self.next_challenge = self.now + self.cfg.challenge_interval_s
            self._to(State.LOCKED, f"rival melhor confirmada (nota {mine.score:.2f} -> {quality.score:.2f})")

    def _on_check(self, job: _Job, res: CheckResult, work, obs) -> None:
        if job.tag == "memoria":
            if self.anchor is None and res.quality.accepted:
                self._set_anchor(res.camera, job.acc)
                self._lock(res.quality, res.region, work, obs, "voltou a um plano conhecido", remember=False)
                self.trusted_acc = job.acc.copy()
            return
        if self.anchor is None:
            return
        if self.state == State.ADJUSTING:
            self._adjust(job, res, work, obs)
        else:
            self._watch(job, res, work, obs)

    def _adjust(self, job, res, work, obs) -> None:
        self.adjust_checks += 1
        gain = res.quality.score - res.current.score
        if res.quality.accepted and res.shift_m < self.cfg.confirm_tolerance_m * (2 if self.moving else 1):
            self.confirms += 1
            self.bad_checks = 0
            self._set_anchor(res.camera, job.acc)
            self.quality, self.region = res.quality, res.region
            converged = gain < self.cfg.min_gain or self.adjust_checks >= self.cfg.max_adjust_checks
            if self.confirms >= self.cfg.confirm_frames and converged:
                self._lock(res.quality, res.region, work, obs, "confirmada em vários frames")
                self.trusted_acc = job.acc.copy()  # a prova é do instante da foto, não de agora
            return
        if not res.quality.accepted and not res.quality.rim_blocks and res.shift_m < 0.8 \
                and res.quality.score >= 0.65 * self.candidate_score:
            # frame ruim (borrão, gente na frente): nem confirma, nem derruba
            if self.adjust_checks < 3 * self.cfg.max_adjust_checks:
                return
        self.bad_checks += 1
        self.confirms = 0
        if res.quality.accepted:  # boa, mas mudou muito: ainda não convergiu
            self._set_anchor(res.camera, job.acc)
        if self.bad_checks >= 2 or self.adjust_checks >= 3 * self.cfg.max_adjust_checks:
            self.anchor = None
            self.next_search = self.now
            self._to(State.SEARCHING, f"candidata não se confirmou ({res.quality.reason})")

    def _lock(self, quality, region, work, obs, reason, remember=True) -> None:
        self.quality, self.region, self.lock_score = quality, region, quality.score
        self.version += 1
        self.segment += 1
        self.verified_at, self.bad_checks, self.good_swaps = self.now, 0, 0
        self.trusted_acc, self.home_acc = self.acc.copy(), self.acc.copy()
        self.rival, self.no_swap_until, self.swap_wait = None, -1e9, 0.0
        self.next_challenge = self.now + 6.0
        self.emitted = self.blend = None
        if remember and not self.moving:
            self.memory.add(work, obs.people, self._camera_now(), quality.score)
        self._to(State.LOCKED, reason)

    def _watch(self, job, res, work, obs) -> None:
        moved = not np.allclose(job.acc @ np.linalg.inv(self.anchor_acc), np.eye(3), atol=1e-9)
        ok_now = res.current.accepted or res.current.score >= self.cfg.score_drop * self.lock_score
        rim_denies = res.current.rim_blocks
        gain = res.quality.score - res.current.score
        if moved:
            # câmera em movimento: a propagação acumula erro, a correção pequena entra na hora
            floor = self.cfg.score_drop * self.lock_score
            if res.quality.score >= floor and res.shift_m < 0.8 and not res.quality.rim_blocks:
                self._set_anchor(res.camera if gain > 0 else job.camera, job.acc)
                if not res.quality.accepted:
                    return  # acompanha, mas sem prova completa não renova a permissão de emitir
                self.trusted_acc = job.acc.copy()
                self._verified(res.quality, res.region, "acompanhando a câmera" if self.moving else "câmera parou; ajuste conferido")
                return
            self._bad(job, res, work, obs, static=False)
            return
        if not ok_now or rim_denies:
            self._bad(job, res, work, obs, static=True)
            return
        self._verified(res.current, res.region, "verificada")
        if res.current.accepted:
            self.trusted_acc = job.acc.copy()
        # a MESMA rival tem de vencer em frames diferentes, com evidência tão boa quanto a do
        # travamento: refazer o ajuste a cada frame perseguiria o ruído de quem passa na frente
        worthy = gain >= self.cfg.min_gain and res.quality.accepted and res.shift_m > 0.03 \
            and res.quality.score >= 0.95 * self.lock_score and self.now >= self.no_swap_until
        if worthy:
            self.good_swaps += 1
            self.rival = res.camera
            if self.good_swaps >= self.cfg.swap_confirmations:
                self.good_swaps, self.rival = 0, None
                self.swap_wait = min(max(self.cfg.swap_cooldown_s, 2 * self.swap_wait), 120.0)
                self.no_swap_until = self.now + self.swap_wait
                old = self._camera_now()
                self._set_anchor(res.camera, job.acc)
                self.version += 1
                if res.shift_m < self.cfg.smooth_below_m:
                    self.blend = (self.now, old)
                else:
                    self.segment += 1
                self.quality, self.lock_score = res.quality, res.quality.score
                if not self.moving:
                    self.memory.add(work, obs.people, self._camera_now(), res.quality.score, replace_last=True)
                self._to(State.LOCKED, f"troca: nota {res.current.score:.2f} -> {res.quality.score:.2f}, {res.shift_m:.2f} m")
        else:
            self.good_swaps, self.rival = 0, None

    def _verified(self, quality, region, reason) -> None:
        self.quality, self.region = quality, region
        self.verified_at, self.bad_checks = self.now, 0
        if not self.moving and quality.accepted:
            self.home_acc = self.acc.copy()  # vibração pequena, já conferida: não soma para sempre
        if self.state == State.SUSPECT:
            self._to(State.LOCKED, "evidência voltou")
        elif reason != "verificada" and reason != self.reason:
            self._to(State.LOCKED, reason)

    def _bad(self, job, res, work, obs, static: bool) -> None:
        self.bad_checks += 1
        if static:
            same_view = any(np.abs(M - np.eye(3))[:2, 2].max() < 12 for _, M, _ in self.memory.match(work, obs.people)) \
                if self.memory.items else True
            if same_view:
                self._to(State.SUSPECT, "oclusão ou luz: linhas cobertas, câmera parada")
                return
            if self.bad_checks >= 2:
                self._on_cut()
            else:
                self._to(State.SUSPECT, "linhas sumiram e o fundo mudou")
            return
        self._to(State.SUSPECT, f"zoom/pan: ajuste perdido ({res.quality.reason})")
        if self.bad_checks >= 3:
            self.anchor = None
            self.next_search = self.now
            self._to(State.SEARCHING, "ajuste perdido em zoom/pan")

    def _travelled_px(self, since: np.ndarray | None = None) -> float:
        """Quanto a imagem andou desde a última verificação aceita (ou desde `since`)."""
        M = self.acc @ np.linalg.inv(self.trusted_acc if since is None else since)
        c = np.array([[320, 360, 1], [960, 360, 1], [320, 650, 1], [960, 650, 1.]])
        q = c @ M.T
        return float(np.linalg.norm(q[:, :2] / q[:, 2:] - c[:, :2], axis=1).max())

    # ------------------------------------------------------------------------ emitir
    def _emit(self, frame_size) -> EngineOutput:
        H = cam = None
        if self.anchor is not None and self.state in (State.LOCKED, State.SUSPECT):
            stale = self.now - self.verified_at
            occluded = self.state == State.SUSPECT and self.reason.startswith("oclusão")
            limit = self.cfg.occlusion_hold_s if occluded or not self.moving and self.state == State.LOCKED else self.cfg.moving_hold_s
            usable = (self.state == State.LOCKED or occluded) and self.rim_misses < (1 if self.moving else 2) and self.slips < 3 \
                and self._travelled_px() <= self.cfg.moving_reach_px \
                and (not self.cfg.fixed_camera or self._travelled_px(self.home_acc) <= self.cfg.still_reach_px)
            if usable and stale <= limit:
                cam = self._camera_now()
            elif occluded and stale > limit:
                self.anchor = None
                self.next_search = self.now
                self._to(State.UNAVAILABLE, "oclusão longa demais")
        if cam is not None:
            if self.blend is not None:
                start, old = self.blend
                a = (self.now - start) / self.cfg.smooth_s
                if a >= 1 or self.moving:
                    self.blend = None
                else:
                    cam = Camera(old.params + max(a, 0.0) * _wrap(cam.params - old.params), cam.size)
            H = cam.homography_for(frame_size)
        self.emitted = cam
        return EngineOutput(self.state, H, self.version, self.segment, self.now, self.verified_at, self.reason,
                            self.quality if cam is not None or self.state == State.ADJUSTING else None, cam,
                            self.region if cam is not None else None, self._event)


def _wrap(delta: np.ndarray) -> np.ndarray:
    d = delta.copy()
    d[4] = (d[4] + np.pi) % (2 * np.pi) - np.pi
    return d
