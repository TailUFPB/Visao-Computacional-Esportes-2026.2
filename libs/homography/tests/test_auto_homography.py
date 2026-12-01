"""Homografia automática em cenas sintéticas: a câmera verdadeira é conhecida."""

from dataclasses import replace

import cv2
import numpy as np
import pytest

from court_homography.auto import (AutoHomographyEngine, Camera, EngineConfig, LineEvidence, SceneObservations, State,
                                   assess, refine_local, search_camera)
from court_homography.auto import court
from court_homography.auto.camera import camera_from_homography, disagreement_m, projection
from court_homography.auto.engine import InlineExecutor
from court_homography.auto.evidence import quick_fit
from court_homography.auto.motion import FrameMotion, KeyframeMemory
from court_homography.auto.observations import people_fit, rim_error_m
from court_homography.auto.quality import judge

SIZE = (1280, 720)
CAM = Camera(np.array([950., 16.0, -2.0, 3.4, np.radians(131), np.radians(10), 0.0]), SIZE)
CAM2 = Camera(np.array([850., 5.5, 20.4, 5.0, np.radians(279), np.radians(11), 0.005]), SIZE)


def render(camera: Camera, seed: int = 0, lines: bool = True) -> np.ndarray:
    """Piso azul com linhas brancas, parede texturizada e ruído."""
    rng, scene = np.random.default_rng(seed), np.random.default_rng(77)
    image = np.full((SIZE[1], SIZE[0], 3), (150, 110, 60), np.uint8)
    wall = cv2.resize(scene.integers(40, 200, (24, 64, 3), dtype=np.uint8), SIZE, interpolation=cv2.INTER_NEAREST)
    far = np.array([[x, y, 0] for x in (-60, 75) for y in (-60, 75)], float)
    horizon = int(np.nanmin(camera.project(np.r_[far, np.c_[camera.footprint(), np.zeros(len(camera.footprint()))]])[:, 1]))
    image[:max(horizon, 0)] = wall[:max(horizon, 0)]
    if lines:
        for pts, tangents, lengths in court.ELEMENTS.values():
            normal = np.c_[-tangents[:, 1], tangents[:, 0]] * 0.04
            along = tangents * lengths[:, None] / 2
            quad = np.stack([pts - along - normal, pts + along - normal, pts + along + normal, pts - along + normal], 1)
            for q in quad:
                uv = camera.project(np.c_[q, np.zeros(4)])
                if np.isfinite(uv).all() and np.abs(uv).max() < 5000:
                    cv2.fillPoly(image, [np.int32(np.round(uv * 16))], (240, 240, 240), cv2.LINE_AA, 4)
    noise = rng.normal(0, 3, image.shape)
    return np.clip(cv2.GaussianBlur(image, (0, 0), 0.7) + noise, 0, 255).astype(np.uint8)


def people_of(camera: Camera, n: int = 7, seed: int = 1, rim: bool = False) -> SceneObservations:
    rng, boxes = np.random.default_rng(seed), []
    for _ in range(400):
        x, y = rng.uniform(1, 14), rng.uniform(0.5, 10)
        foot, head = camera.project([[x, y, 0], [x, y, -1.8]])
        if not np.isfinite([foot, head]).all():
            continue
        h = foot[1] - head[1]
        if 20 < foot[0] < 1260 and head[1] > 10 and foot[1] < 700:
            boxes.append([foot[0] - h * .2, head[1], foot[0] + h * .2, foot[1]])
        if len(boxes) == n:
            break
    rims = np.zeros((0, 4))
    if rim:
        uv, px_per_m = camera.rim()
        rims = np.array([[uv[0], uv[1], 0.45 * px_per_m, 0.9]])
    return SceneObservations(np.array(boxes), rims)


def error_p95(found: Camera, truth: Camera) -> float:
    return disagreement_m(truth, found)


# ------------------------------------------------------------------ câmera
def test_camera_and_homography_are_consistent():
    pts = np.array([[5.05, 5.8, 0], [9.95, 0, 0], [7.5, 8.325, 0]])
    uv = CAM.project(pts)
    back = np.c_[uv, np.ones(3)] @ CAM.image_to_court.T
    assert np.allclose(back[:, :2] / back[:, 2:], pts[:, :2], atol=1e-6)
    big = CAM.homography_for((2560, 1440))
    b2 = np.c_[uv * 2, np.ones(3)] @ big.T
    assert np.allclose(b2[:, :2] / b2[:, 2:], pts[:, :2], atol=1e-6)


def test_camera_recovered_from_homography():
    cam, err = camera_from_homography(CAM.image_to_court, SIZE)
    assert err < 0.5 and error_p95(cam, CAM) < 0.02


def test_mirrored_homography_is_not_a_camera():
    mirrored = np.array([[-1, 0, 15], [0, 1, 0], [0, 0, 1.]]) @ CAM.image_to_court
    with pytest.raises(ValueError):
        _, err = camera_from_homography(mirrored, SIZE)
        if err > 20:
            raise ValueError("resíduo alto")


def test_rotation_is_orthonormal_and_batched():
    P = projection(np.stack([CAM.params, CAM2.params]), SIZE)
    assert P.shape == (2, 3, 4)
    assert np.allclose(P[1], projection(CAM2.params, SIZE)[0])


# --------------------------------------------------------------- evidência e nota
def test_true_camera_beats_shifted_ones():
    ev = LineEvidence(render(CAM))
    best = ev.score(CAM.params)[0]
    for k, d in ((1, .5), (1, -.5), (2, .5), (2, -.5)):
        p = CAM.params.copy()
        p[k] += d
        assert ev.score(p)[0] < 0.6 * best


def test_no_lines_gives_low_score_and_refusal():
    ev = LineEvidence(render(CAM, lines=False))
    q = assess(ev, CAM, people_of(CAM))
    assert not q.accepted and q.score < 0.2


def test_ignored_area_is_not_evidence():
    image = render(CAM)
    ev = LineEvidence(image, np.ones(image.shape[:2], np.uint8))
    assert ev.score(CAM.params)[0] <= 0


# ------------------------------------------------------------------- observações
def test_people_height_and_feet_reject_wrong_scale():
    standing = people_of(CAM).standing(720)
    h, inside, feet = people_fit(CAM.params[None], SIZE, standing)
    assert h[0] < 0.1 and inside[0] == 1
    tall = CAM.params.copy()
    tall[3] *= 2
    assert people_fit(tall[None], SIZE, standing)[0][0] > 0.4


def test_game_on_neighbour_court_is_refused():
    obs = people_of(CAM)
    moved = Camera(CAM.params + np.array([0, 9., 0, 0, 0, 0, 0]), SIZE)  # mesma vista, quadra 9 m ao lado
    q = assess(LineEvidence(render(moved)), moved, obs)
    assert not q.accepted


def test_rim_error_uses_nearest_rim_and_handles_absence():
    obs = people_of(CAM, rim=True)
    assert rim_error_m(CAM.params, SIZE, obs.rims)[0] < 1e-6
    assert np.isinf(rim_error_m(CAM.params, SIZE, np.zeros((0, 4)))[0])


def test_detections_are_converted_to_work_resolution():
    o = SceneObservations.from_detections([[200, 100, 300, 400, .9, 3], [10, 10, 30, 20, .8, 10], [0, 0, 5, 5, .2, 3]],
                                          (2560, 1440), {3}, 10)
    assert len(o.people) == 1 and np.allclose(o.people[0], [100, 50, 150, 200])
    assert len(o.rims) == 1 and np.allclose(o.rims[0, :3], [10, 7.5, 10])


# ------------------------------------------------------------------------- busca
@pytest.mark.parametrize("camera", [CAM, CAM2])
def test_search_finds_camera_from_scratch(camera):
    image, obs = render(camera), people_of(camera)
    results = [search_camera(image, obs, seed=s) for s in range(3)]
    best = max(results, key=lambda r: r.score)
    assert best.camera is not None
    assert error_p95(best.camera, camera) < 0.3
    assert assess(LineEvidence(image), best.camera, obs, best.margin).accepted


def test_search_abstains_without_court():
    r = search_camera(render(CAM, lines=False), people_of(CAM), seed=0)
    if r.camera is not None:
        assert not assess(LineEvidence(render(CAM, lines=False)), r.camera, people_of(CAM), r.margin).accepted


def test_detected_rim_vetoes_contradicting_camera():
    obs = people_of(CAM, rim=True)
    far = replace(obs, rims=obs.rims + np.array([[300, 0, 0, 0]]))
    q = assess(LineEvidence(render(CAM)), CAM, far, margin=0.1)
    assert not q.accepted and q.rim_denies
    assert not judge(q, 0.1).accepted
    assert judge(q, 0.4).accepted  # linhas muito claras vencem um aro de outra quadra


def test_low_margin_is_refused_and_rejudged():
    q = assess(LineEvidence(render(CAM)), CAM, people_of(CAM), margin=0.0)
    assert not q.accepted and "quase tão bem" in q.reason
    assert judge(q, 0.3).accepted


@pytest.mark.parametrize("meters", [0.25, 0.5])
def test_local_refine_recovers_perturbation(meters):
    ev = LineEvidence(render(CAM))
    start = CAM.params.copy()
    start[1] += meters
    start[2] -= meters / 2
    cam, score = refine_local(ev, Camera(start, SIZE), people_of(CAM))
    assert error_p95(cam, CAM) < 0.2
    assert score >= ev.score(start)[0]


# ----------------------------------------------------------------------- movimento
def test_motion_static_pan_and_cut():
    motion, base = FrameMotion(), render(CAM)
    assert motion.update(base) is None
    assert np.array_equal(motion.update(base).matrix, np.eye(3))
    moved = cv2.warpAffine(base, np.float32([[1, 0, 12], [0, 1, 0]]), SIZE)
    m = motion.update(moved).matrix
    assert abs(m[0, 2] - 12) < 1
    other = cv2.resize(np.random.default_rng(9).integers(0, 255, (45, 80, 3), dtype=np.uint8), SIZE)
    assert motion.update(other).matrix is None


def test_slow_drift_is_not_lost_in_noise():
    motion, base, total = FrameMotion(), render(CAM), np.eye(3)
    motion.update(base)
    for i in range(1, 41):
        frame = cv2.warpAffine(base, np.float32([[1, 0, i * 0.4], [0, 1, 0]]), SIZE)
        total = motion.update(frame).matrix @ total
    assert abs(total[0, 2] - 16) < 2.5


def test_memory_recognises_known_view_only():
    memory = KeyframeMemory()
    memory.add(render(CAM), (), CAM, 1.0)
    assert memory.match(render(CAM, seed=0), ())
    assert not memory.match(np.zeros((720, 1280, 3), np.uint8), ())


# -------------------------------------------------------------------------- motor
def run_engine(frames, obs, dt=0.2, **cfg):
    engine = AutoHomographyEngine(EngineConfig(search_rounds=2, search_effort=0.5, challenge_interval_s=1e9, **cfg), InlineExecutor())
    out = [engine.observe(f, o, i * dt) for i, (f, o) in enumerate(zip(frames, obs))]
    return engine, out


def test_engine_locks_and_emits_only_after_confirmation():
    frames = [render(CAM, seed=i) for i in range(16)]
    engine, out = run_engine(frames, [people_of(CAM, rim=True)] * 16)
    assert out[0].homography is None and out[0].state == State.SEARCHING
    assert out[-1].state == State.LOCKED and out[-1].version == 1
    assert error_p95(out[-1].camera, CAM) < 0.3
    states = [o.state for o in out]
    assert states.index(State.ADJUSTING) < states.index(State.LOCKED)
    assert all(o.homography is None for o in out if o.state == State.ADJUSTING)


def test_engine_never_emits_without_court():
    frames = [render(CAM, seed=i, lines=False) for i in range(14)]
    _, out = run_engine(frames, [people_of(CAM)] * 14, search_backoff_s=0.2)
    assert all(o.homography is None for o in out)
    assert out[-1].state == State.UNAVAILABLE


def test_engine_stops_on_cut_and_recovers_known_view():
    court_frame = render(CAM)
    other = cv2.resize(np.random.default_rng(3).integers(0, 255, (45, 80, 3), dtype=np.uint8), SIZE)
    frames = [court_frame] * 16 + [other] * 4 + [court_frame] * 8
    engine, out = run_engine(frames, [people_of(CAM, rim=True)] * 16 + [SceneObservations()] * 4
                             + [people_of(CAM, rim=True)] * 8)
    assert out[15].homography is not None
    assert all(o.homography is None for o in out[16:20])
    back = next(i for i, o in enumerate(out) if i >= 20 and o.homography is not None)
    assert (back - 20) * 0.2 <= 2.0
    assert out[back].segment > out[15].segment


def test_engine_keeps_homography_under_occlusion():
    frame, obs = render(CAM), people_of(CAM, rim=True)
    blocked = frame.copy()
    blocked[430:] = (90, 70, 60)  # alguém na frente da câmera; o resto da cena continua igual
    frames = [frame] * 16 + [blocked] * 6
    _, out = run_engine(frames, [obs] * 22)
    assert out[15].state == State.LOCKED
    for o in out[16:]:
        if o.homography is not None:
            assert error_p95(o.camera, CAM) < 0.3  # nunca recalibra para outro lugar
    assert out[-1].version == out[15].version


def test_engine_accepts_initial_camera_but_verifies_it():
    frames = [render(CAM, seed=i) for i in range(10)]
    engine = AutoHomographyEngine(EngineConfig(search_effort=0.5, challenge_interval_s=1e9), InlineExecutor(), initial=CAM)
    out = [engine.observe(f, people_of(CAM, rim=True), i * .5) for i, f in enumerate(frames)]
    assert out[0].homography is None and out[-1].state == State.LOCKED


def test_swaps_do_not_chase_noise():
    """Câmera parada: gente passando muda a nota a cada frame, mas a homografia não fica trocando."""
    rng, obs, frames = np.random.default_rng(5), people_of(CAM, rim=True), []
    for i in range(40):
        f = render(CAM, seed=i)
        for _ in range(4):
            x, y = int(rng.integers(0, 1200)), int(rng.integers(300, 600))
            cv2.rectangle(f, (x, y), (x + 50, y + 130), tuple(int(v) for v in rng.integers(0, 255, 3)), -1)
        frames.append(f)
    _, out = run_engine(frames, [obs] * 40, dt=0.5)
    locked = [o for o in out if o.homography is not None]
    assert locked and locked[-1].version <= 2
    assert max(error_p95(o.camera, CAM) for o in locked) < 0.35


def test_quick_fit_notices_slipped_projection():
    image = render(CAM)
    good, n = quick_fit(image, CAM.params)
    slipped = CAM.params.copy()
    slipped[4] += np.radians(1.2)
    bad, _ = quick_fit(image, slipped)
    assert n > 40 and good > 0.7 and bad < 0.65 * good


def test_fast_pan_stops_emission_until_verified_again():
    engine = AutoHomographyEngine(EngineConfig(search_effort=0.5, challenge_interval_s=1e9), InlineExecutor(), initial=CAM)
    frame, obs = render(CAM), people_of(CAM, rim=True)
    for i in range(8):
        out = engine.observe(frame, obs, i * .5)
    assert out.homography is not None
    engine.check_job = None
    engine.next_check = 1e9  # nenhuma verificação nova durante o pan
    for k in range(1, 5):
        moved = cv2.warpAffine(frame, np.float32([[1, 0, -14 * k], [0, 1, 0]]), SIZE)
        out = engine.observe(moved, None, 4 + k * .05)
    assert out.homography is None


# --------------------------------------------------------------- só câmera parada
def test_fixed_camera_drops_homography_when_camera_moves_and_recovers_when_it_stops():
    engine = AutoHomographyEngine(EngineConfig(search_effort=0.5, challenge_interval_s=1e9), InlineExecutor())
    frame, obs = render(CAM), people_of(CAM, rim=True)
    for i in range(16):
        out = engine.observe(frame, obs, i * .2)
    assert out.homography is not None
    moving = [cv2.warpAffine(frame, np.float32([[1, 0, -6 * k], [0, 1, 0]]), SIZE) for k in range(1, 9)]
    outs = [engine.observe(m, obs, 3.2 + k * .2) for k, m in enumerate(moving)]
    assert all(o.homography is None for o in outs[2:])
    assert outs[-1].state == State.UNAVAILABLE and "câmera em movimento" in outs[-1].reason
    back = [engine.observe(frame, obs, 5 + k * .2) for k in range(14)]
    assert back[0].homography is None                 # ainda se mexendo (voltou 48 px de uma vez)
    assert back[-1].homography is not None and back[-1].segment > out.segment
    assert error_p95(back[-1].camera, CAM) < 0.3


def test_fixed_camera_never_searches_while_moving():
    engine = AutoHomographyEngine(EngineConfig(search_rounds=1, search_effort=0.3), InlineExecutor())
    frame, obs = render(CAM), people_of(CAM, rim=True)
    for k in range(24):
        out = engine.observe(cv2.warpAffine(frame, np.float32([[1, 0, -4 * k], [0, 1, 0]]), SIZE), obs, k * .2)
        assert out.homography is None and out.state != State.ADJUSTING


def test_fixed_camera_tolerates_small_vibration():
    frame, obs, rng = render(CAM), people_of(CAM, rim=True), np.random.default_rng(1)
    shake = [cv2.warpAffine(frame, np.float32([[1, 0, rng.uniform(-2, 2)], [0, 1, rng.uniform(-2, 2)]]), SIZE) for _ in range(25)]
    _, out = run_engine([frame] * 16 + shake, [obs] * 41)
    assert np.mean([o.homography is not None for o in out[16:]]) > 0.9


def test_progress_follows_search_without_changing_it():
    from court_homography.auto import engine as eng
    image, obs, seen = render(CAM), people_of(CAM), []
    plain = eng.job_search([image], obs, 0, 0.3)
    eng.set_progress(seen.append)
    try:
        watched = eng.job_search([image], obs, 0, 0.3)
    finally:
        eng.set_progress(None)
    assert np.array_equal(plain.search.camera.params, watched.search.camera.params)
    assert {s["etapa"] for s in seen} >= {"sorteio", "hipóteses", "aproximação", "ajuste fino"}
