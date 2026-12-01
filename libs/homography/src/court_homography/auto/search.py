"""Acha a câmera do zero, sem clique.

1. Segmentos retos da máscara de linhas.
2. Orientação: sorteia zoom e inclinação; no piso desentortado, as linhas da
   quadra formam duas famílias perpendiculares. As orientações em que mais
   comprimento de linha obedece a isso vão adiante.
3. Posição e escala: duas retas paralelas da imagem são casadas com duas retas
   da quadra (dá a escala) e uma perpendicular com outra (dá o resto).
4. Descarta o impossível: pés fora da quadra, jogador de 3 m, aro longe do aro.
5. Nota de todas, refino das melhores, e a melhor contra a segunda melhor.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import cv2
import numpy as np

from . import court
from .camera import Camera, disagreement_m, floor_to_image, rotation
from .evidence import LineEvidence
from .observations import MIN_PEOPLE, SceneObservations, game_is_here, people_fit, rim_error_m

STRONG_RIM = 0.5
MAX_HEIGHT_LOG = 0.30
MIN_FEET_INSIDE = 0.5
DISTINCT_M = 1.0  # duas soluções que diferem mais que isso contam como rivais


@dataclass
class SearchResult:
    camera: Camera | None = None
    score: float = 0.0
    second: float = 0.0  # nota da melhor solução DIFERENTE desta
    n_hypotheses: int = 0
    candidates: list = field(default_factory=list)  # [(nota, params)] em ordem

    @property
    def margin(self) -> float:
        return self.score - self.second


def find_segments(ev: LineEvidence, limit: int = 90) -> tuple[np.ndarray, np.ndarray]:
    raw = cv2.HoughLinesP((ev.mask * 255).astype(np.uint8), 1, np.pi / 360, 45, minLineLength=45, maxLineGap=8)
    if raw is None:
        return np.zeros((0, 4)), np.zeros(0)
    lines = raw.reshape(-1, 4).astype(float)
    lengths = np.hypot(lines[:, 0] - lines[:, 2], lines[:, 1] - lines[:, 3])
    chosen = []
    for i in np.argsort(-lengths):
        a, d = lines[i], (lines[i, 2:] - lines[i, :2]) / lengths[i]
        mid, repeated = (a[:2] + a[2:]) / 2, False
        for j in chosen:
            dj = (lines[j, 2:] - lines[j, :2]) / lengths[j]
            rel = mid - lines[j, :2]
            if abs(d @ dj) > .998 and abs(rel @ np.array([-dj[1], dj[0]])) < 5 and -20 < rel @ dj < lengths[j] + 20:
                repeated = True
                break
        if not repeated:
            chosen.append(i)
        if len(chosen) >= limit:
            break
    return lines[chosen], lengths[chosen]


def _to_floor(segments, f, tilt, roll, size):
    """Segmentos no plano do chão de uma câmera a 1 m de altura olhando para +x."""
    R = rotation(np.array(0.), np.array(tilt), np.array(roll))
    rays = np.c_[(segments.reshape(-1, 2) - [size[0] / 2, size[1] / 2]) / f, np.ones(len(segments) * 2)] @ R
    ok = (rays[:, 2] > .03).reshape(-1, 2).all(1)
    return (rays[:, :2] / np.maximum(rays[:, 2:], .03)).reshape(-1, 2, 2), ok


def _orientations(segments, lengths, size, rng, samples: int, top: int):
    w = size[0]
    f = np.exp(rng.uniform(np.log(.45 * w), np.log(2.0 * w), samples))
    tilt, roll = rng.uniform(-.02, .75, samples), rng.normal(0, .012, samples)
    found = []
    for i in range(samples):
        g, ok = _to_floor(segments, f[i], tilt[i], roll[i], size)
        if ok.sum() < 6:
            continue
        d = g[:, 1] - g[:, 0]
        angle = np.arctan2(d[:, 1], d[:, 0])
        weight = np.where(ok, np.minimum(lengths, 300), 0)
        for k in rng.choice(len(segments), 3, p=weight / weight.sum()):
            theta = angle[k]
            off = (angle - theta + np.pi / 4) % (np.pi / 2) - np.pi / 4
            agree = np.exp(-.5 * (off / .02) ** 2) * weight
            same = np.abs(np.cos(angle - theta)) > .7
            a, b = agree[same].sum(), agree[~same].sum()
            found.append((min(a, b) + .5 * max(a, b), i, theta))
    found.sort(key=lambda r: -r[0])
    chosen, keys = [], np.zeros((0, 3))
    for _, i, theta in found:
        key = np.array([np.log(f[i]) * 3, tilt[i] * 12, (theta % (np.pi / 2)) * 12])
        if not len(keys) or (np.abs(keys - key).max(1) > .45).all():
            chosen.append((f[i], tilt[i], roll[i], theta))
            keys = np.vstack([keys, key])
        if len(chosen) >= top:
            break
    return chosen


def _positions(segments, lengths, size, orientations, rng, per: int) -> np.ndarray:
    xs, ys, out = court.LINES_X, court.LINES_Y, []
    for f, tilt, roll, theta in orientations:
        g, ok = _to_floor(segments, f, tilt, roll, size)
        d, mid = g[:, 1] - g[:, 0], g.mean(1)
        for quarter in range(4):
            t = theta + quarter * np.pi / 2
            ey = np.array([np.cos(t), np.sin(t)])
            ex = np.array([ey[1], -ey[0]])
            angle = np.arctan2(d @ ey, d @ ex)
            along_y = np.where(ok & (np.abs(np.sin(angle)) > np.cos(.06)))[0]
            along_x = np.where(ok & (np.abs(np.cos(angle)) > np.cos(.06)))[0]
            if len(along_y) < 2 or not len(along_x):
                continue
            py = lengths[along_y] / lengths[along_y].sum()
            px = lengths[along_x] / lengths[along_x].sum()
            i, j = rng.choice(along_y, per, p=py), rng.choice(along_y, per, p=py)
            k, k2 = rng.choice(along_x, per, p=px), rng.choice(along_x, per, p=px)
            u, v = rng.integers(0, 4, per), rng.integers(0, 4, per)
            u2, v2 = rng.integers(0, 3, per), rng.integers(0, 4, per)
            xi, xj, yk = mid[i] @ ex, mid[j] @ ex, mid[k] @ ey
            with np.errstate(all="ignore"):
                h = np.where(rng.random(per) < .5, (xs[u] - xs[v]) / (xi - xj),
                             (ys[u2] - ys[v2]) / (yk - mid[k2] @ ey))
            x, y = xs[u] - h * xi, ys[u2] - h * yk
            o = np.isfinite(h) & (h > 1.3) & (h < 15) & (np.abs(x - 7.5) < 30) & (np.abs(y - 5) < 35)
            n, yaw = int(o.sum()), np.arctan2(ey[0], ex[0])
            out.append(np.c_[np.full(n, f), x[o], y[o], h[o], np.full(n, yaw), np.full(n, tilt), np.full(n, roll)])
    return np.concatenate(out) if out else np.zeros((0, 7))


def _distinct(params, size, min_px: float, limit: int) -> list[int]:
    probe = np.array([[5.05, 9.95, 5.05, 9.95, 7.5], [0, 0, 5.8, 5.8, 8.3], [1.] * 5])
    z = np.einsum("nij,jk->nik", floor_to_image(params, size), probe)
    uv = (z[:, :2] / np.where(np.abs(z[:, 2:]) < .1, .1, z[:, 2:])).clip(-2000, 3000).reshape(len(params), -1)
    chosen: list[int] = []
    for i in range(len(params)):
        if not chosen or (np.abs(uv[chosen] - uv[i]).mean(1) > min_px).all():
            chosen.append(i)
        if len(chosen) >= limit:
            break
    return chosen


def _batched(fn, params, size=2000):
    return np.concatenate([fn(params[i:i + size]) for i in range(0, len(params), size)])


def _rank(ev, params, obs, sigma=3.0):
    """Nota das linhas, com bônus se o aro previsto cai no aro detectado."""
    score = ev.score(params, sigma=sigma)
    if len(obs.rims):
        err = rim_error_m(params, ev.size, obs.rims)
        score = score + .12 * np.exp(-.5 * (err / .25) ** 2)
    return score


def plausible(params, size, obs: SceneObservations, slack: float = 1.0) -> np.ndarray:
    params = np.atleast_2d(params)
    ok = np.ones(len(params), bool)
    standing = obs.standing(size[1])
    if len(standing) >= MIN_PEOPLE:
        height, inside, feet = people_fit(params, size, standing)
        ok &= (height < MAX_HEIGHT_LOG * slack) & (inside >= MIN_FEET_INSIDE / slack) & game_is_here(feet)
    return ok


def _teller(ev, notify, top: int = 6):
    def tell(stage, params, tested):
        if notify is None:
            return
        score = ev.score(params)
        keep = np.argsort(-score)[:top]
        notify(etapa=stage, testadas=int(tested), candidatas=[(float(score[i]), params[i].tolist()) for i in keep])
    return tell


def search_camera(image: np.ndarray, obs: SceneObservations | None = None, seed: int = 0, effort: float = 1.0,
                  evidence: LineEvidence | None = None, notify: Callable[..., None] | None = None) -> SearchResult:
    """`notify` só acompanha: recebe as melhores de cada etapa, com a mesma nota final. Não muda o resultado."""
    obs, rng = obs or SceneObservations(), np.random.default_rng(seed)
    if evidence is None:
        from .evidence import to_work
        work = to_work(image)
        evidence = LineEvidence(work, obs.ignore_mask(work.shape[:2]))
    ev = evidence
    segments, lengths = find_segments(ev)
    standing = obs.standing(ev.height)
    if len(standing) >= MIN_PEOPLE and len(segments):
        # linhas bem acima do pé mais distante são parede, não chão
        k = segments[:, [1, 3]].min(1) > np.percentile(standing[:, 2], 3) - 40
        segments, lengths = segments[k], lengths[k]
    if len(segments) < 6:
        return SearchResult()
    if notify is not None:
        notify(etapa="marcas", testadas=0, segmentos=segments.tolist(), candidatas=[])
    orientations = _orientations(segments, lengths, ev.size, rng, int(8000 * effort), int(110 * effort))
    P = _positions(segments, lengths, ev.size, orientations, rng, int(3000 * effort))
    n = len(P)
    if n:
        P = P[_batched(lambda p: plausible(p, ev.size, obs), P, 4000)]
    if not len(P):
        return SearchResult(n_hypotheses=n)
    S = _batched(lambda p: ev.score(p, sigma=7, step=4), P)
    order = np.argsort(-S)
    tell = _teller(ev, notify)
    tell("sorteio", P[order[:1]], n)
    c = P[order[:3000]][_distinct(P[order[:3000]], ev.size, 15, 110)]
    strong = obs.rims[obs.rims[:, 3] >= STRONG_RIM] if len(obs.rims) else obs.rims
    if len(strong):
        # metade das vagas para quem concorda com o aro; o resto fica livre, porque o
        # "aro" pode ser de outra quadra ou nem ser um aro
        near = order[rim_error_m(P[order], ev.size, strong) < 1.5][:2000]
        if len(near):
            c = np.concatenate([P[near][_distinct(P[near], ev.size, 15, 70)], c[:60]])
    tell("hipóteses", c, len(c))
    for spread in (1, .5, .25):
        groups = np.stack([np.r_[q[None], q + rng.normal(0, 1, (50, 7)) * spread
                                 * np.array([.06 * q[0], .3, .3, .15, .03, .02, .008])] for q in c])
        s = _batched(lambda p: ev.score(p, sigma=4 + 4 * spread, step=3), groups.reshape(-1, 7)).reshape(len(c), -1)
        c = groups[np.arange(len(c)), s.argmax(1)]
        c = c[np.argsort(-s.max(1))[:max(24, len(c) // 2)]]
        tell("aproximação", c, 51 * len(groups))
    # passada barata em todas; a cara só nas que ainda disputam
    rough = np.array([ev.refine(q, obs.rims, caps=(30, 12), max_evals=10) for q in c[:24]])
    tell("ajuste grosso", rough, len(rough))
    rough = rough[np.argsort(-ev.score(rough))[:10]]
    refined = np.array([ev.refine(q, obs.rims, caps=(12, 4), max_evals=20) for q in rough])
    refined = refined[plausible(refined, ev.size, obs, slack=1.15)]
    if not len(refined):
        return SearchResult(n_hypotheses=n)
    tell("ajuste fino", refined, len(refined))
    total, pure = _rank(ev, refined, obs), ev.score(refined)
    order = np.argsort(-total)
    best = Camera(refined[order[0]], ev.size)
    second = next((float(pure[i]) for i in order[1:] if disagreement_m(best, Camera(refined[i], ev.size)) > DISTINCT_M), 0.0)
    return SearchResult(best, float(pure[order[0]]), second, n,
                        [(float(pure[i]), refined[i]) for i in order[:6]])


def merge_results(results: list[SearchResult]) -> SearchResult:
    """Junta rodadas independentes: melhor solução e melhor rival entre todas."""
    pool = sorted((c for r in results for c in r.candidates), key=lambda c: -c[0])
    best_of = max((r for r in results if r.camera is not None), key=lambda r: r.score, default=None)
    if best_of is None:
        return SearchResult(n_hypotheses=sum(r.n_hypotheses for r in results))
    second = next((s for s, p in pool if s <= best_of.score
                   and disagreement_m(best_of.camera, Camera(p, best_of.camera.size)) > DISTINCT_M), 0.0)
    return SearchResult(best_of.camera, best_of.score, second, sum(r.n_hypotheses for r in results), pool[:8])


def refine_local(ev: LineEvidence, start: Camera, obs: SceneObservations | None = None, reach_m: float = 0.5,
                 seed: int = 0) -> tuple[Camera, float]:
    """Melhor câmera PERTO de uma conhecida. Nunca devolve uma pior que a inicial."""
    obs, rng = obs or SceneObservations(), np.random.default_rng(seed)
    spread = np.array([.04 * start.params[0], .8, .8, .35, .05, .03, .008]) * min(reach_m / .5, 2.0)
    base = start.params[None]
    for shrink in (1, .4, .15):
        z = np.concatenate([np.r_[q[None], q + rng.normal(0, 1, (900 // len(base), 7)) * spread * shrink] for q in base])
        z = z[np.argsort(-ev.score(z, sigma=4 + 5 * shrink, step=3))[:6]]
        base = z
    options = [start.params, ev.refine(start.params, obs.rims)] + [ev.refine(q, obs.rims) for q in base[:2]]
    options = np.array(options)
    total = _rank(ev, options, obs)
    ok = plausible(options, ev.size, obs, slack=1.3)
    ok &= np.array([disagreement_m(start, Camera(p, ev.size)) <= 2.5 * reach_m for p in options])
    ok[0] = True
    best = int(np.argmax(np.where(ok, total, -np.inf)))
    return Camera(options[best], ev.size), float(ev.score(options[best])[0])
