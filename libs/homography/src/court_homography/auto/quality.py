"""Autoavaliação: pode usar esta câmera? Se não, por quê?

A nota das linhas sozinha não basta (um piso com marcas de vários esportes tem
encaixes errados com nota razoável). A decisão junta provas independentes:
linhas, vários elementos da quadra, distância até o segundo melhor encaixe,
tamanho das pessoas, pés na quadra e o aro.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

from . import court
from .camera import Camera
from .evidence import LineEvidence
from .observations import MIN_PEOPLE, SceneObservations, game_is_here, people_fit, rim_error_m

# Limiares escolhidos SÓ com os vídeos de desenvolvimento (docs/modelos/homografia-automatica.md)
MIN_SCORE = 0.62            # sem aro para confirmar
MIN_SCORE_WITH_RIM = 0.55   # com o aro previsto no lugar do aro detectado
MIN_MARGIN = 0.06
MIN_ELEMENTS = 4
ELEMENT_MIN_PX = 60.0
ELEMENT_MIN_SUPPORT = 0.5
RIM_OK_M = 0.35
RIM_OK_MOVING_M = 0.45
RIM_BAD_M = 0.8
RIM_SURE = 0.75              # aro visto com muita certeza: exige concordância mais justa
RIM_BAD_SURE_M = 0.35
RIM_TRUST = 0.5
DENIED_MIN_MARGIN = 0.25    # linhas muito claras vencem um "aro" isolado que pode ser de outra quadra
RIM_CONFIRM = 0.3


@dataclass
class QualityReport:
    accepted: bool
    reason: str
    score: float
    margin: float
    elements: dict = field(default_factory=dict)
    supported: int = 0
    residual_median_m: float = float("nan")
    residual_p90_m: float = float("nan")
    rim_error_m: float = float("inf")
    people_height_error: float = float("nan")
    feet_inside: float = float("nan")
    game_here: bool = True
    n_people: int = 0
    visible_court: float = 0.0
    confirmed_by_rim: bool = False
    rim_denies: bool = False  # um aro detectado com segurança contradiz esta câmera
    rim_blocks: bool = False  # e as linhas não são claras o bastante para vencer essa contradição

    def to_dict(self) -> dict:
        d = asdict(self)
        return {k: (None if isinstance(v, float) and not np.isfinite(v) else round(v, 3) if isinstance(v, float) else v)
                for k, v in d.items()}


def assess(ev: LineEvidence, camera: Camera, obs: SceneObservations | None = None,
           margin: float = float("inf"), steady: bool = True) -> QualityReport:
    """`steady`: câmera parada. Em movimento, borrão e atraso deslocam o aro e a regra justa não vale."""
    obs = obs or SceneObservations()
    score, parts = ev.score(camera.params, detail=True)
    score = float(score[0])
    elements, supported = {}, 0
    for name, (w, on, contrast) in zip(court.NAMES, parts):
        if w[0] < ELEMENT_MIN_PX:
            continue
        elements[name] = {"px": round(float(w[0])), "apoio": round(float(on[0]), 2), "contraste": round(float(contrast[0]), 2)}
        supported += contrast[0] >= ELEMENT_MIN_SUPPORT
    med, p90 = ev.residual_m(camera.params)
    report = QualityReport(False, "", score, float(margin), elements, int(supported), med, p90)
    report.visible_court = len(camera.footprint()) / len(_court_grid())
    standing = obs.standing(ev.height)
    report.n_people = len(standing)
    if len(standing) >= MIN_PEOPLE:
        h, inside, feet = people_fit(camera.params[None], ev.size, standing)
        report.people_height_error, report.feet_inside = float(h[0]), float(inside[0])
        report.game_here = bool(game_is_here(feet)[0])
    confirmed = False
    if len(obs.rims):
        trusted, hints = obs.rims[obs.rims[:, 3] >= RIM_TRUST], obs.rims[obs.rims[:, 3] >= RIM_CONFIRM]
        report.rim_error_m = float(rim_error_m(camera.params, ev.size, hints)[0]) if len(hints) else float("inf")
        confirmed = report.rim_error_m <= (RIM_OK_M if steady else RIM_OK_MOVING_M)
        sure = obs.rims[obs.rims[:, 3] >= RIM_SURE] if steady else obs.rims[:0]
        far = float(rim_error_m(camera.params, ev.size, trusted)[0]) > RIM_BAD_M if len(trusted) else False
        off = float(rim_error_m(camera.params, ev.size, sure)[0]) > RIM_BAD_SURE_M if len(sure) else False
        if not confirmed and (far or off):
            report.rim_denies = True
    report.confirmed_by_rim = confirmed
    return judge(report, margin)


def judge(report: QualityReport, margin: float) -> QualityReport:
    """(Re)decide com outra margem, sem medir a imagem de novo."""
    confirmed = report.confirmed_by_rim
    report.margin, report.accepted = float(margin), False
    report.rim_blocks = report.rim_denies and not (
        report.score >= MIN_SCORE and np.isfinite(margin) and margin >= DENIED_MIN_MARGIN)
    if report.rim_blocks:
        report.reason = "aro previsto longe do aro detectado"
    elif report.visible_court < 0.15:
        report.reason = "pouca quadra visível"
    elif report.supported < MIN_ELEMENTS - int(confirmed):
        report.reason = f"só {report.supported} elementos da quadra com apoio"
    elif report.score < (MIN_SCORE_WITH_RIM if confirmed else MIN_SCORE):
        report.reason = "nota das linhas baixa"
    elif margin < (MIN_MARGIN / 2 if confirmed else MIN_MARGIN):
        report.reason = "outra posição explica a imagem quase tão bem"
    elif report.n_people >= MIN_PEOPLE and report.people_height_error > 0.38:
        report.reason = "tamanho das pessoas não combina"
    elif report.n_people >= MIN_PEOPLE and (report.feet_inside < 0.4 or not report.game_here):
        report.reason = "o jogo não acontece nesta quadra (pés fora)"
    else:
        report.accepted, report.reason = True, "aro e linhas concordam" if confirmed else "linhas concordam"
    return report


def _court_grid() -> np.ndarray:
    xs, ys = np.meshgrid(np.arange(0, 15 + 1e-6, .5), np.arange(0, 11 + 1e-6, .5))
    return np.c_[xs.ravel(), ys.ravel()]


def trusted_region(ev: LineEvidence, camera: Camera, min_support: float = 0.5) -> np.ndarray:
    """Polígono (metros) cercado por elementos com marca confirmada; fora dele é extrapolação."""
    import cv2
    _, parts = ev.score(camera.params, detail=True)
    good = [i for i, (w, _, c) in enumerate(parts) if w[0] >= ELEMENT_MIN_PX and c[0] >= min_support]
    uv = camera.project(np.c_[court.POINTS, np.zeros(len(court.POINTS))])
    seen = np.isfinite(uv).all(1) & (uv >= 0).all(1) & (uv < np.array(ev.size)).all(1)
    pts = court.POINTS[np.isin(court.ELEMENT_OF, good) & seen]
    if len(pts) < 3:
        return np.zeros((0, 2))
    return cv2.convexHull(pts.astype(np.float32)).reshape(-1, 2)
