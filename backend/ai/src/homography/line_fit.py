"""Mede o quanto uma homografia encaixa nas linhas pintadas da quadra.

O erro nos pontos clicados não serve para medir precisão: a homografia é
calculada a partir desses mesmos pontos (com 4 pontos o erro é sempre zero).
Aqui a conferência é independente dos cliques: cada trecho das linhas do
template é projetado no frame, procuramos a linha branca mais próxima no chão e
levamos essa distância de volta para a quadra, em metros.

Só vale uma linha do chão com a mesma direção do trecho do desenho (com
tolerância). Mesmo assim, em frames com muita textura clara (árvores, prédios,
piso de pedra) há "linha" em todo lugar e uma homografia absurda ainda tiraria
nota boa. Por isso também medimos a nitidez: deslocar a quadra 50 cm precisa
piorar bem a nota. Num encaixe verdadeiro ela piora ~3x; em textura, quase não
muda, e o veredito vira AMBIGUO.

A nota é a mediana do erro sobre todos os trechos visíveis, contando como
erro infinito os trechos sem linha branca dentro do raio de busca. Sem isso, um
deslocamento grande descartaria as linhas perpendiculares a ele e sobrariam só
as paralelas, que "deslizam" sobre si mesmas com erro quase zero.

Limites: a linha mais próxima pode ser de outro esporte (pisos com marcações
sobrepostas, como na LPB), pessoas paradas cobrem linhas e algumas linhas do
template podem não estar pintadas no local. Por isso o resultado é uma
estimativa, e a mediana tolera esses casos enquanto forem minoria.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


# Classificação pela mediana do erro, em metros.
LINE_FIT_EXCELLENT_M = 0.10
LINE_FIT_ACCEPTABLE_M = 0.25
# Abaixo disso de trechos com linha encontrada, a nota não é confiável.
MIN_FOUND_FRACTION = 0.5
MIN_VISIBLE_SAMPLES = 50
# Frames maiores são reduzidos para a detecção (4K deixaria o top-hat lento e
# com escala errada); os resultados voltam para as coordenadas originais.
MAX_WORK_SIZE = 1280
# Direção: 12 faixas de 15 graus; um pixel de linha vale para as faixas a até
# ORIENTATION_TOLERANCE_DEG da sua direção.
ORIENTATION_BINS = 12
ORIENTATION_TOLERANCE_DEG = 20.0
# Nitidez: quanto a nota piora com a quadra deslocada SHARPNESS_SHIFT_M.
SHARPNESS_SHIFT_M = 0.5
MIN_SHARPNESS = 1.5


@dataclass
class LineFitResult:
    camera_points: np.ndarray  # (N, 2) trechos do template visíveis no frame
    errors_m: np.ndarray       # (N,) erro em metros; NaN onde não achou linha
    median_m: float       # mediana de todos os trechos (sem linha conta como infinito)
    p90_m: float          # percentil 90 só dos trechos com linha encontrada
    found_fraction: float
    # Mediana com a quadra deslocada / mediana atual (o pior caso dos 4 sentidos).
    sharpness: float = float("inf")

    @property
    def verdict(self) -> str:
        if len(self.camera_points) < MIN_VISIBLE_SAMPLES:
            return "SEM LINHAS"
        if self.found_fraction < MIN_FOUND_FRACTION or not np.isfinite(self.median_m):
            return "REVISAR"
        if self.median_m >= LINE_FIT_ACCEPTABLE_M:
            return "REVISAR"
        # Nota boa, mas que não muda com a quadra deslocada: textura, não encaixe.
        if self.sharpness < MIN_SHARPNESS:
            return "AMBIGUO"
        if self.median_m < LINE_FIT_EXCELLENT_M:
            return "EXCELENTE"
        return "BOM"

    def summary(self) -> dict:
        return {
            "median_m": round(self.median_m, 4) if np.isfinite(self.median_m) else None,
            "p90_m": round(self.p90_m, 4) if np.isfinite(self.p90_m) else None,
            "found_fraction": round(self.found_fraction, 3),
            "sharpness": round(self.sharpness, 2) if np.isfinite(self.sharpness) else None,
            "visible_samples": int(len(self.camera_points)),
            "verdict": self.verdict,
        }


def detect_line_pixels(frame: np.ndarray, ignore_bottom_fraction: float = 0.0) -> np.ndarray:
    """Máscara (0/1) de pixels de linha pintada: finos, claros e pouco saturados.

    O top-hat no brilho realça faixas estreitas mais claras que o entorno, o
    que separa as linhas de áreas claras grandes (piso cinza, paredes).
    """
    height, width = frame.shape[:2]
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    kernel_size = max(5, int(round(0.015 * max(height, width))) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_size, kernel_size))
    tophat = cv2.morphologyEx(hsv[:, :, 2], cv2.MORPH_TOPHAT, kernel)
    mask = ((tophat > 25) & (hsv[:, :, 1] < 90)).astype(np.uint8)
    if ignore_bottom_fraction > 0:
        mask[int(height * (1.0 - ignore_bottom_fraction)):, :] = 0
    return mask


def line_orientation(image: np.ndarray) -> np.ndarray:
    """Direção local das linhas, em radianos no intervalo [0, pi).

    Tensor de estrutura: o gradiente dominante é perpendicular à linha.
    """
    smooth = cv2.GaussianBlur(image.astype(np.float32), (0, 0), 1.0)
    gx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1, ksize=3)
    jxx = cv2.GaussianBlur(gx * gx, (0, 0), 2.5)
    jxy = cv2.GaussianBlur(gx * gy, (0, 0), 2.5)
    jyy = cv2.GaussianBlur(gy * gy, (0, 0), 2.5)
    gradient_angle = 0.5 * np.arctan2(2.0 * jxy, jxx - jyy)
    return np.mod(gradient_angle + np.pi / 2.0, np.pi)


def orientation_bin(angle: np.ndarray) -> np.ndarray:
    step = np.pi / ORIENTATION_BINS
    return np.round(np.mod(angle, np.pi) / step).astype(int) % ORIENTATION_BINS


def template_line_samples(template: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pixels brancos das linhas do template e a direção de cada um (unitária).

    Ignora o ponto vermelho da cesta.
    """
    white = np.all(template > 200, axis=2)
    ys, xs = np.nonzero(white)
    angle = line_orientation(white.astype(np.float32))
    a = angle[ys, xs]
    points = np.stack([xs, ys], axis=1).astype(np.float64)
    directions = np.stack([np.cos(a), np.sin(a)], axis=1).astype(np.float64)
    return points, directions


class LineFitScorer:
    """Pré-calcula as linhas do frame uma vez e pontua homografias rapidamente."""

    def __init__(
        self,
        frame: np.ndarray,
        template: np.ndarray,
        pixels_per_meter: float,
        ignore_bottom_fraction: float = 0.0,
        search_radius_px: float | None = None,
    ) -> None:
        self.pixels_per_meter = pixels_per_meter
        self.frame_height, self.frame_width = frame.shape[:2]
        self.visible_height = self.frame_height * (1.0 - ignore_bottom_fraction)
        self.template_points, self.template_directions = template_line_samples(template)

        # Tudo abaixo é no frame de trabalho (reduzido); raio e distâncias em px dele.
        self.work_scale = min(1.0, MAX_WORK_SIZE / max(self.frame_height, self.frame_width))
        work = frame
        if self.work_scale < 1.0:
            work = cv2.resize(
                frame, None, fx=self.work_scale, fy=self.work_scale,
                interpolation=cv2.INTER_AREA,
            )
        work_height, work_width = work.shape[:2]
        self.search_radius_px = search_radius_px or max(8.0, 0.04 * max(work_height, work_width))

        line_mask = detect_line_pixels(work, ignore_bottom_fraction).astype(bool)
        angle = line_orientation(line_mask.astype(np.float32))
        # Sem filtro de direção: usada nas etapas grossas do refinamento, onde a
        # bacia de atração maior importa mais que a seletividade.
        self.distance_any = cv2.distanceTransform(
            1 - line_mask.astype(np.uint8), cv2.DIST_L2, 5
        )

        # Uma transformada de distância por faixa de direção.
        self.distance: list[np.ndarray] = []
        self.labels: list[np.ndarray] = []
        self.label_to_xy: list[np.ndarray] = []
        tolerance = np.deg2rad(ORIENTATION_TOLERANCE_DEG)
        for index in range(ORIENTATION_BINS):
            center = index * np.pi / ORIENTATION_BINS
            difference = np.abs(np.mod(angle - center + np.pi / 2.0, np.pi) - np.pi / 2.0)
            mask = (line_mask & (difference <= tolerance)).astype(np.uint8)
            if not mask.any():
                self.distance.append(np.full(mask.shape, np.inf, dtype=np.float32))
                self.labels.append(np.zeros(mask.shape, dtype=np.int32))
                self.label_to_xy.append(np.zeros((1, 2)))
                continue
            distance, labels = cv2.distanceTransformWithLabels(
                1 - mask, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
            )
            ys, xs = np.nonzero(mask)
            label_to_xy = np.zeros((int(labels.max()) + 1, 2), dtype=np.float64)
            label_to_xy[labels[ys, xs]] = np.stack([xs, ys], axis=1)
            self.distance.append(distance)
            self.labels.append(labels)
            self.label_to_xy.append(label_to_xy)

    def project(self, template_to_camera: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Projeta os trechos do template: pontos na câmera, máscara de visíveis e faixa de direção."""
        camera = cv2.perspectiveTransform(
            self.template_points.reshape(-1, 1, 2), template_to_camera
        ).reshape(-1, 2)
        ahead = cv2.perspectiveTransform(
            (self.template_points + 2.0 * self.template_directions).reshape(-1, 1, 2),
            template_to_camera,
        ).reshape(-1, 2)
        delta = ahead - camera
        bins = orientation_bin(np.arctan2(delta[:, 1], delta[:, 0]))
        visible = (
            np.isfinite(camera).all(axis=1)
            & np.isfinite(ahead).all(axis=1)
            & (camera[:, 0] >= 0) & (camera[:, 0] <= self.frame_width - 1)
            & (camera[:, 1] >= 0) & (camera[:, 1] < self.visible_height)
        )
        return camera, visible, bins

    def score(self, camera_to_template: np.ndarray) -> LineFitResult:
        result = self._score(camera_to_template)
        if not np.isfinite(result.median_m) or result.median_m <= 0:
            return result
        shift = SHARPNESS_SHIFT_M * self.pixels_per_meter
        shifted = [
            self._score(
                np.array([[1.0, 0.0, dx], [0.0, 1.0, dy], [0.0, 0.0, 1.0]]) @ camera_to_template
            ).median_m
            for dx, dy in ((shift, 0.0), (-shift, 0.0), (0.0, shift), (0.0, -shift))
        ]
        result.sharpness = float(min(shifted) / result.median_m)
        return result

    def _score(self, camera_to_template: np.ndarray) -> LineFitResult:
        camera, visible, bins = self.project(np.linalg.inv(camera_to_template))
        camera, bins = camera[visible], bins[visible]
        template_points = self.template_points[visible]
        errors = np.full(len(camera), np.nan)
        if len(camera) == 0:
            return LineFitResult(camera, errors, float("inf"), float("inf"), 0.0)

        work = camera * self.work_scale
        work_height, work_width = self.distance[0].shape
        ix = np.clip(np.round(work[:, 0]).astype(int), 0, work_width - 1)
        iy = np.clip(np.round(work[:, 1]).astype(int), 0, work_height - 1)
        distance = np.full(len(camera), np.inf)
        nearest = np.zeros((len(camera), 2))
        for index in np.unique(bins):
            sel = bins == index
            distance[sel] = self.distance[index][iy[sel], ix[sel]]
            labels = self.labels[index][iy[sel], ix[sel]]
            nearest[sel] = self.label_to_xy[index][labels] / self.work_scale
        found = distance <= self.search_radius_px
        if not found.any():
            return LineFitResult(camera, errors, float("inf"), float("inf"), 0.0)
        back = cv2.perspectiveTransform(
            nearest[found].reshape(-1, 1, 2), camera_to_template
        ).reshape(-1, 2)
        errors[found] = (
            np.linalg.norm(back - template_points[found], axis=1) / self.pixels_per_meter
        )

        all_errors = np.where(found, errors, np.inf)
        return LineFitResult(
            camera_points=camera,
            errors_m=errors,
            median_m=float(np.median(all_errors)),
            p90_m=float(np.percentile(errors[found], 90)),
            found_fraction=float(found.mean()),
        )


def _sample_distance(distance: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Distância à linha mais próxima com interpolação bilinear (suave para o otimizador)."""
    map_x = points[:, 0].astype(np.float32).reshape(-1, 1)
    map_y = points[:, 1].astype(np.float32).reshape(-1, 1)
    return cv2.remap(distance, map_x, map_y, cv2.INTER_LINEAR).ravel()


@dataclass
class RefinementResult:
    camera_to_template: np.ndarray
    before: LineFitResult
    after: LineFitResult
    improved: bool


def refine_homography(
    scorer: LineFitScorer,
    camera_to_template: np.ndarray,
    template_corners: np.ndarray,
) -> RefinementResult:
    """Ajusta a homografia para as linhas do template caírem sobre as linhas do chão.

    Os parâmetros são as posições, na câmera, dos 4 cantos da quadra (8 números),
    o que mantém o problema bem condicionado mesmo com cantos fora da imagem.
    O custo é a distância (em px do frame de trabalho) de cada trecho de linha
    projetado até a linha branca mais próxima com a mesma direção, truncada, com perda robusta (Cauchy). Sem a
    perda robusta, os trechos de linhas que não estão pintadas no local (ex.: o
    limite de 11 m na LPB) dominam a soma e a solução não sai do lugar. Começa
    com um alcance largo para sair de erros grandes e termina com um alcance
    curto para não ser atraído por linhas de outros esportes.

    Funciona como refinamento: corrige erros de até cerca de 1 m a partir de uma
    posição aproximada. Uma busca global foi testada e descartada, porque bordas
    de arquibancada e outras estruturas também parecem linhas brancas.
    Só aceita o resultado se a nota em metros (mediana) melhorar.
    """
    from scipy.optimize import least_squares

    corners_template = np.asarray(template_corners, dtype=np.float32).reshape(4, 2)
    before = scorer.score(camera_to_template)
    corners_camera = cv2.perspectiveTransform(
        corners_template.reshape(-1, 1, 2), np.linalg.inv(camera_to_template)
    ).reshape(-1)

    def homography_from(params: np.ndarray) -> np.ndarray:
        return cv2.getPerspectiveTransform(
            params.reshape(4, 2).astype(np.float32), corners_template
        )

    def residuals(params: np.ndarray, cap: float, oriented: bool) -> np.ndarray:
        result = np.full(len(scorer.template_points), cap)
        try:
            template_to_camera = np.linalg.inv(homography_from(params))
        except (np.linalg.LinAlgError, cv2.error):
            return result
        camera, visible, bins = scorer.project(template_to_camera)
        work = camera * scorer.work_scale
        if not oriented:
            result[visible] = np.minimum(
                _sample_distance(scorer.distance_any, work[visible]), cap
            )
            return result
        for index in np.unique(bins[visible]):
            sel = visible & (bins == index)
            result[sel] = np.minimum(_sample_distance(scorer.distance[index], work[sel]), cap)
        return result

    params = corners_camera.astype(np.float64)
    radius = scorer.search_radius_px
    # Etapas grossas sem direção (bacia maior); a fina exige a mesma direção,
    # para não grudar em linhas cruzadas de outros esportes.
    for cap, oriented in ((2.0 * radius, False), (radius, False), (0.5 * radius, True)):
        solution = least_squares(
            residuals,
            params,
            args=(cap, oriented),
            method="trf",
            loss="cauchy",
            f_scale=2.0,
            diff_step=1e-3,
            max_nfev=300,
        )
        params = solution.x

    candidate = homography_from(params)
    after = scorer.score(candidate)
    improved = (
        np.isfinite(after.median_m)
        and (not np.isfinite(before.median_m) or after.median_m < before.median_m)
    )
    if not improved:
        return RefinementResult(camera_to_template, before, before, False)
    return RefinementResult(candidate / candidate[2, 2], before, after, True)
