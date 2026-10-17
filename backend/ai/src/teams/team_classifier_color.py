from __future__ import annotations

import pickle
from typing import List, Optional, Tuple

import cv2
import numpy as np
from sklearn.cluster import KMeans

from .base_team_classifier import BaseTeamClassifier


class TeamClassifierColor(BaseTeamClassifier):
    """Agrupa os uniformes em 2 times pela cor do tronco, no espaço Lab.

    Diferente do TeamClassifierHSV, usa também o brilho (canal L), então
    separa uniformes branco x preto. Não precisa de treino prévio: é ajustado
    por jogo com recortes do próprio vídeo (ver CourtTeamCalibrator).

    Após o fit, o time 0 é sempre o uniforme mais claro e o time 1 o mais escuro.

    Com `n_groups` > 2, as cores são agrupadas em `n_groups` e só os dois
    grupos com mais recortes viram times; os demais recebem -1 (sem time).
    Serve para quando a arbitragem é detectada como jogador: com 2 grupos, a
    cor do árbitro ocupa um deles e os dois times acabam misturados no outro.
    """

    def __init__(
        self,
        l_bins: int = 8,
        a_bins: int = 4,
        b_bins: int = 4,
        torso_band: Tuple[float, float] = (0.15, 0.55),
        random_state: int = 42,
        n_groups: int = 2,
    ):
        if n_groups < 2:
            raise ValueError("n_groups precisa ser pelo menos 2.")
        self.n_clusters = 2  # times
        self.n_groups = n_groups  # grupos de cor (times + arbitragem etc.)
        self.l_bins, self.a_bins, self.b_bins = l_bins, a_bins, b_bins
        self.torso_band = torso_band
        self.random_state = random_state
        self.kmeans: Optional[KMeans] = None
        self._cluster_to_team: Optional[np.ndarray] = None

    def _torso_pixels(self, crop: np.ndarray) -> np.ndarray:
        """Pixels do tronco que pertencem ao jogador (fundo zerado pela segmentação)."""
        h = crop.shape[0]
        y0, y1 = int(h * self.torso_band[0]), max(int(h * self.torso_band[1]), int(h * self.torso_band[0]) + 1)
        torso = crop[y0:y1]
        pixels = torso[np.any(torso > 0, axis=-1)]
        if len(pixels) < 20:  # segmentação ruim: usa o recorte inteiro
            pixels = crop[np.any(crop > 0, axis=-1)]
        return pixels

    def _extract_features(self, crops: List[np.ndarray]) -> np.ndarray:
        features = []
        for crop in crops:
            pixels = self._torso_pixels(crop)
            if len(pixels) == 0:
                features.append(np.zeros(self.l_bins * self.a_bins * self.b_bins, dtype=np.float32))
                continue
            lab = cv2.cvtColor(pixels.reshape(-1, 1, 3), cv2.COLOR_BGR2LAB).reshape(-1, 3)
            hist, _ = np.histogramdd(
                lab.astype(np.float32),
                bins=(self.l_bins, self.a_bins, self.b_bins),
                range=((0, 256), (0, 256), (0, 256)),
            )
            hist = hist.flatten() / max(hist.sum(), 1.0)
            features.append(np.sqrt(hist).astype(np.float32))  # Hellinger: distância euclidiana mais estável
        return np.array(features, dtype=np.float32)

    def fit(self, crops: List[np.ndarray]) -> None:
        if len(crops) < self.n_groups:
            raise ValueError("Número de recortes insuficiente para separar os times.")
        features = self._extract_features(crops)
        self.kmeans = KMeans(n_clusters=self.n_groups, random_state=self.random_state, n_init=10)
        labels = self.kmeans.fit_predict(features)

        # Os dois grupos com mais recortes são os times; o resto fica sem time
        team_clusters = np.argsort(np.bincount(labels, minlength=self.n_groups))[::-1][:self.n_clusters]

        # Ordena os times pelo brilho médio do tronco: time 0 = claro, time 1 = escuro
        brightness = []
        for cluster in team_clusters:
            values = [
                cv2.cvtColor(self._torso_pixels(c).reshape(-1, 1, 3), cv2.COLOR_BGR2LAB)[:, 0, 0].mean()
                for c, lab in zip(crops, labels) if lab == cluster and len(self._torso_pixels(c))
            ]
            brightness.append(np.mean(values) if values else 0.0)
        self._cluster_to_team = np.full(self.n_groups, -1, dtype=np.int32)
        self._cluster_to_team[team_clusters[np.argsort(brightness)[::-1]]] = np.arange(self.n_clusters)

    def predict_with_confidence(self, crops: List[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
        if self.kmeans is None:
            raise RuntimeError("TeamClassifierColor ainda não foi ajustado. Chame fit antes de predict.")
        if not crops:
            return np.array([], dtype=np.int32), np.array([], dtype=np.float32)

        distances = self.kmeans.transform(self._extract_features(crops))
        clusters = np.argmin(distances, axis=1)
        d_sorted = np.sort(distances, axis=1)
        # Confiança pela margem entre o cluster escolhido e o outro (0 = empate, 1 = certeza)
        confidences = (d_sorted[:, 1] - d_sorted[:, 0]) / np.maximum(d_sorted[:, 1] + d_sorted[:, 0], 1e-9)
        return self._cluster_to_team[clusters], confidences.astype(np.float32)

    def save(self, filepath: str) -> None:
        if self.kmeans is None:
            raise RuntimeError("Não há modelo ajustado para salvar.")
        with open(filepath, "wb") as f:
            pickle.dump({"kmeans": self.kmeans, "cluster_to_team": self._cluster_to_team}, f)

    def load(self, filepath: str) -> None:
        with open(filepath, "rb") as f:
            state = pickle.load(f)
        self.kmeans = state["kmeans"]
        self._cluster_to_team = state["cluster_to_team"]
