"""Movimento da câmera entre frames, corte de cena e volta ao mesmo plano."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

SMALL_W = 640
STATIC_PX = 0.6     # abaixo disso (na imagem de 640 px) é ruído, não movimento
MIN_TRACKED = 30
MIN_INLIER_RATIO = 0.45


def _small_gray(image: np.ndarray) -> np.ndarray:
    h, w = image.shape[:2]
    return cv2.cvtColor(cv2.resize(image, (SMALL_W, int(round(h * SMALL_W / w))), interpolation=cv2.INTER_AREA),
                        cv2.COLOR_BGR2GRAY)


def _people_mask(shape, people, work_width=1280):
    mask = np.full(shape, 255, np.uint8)
    s = shape[1] / work_width
    for x1, y1, x2, y2 in people:
        cv2.rectangle(mask, (int(x1 * s) - 3, int(y1 * s) - 3), (int(x2 * s) + 3, int(y2 * s) + 3), 0, -1)
    return mask


@dataclass
class Motion:
    matrix: np.ndarray | None  # frame anterior -> atual, em pixels da imagem de trabalho; None = corte
    shift_px: float            # deslocamento mediano, em pixels da imagem de 640
    inliers: int


class FrameMotion:
    """Fluxo óptico com homografia robusta (jogadores mascarados).

    Com a câmera parada a comparação é sempre contra o mesmo frame de
    referência: um pan muito lento soma até aparecer, em vez de sumir frame a
    frame dentro do ruído.
    """

    def __init__(self, refresh: int = 45):
        self.prev: np.ndarray | None = None
        self.points: np.ndarray | None = None
        self.refresh, self.age = refresh, 0

    def _set_reference(self, gray, people):
        self.prev, self.age = gray, 0
        self.points = cv2.goodFeaturesToTrack(gray, 350, 0.01, 9, mask=_people_mask(gray.shape, people))

    def update(self, image: np.ndarray, people=(), work_width: int = 1280) -> Motion | None:
        gray = _small_gray(image)
        if self.prev is None or self.prev.shape != gray.shape:
            first = self.prev is None
            self._set_reference(gray, people)
            return None if first else Motion(None, float("inf"), 0)
        motion = self._estimate(self.prev, gray, self.points, work_width)
        self.age += 1
        static = motion.matrix is not None and np.array_equal(motion.matrix, np.eye(3))
        if not static or self.age >= self.refresh:
            self._set_reference(gray, people)
        return motion

    @staticmethod
    def _estimate(prev, gray, pts, work_width):
        if pts is None or len(pts) < MIN_TRACKED:
            # sem textura (tela preta, vinheta): só é continuidade se a imagem não mudou
            same = float(np.abs(prev.astype(np.int16) - gray).mean()) < 2.0
            return Motion(np.eye(3) if same else None, 0.0, 0)
        # imagem praticamente idêntica: não mede "movimento" a partir de ruído
        nxt, ok, _ = cv2.calcOpticalFlowPyrLK(prev, gray, pts, None, winSize=(21, 21), maxLevel=4)
        back, ok2, _ = cv2.calcOpticalFlowPyrLK(gray, prev, nxt, None, winSize=(21, 21), maxLevel=4)
        good = (ok.ravel() == 1) & (ok2.ravel() == 1) & (np.linalg.norm((back - pts).reshape(-1, 2), axis=1) < 1.0)
        if good.sum() < max(MIN_TRACKED, 0.3 * len(pts)):
            return Motion(None, float("inf"), int(good.sum()))
        a, b = pts[good].reshape(-1, 2), nxt[good].reshape(-1, 2)
        H, inl = cv2.findHomography(a, b, cv2.RANSAC, 1.5, maxIters=1000)
        n = int(inl.sum()) if inl is not None else 0
        if H is None or n < MIN_TRACKED or n < MIN_INLIER_RATIO * good.sum():
            return Motion(None, float("inf"), n)
        shift = float(np.median(np.linalg.norm(b[inl.ravel() == 1] - a[inl.ravel() == 1], axis=1)))
        if shift < STATIC_PX and float(np.median(np.linalg.norm(b - a, axis=1))) < STATIC_PX:
            return Motion(np.eye(3), shift, n)
        s = work_width / SMALL_W
        return Motion(np.diag([s, s, 1]) @ H @ np.diag([1 / s, 1 / s, 1]), shift, n)


class KeyframeMemory:
    """Planos já calibrados: depois de um corte, reconhece se a câmera voltou a um deles."""

    def __init__(self, capacity: int = 8):
        self.capacity, self.items = capacity, []
        self.orb = cv2.ORB_create(1500, fastThreshold=8)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING)

    def _describe(self, image, people):
        gray = cv2.resize(image, (960, int(round(image.shape[0] * 960 / image.shape[1]))))
        mask = _people_mask(gray.shape[:2], people)
        mask[: int(gray.shape[0] * .05)] = 0
        mask[int(gray.shape[0] * .84):] = 0  # placar: fixo na tela, não na quadra
        return self.orb.detectAndCompute(cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY), mask)

    def add(self, image, people, camera, score: float, replace_last: bool = False) -> None:
        kp, desc = self._describe(image, people)
        if desc is None or len(kp) < 60:
            return
        item = (np.float32([k.pt for k in kp]) * (1280 / 960), desc, camera, score)
        if replace_last and self.items:
            self.items[-1] = item
        else:
            self.items.append(item)
        self.items = self.items[-self.capacity:]

    def match(self, image, people) -> list[tuple[int, np.ndarray, object]]:
        """[(inliers, matriz plano guardado -> frame, câmera guardada)], do melhor para o pior."""
        kp, desc = self._describe(image, people)
        if desc is None or len(kp) < 40:
            return []
        pts, out = np.float32([k.pt for k in kp]) * (1280 / 960), []
        for old, old_desc, camera, _ in self.items:
            pairs = self.matcher.knnMatch(old_desc, desc, k=2)
            good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < .75 * p[1].distance]
            if len(good) < 30:
                continue
            a, b = old[[m.queryIdx for m in good]], pts[[m.trainIdx for m in good]]
            H, inl = cv2.findHomography(a, b, cv2.RANSAC, 4, maxIters=2000)
            n = int(inl.sum()) if inl is not None else 0
            if H is None or n < 30 or n < .35 * len(good) or np.ptp(b[inl.ravel() == 1], axis=0)[0] < 350:
                continue
            out.append((n, H, camera))
        return sorted(out, key=lambda r: -r[0])
