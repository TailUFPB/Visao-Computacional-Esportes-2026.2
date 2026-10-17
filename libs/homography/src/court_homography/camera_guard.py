"""Detecta quando a câmera saiu do enquadramento calibrado (corte, replay, zoom).

Experimento do Thiago (issue #20). Uma homografia fixa só vale enquanto a
câmera está na mesma posição; nas transmissões há cortes para replay e close.
O guarda registra cada frame contra o frame de referência usando pontos ORB
do piso e só libera a homografia depois de 3 frames compatíveis seguidos.
"""

from typing import Optional, Sequence, Tuple

import cv2
import numpy as np

MIN_MATCHES = 14
LOWE_RATIO = 0.72
MAX_REGISTRATION_ERROR_PX = 2.0
MAX_FLOOR_SHIFT_PX = 180.0
CONFIRM_FRAMES = 3


class CameraGuard:
    def __init__(self, reference: np.ndarray, floor_from: float = 0.40,
                 scoreboard: Optional[Tuple[float, float, float, float]] = (0.25, 0.85, 0.75, 0.93)):
        """`floor_from`: fração da altura onde começa o piso; `scoreboard`: (x1, y1, x2, y2) relativos a ignorar."""
        self.shape = reference.shape[:2]
        self.floor_from = floor_from
        self.scoreboard = scoreboard
        self.orb = cv2.ORB_create(nfeatures=2500, fastThreshold=10)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        self.kp, self.desc = self.orb.detectAndCompute(reference, self._mask(reference))
        self.good_streak = 0

    def _mask(self, image: np.ndarray, boxes: Sequence[Sequence[float]] = ()) -> np.ndarray:
        h, w = image.shape[:2]
        mask = np.zeros((h, w), np.uint8)
        mask[int(h * self.floor_from):, :] = 255
        if self.scoreboard:
            # o placar é fixo na tela, não na quadra: nunca registrar sobre ele
            x1, y1, x2, y2 = self.scoreboard
            mask[int(h * y1):int(h * y2), int(w * x1):int(w * x2)] = 0
        for box in boxes:  # jogadores se mexem: tirar as caixas do registro
            x1, y1, x2, y2 = box[:4]
            cv2.rectangle(mask, (max(0, int(x1) - 4), max(0, int(y1) - 4)),
                          (min(w - 1, int(x2) + 4), min(h - 1, int(y2) + 4)), 0, -1)
        return mask

    def estimate(self, image: np.ndarray, boxes: Sequence[Sequence[float]] = ()):
        """Devolve (H frame->referência ou None, info). `info["valid"]` diz se a câmera voltou ao lugar."""
        kp, desc = self.orb.detectAndCompute(image, self._mask(image, boxes))
        info = {"valid": False, "reason": "not_enough_floor_matches", "inliers": 0}
        if desc is None or self.desc is None:
            return self._failed(info)
        pairs = self.matcher.knnMatch(desc, self.desc, k=2)
        good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < LOWE_RATIO * p[1].distance]
        if len(good) < MIN_MATCHES:
            return self._failed(info)
        src = np.float32([kp[m.queryIdx].pt for m in good])
        dst = np.float32([self.kp[m.trainIdx].pt for m in good])
        H, ok = cv2.findHomography(src, dst, cv2.RANSAC, 3, maxIters=2000)
        if H is None:
            return self._failed(info)
        selected = ok.ravel().astype(bool)
        info["inliers"] = int(selected.sum())
        mapped = cv2.perspectiveTransform(src[selected, None, :], H)[:, 0, :]
        error = float(np.median(np.linalg.norm(mapped - dst[selected], axis=1)))
        info["median_registration_error_px"] = error

        height, width = self.shape
        probe = np.float32([[width * .35, height * .55], [width * .8, height * .5],
                            [width * .75, height * .8], [width * .3, height * .8]])
        moved = cv2.perspectiveTransform(probe[:, None, :], H)[:, 0, :]
        shift = float(np.max(np.linalg.norm(moved - probe, axis=1)))
        info["max_floor_shift_px"] = shift
        spread = np.ptp(src[selected], axis=0)
        if (info["inliers"] < MIN_MATCHES or error > MAX_REGISTRATION_ERROR_PX or shift > MAX_FLOOR_SHIFT_PX
                or spread[0] < width * .15 or spread[1] < height * .08):
            info["reason"] = "camera_view_not_compatible"
            return self._failed(info)
        self.good_streak += 1
        confirmed = self.good_streak >= CONFIRM_FRAMES
        info.update(valid=confirmed, reason="registered" if confirmed else "confirming_return")
        return H, info

    def _failed(self, info):
        self.good_streak = 0
        return None, info
