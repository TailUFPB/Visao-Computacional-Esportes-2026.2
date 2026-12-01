from typing import Iterable, Optional

import cv2
import numpy as np

from .classes import REFEREE, TEAM_PLAYER_CLASS_IDS


class PreTrackFilter:
    """Decide quais detecções chegam ao rastreador.

    Tira de cena, antes da associação, o que só atrapalha o rastreamento:
    - pessoas com o pé fora da área de jogo (torcida, banco, reservas longe), que
      competem com os jogadores pelas mesmas trilhas;
    - caixas quase idênticas da mesma pessoa em classes diferentes, que viram
      duas trilhas. Fica a rotulada como árbitro, se houver; senão, a de maior
      confiança. (O detector raramente diz "árbitro"; quando diz, quase sempre
      acerta, e descartar esse rótulo derruba o recall de árbitro.)
    Bola, aro e demais classes passam sempre.

    Chamado com as caixas (N, 4), as confianças (N,) e os ids de classe de
    classes.py (N,); devolve a máscara booleana do que fica.
    """

    def __init__(
        self,
        play_area_px: np.ndarray,
        homography,
        duplicate_iou: float = 0.85,
        person_class_ids: Optional[Iterable[int]] = None,
    ):
        self.play_area = np.asarray(play_area_px, dtype=np.float32).reshape(-1, 1, 2)
        # matriz fixa, ou função que devolve a atual (None = sem homografia: ninguém é descartado pela posição)
        self._homography = homography if callable(homography) else None
        self.homography = None if callable(homography) else np.asarray(homography, dtype=np.float64)
        self.duplicate_iou = duplicate_iou
        self.person_class_ids = set(person_class_ids) if person_class_ids else set(TEAM_PLAYER_CLASS_IDS) | {REFEREE}

    def _inside_court(self, box: np.ndarray) -> bool:
        H = self._homography() if self._homography is not None else self.homography
        if H is None:
            return True
        foot = np.array([[[(box[0] + box[2]) / 2.0, box[3]]]], dtype=np.float64)
        point = cv2.perspectiveTransform(foot, np.asarray(H, dtype=np.float64)).reshape(2)
        return bool(np.all(np.isfinite(point))
                    and cv2.pointPolygonTest(self.play_area, (float(point[0]), float(point[1])), False) >= 0)

    @staticmethod
    def _iou(a: np.ndarray, b: np.ndarray) -> float:
        ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
        iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
        union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy
        return ix * iy / union if union > 0 else 0.0

    def __call__(self, boxes: np.ndarray, confidences: np.ndarray, class_ids: np.ndarray) -> np.ndarray:
        mask = np.ones(len(boxes), dtype=bool)
        kept_people = []
        people = [i for i in range(len(boxes)) if int(class_ids[i]) in self.person_class_ids]
        for i in sorted(people, key=lambda i: (int(class_ids[i]) == REFEREE, confidences[i]), reverse=True):
            if not self._inside_court(boxes[i]) or any(self._iou(boxes[i], boxes[j]) >= self.duplicate_iou for j in kept_people):
                mask[i] = False
            else:
                kept_people.append(i)
        return mask
