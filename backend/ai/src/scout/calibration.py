"""Reaproveitamento de calibração: só vale quando a câmera está no mesmo lugar.

Usar a calibração de outro enquadramento gera posições erradas sem nenhum erro aparente.
Por isso uma calibração candidata só é aceita se foi cadastrada para o canal e se os frames
do vídeo novo registram contra o frame em que ela foi feita.
"""

import json
import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .prepare import AI_ROOT

logger = logging.getLogger(__name__)

SAMPLE_FRAMES = 9
MIN_MATCHING_FRACTION = 0.6

FrameMatcher = Callable[[dict[str, Any], Path], bool]


@dataclass(frozen=True)
class CalibrationMatch:
    path: Path
    reprojection_error_m: float | None


def load_match(path: Path) -> CalibrationMatch:
    data = json.loads(path.read_text(encoding="utf-8"))
    return CalibrationMatch(path=path, reprojection_error_m=data.get("reprojection_error_m"))


def frames_match(calibration: dict[str, Any], video: Path) -> bool:
    """Confere o enquadramento com o CameraGuard, em frames espalhados pelo vídeo novo."""
    import cv2  # importados aqui para os testes do Scout não dependerem do OpenCV
    from court_homography import CameraGuard

    reference_video = AI_ROOT / calibration.get("video", "")
    if not reference_video.is_file():
        logger.info("Vídeo de referência da calibração não está nesta máquina: %s", reference_video)
        return False
    reference_capture = cv2.VideoCapture(str(reference_video))
    reference_capture.set(cv2.CAP_PROP_POS_FRAMES, calibration.get("frame", 0))
    has_reference, reference = reference_capture.read()
    reference_capture.release()
    if not has_reference:
        return False

    capture = cv2.VideoCapture(str(video))
    try:
        size = [int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))]
        if calibration.get("image_size") and calibration["image_size"] != size:
            return False
        total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        guard = CameraGuard(reference)
        matching = read = 0
        for index in range(SAMPLE_FRAMES):
            capture.set(cv2.CAP_PROP_POS_FRAMES, total * (index + 1) // (SAMPLE_FRAMES + 1))
            has_frame, frame = capture.read()
            if not has_frame:
                continue
            read += 1
            homography, _ = guard.estimate(frame)
            matching += homography is not None
    finally:
        capture.release()
    return read > 0 and matching / read >= MIN_MATCHING_FRACTION


def find_calibration(video: Path, candidates: Sequence[Path],
                     matcher: FrameMatcher = frames_match) -> CalibrationMatch | None:
    """A primeira calibração candidata cujo enquadramento confere com o vídeo, ou None."""
    for candidate in candidates:
        path = candidate if candidate.is_absolute() else AI_ROOT / candidate
        if not path.is_file():
            logger.warning("Calibração cadastrada não existe: %s", path)
            continue
        if matcher(json.loads(path.read_text(encoding="utf-8")), video):
            return load_match(path)
    return None
