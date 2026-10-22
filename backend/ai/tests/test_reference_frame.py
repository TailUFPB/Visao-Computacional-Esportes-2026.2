"""Confere a extração do frame mediano (quadra sem jogadores) de um vídeo."""

import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from src.homography.reference_frame import (
    extract_median_frame,
    load_or_extract_reference_frame,
    sample_frame_indices,
)


def write_video_with_moving_player(path: Path, frame_count: int = 40) -> None:
    """Fundo cinza fixo com um quadrado branco atravessando a tela."""
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (160, 120))
    for index in range(frame_count):
        frame = np.full((120, 160, 3), 80, dtype=np.uint8)
        x = 4 * index % 140
        frame[50:70, x : x + 20] = 255
        writer.write(frame)
    writer.release()


class SampleFrameIndicesTest(unittest.TestCase):
    def test_spreads_samples_over_interval(self) -> None:
        indices = sample_frame_indices(300, 30.0, sample_count=5, start_seconds=2, end_seconds=6)
        self.assertEqual(indices[0], 60)
        self.assertEqual(indices[-1], 179)
        self.assertEqual(len(indices), 5)

    def test_never_returns_more_frames_than_interval(self) -> None:
        self.assertEqual(sample_frame_indices(3, 30.0, sample_count=30), [0, 1, 2])

    def test_rejects_empty_interval(self) -> None:
        with self.assertRaises(ValueError):
            sample_frame_indices(300, 30.0, start_seconds=20)


class ExtractMedianFrameTest(unittest.TestCase):
    def test_median_removes_moving_player(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            video = Path(directory) / "jogo.avi"
            write_video_with_moving_player(video)

            frame = extract_median_frame(video, sample_count=15)

            self.assertEqual(frame.shape, (120, 160, 3))
            # Sem o quadrado branco: tudo perto do cinza do fundo (tolerância do MJPG).
            self.assertLess(int(np.abs(frame.astype(int) - 80).max()), 12)

    def test_reuses_saved_frame_unless_refresh(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            video = Path(directory) / "jogo.avi"
            output = Path(directory) / "frames" / "jogo_median.png"
            write_video_with_moving_player(video)

            path, extracted = load_or_extract_reference_frame(video, output, sample_count=5)
            self.assertTrue(extracted)
            self.assertTrue(path.is_file())

            _, extracted = load_or_extract_reference_frame(video, output, sample_count=5)
            self.assertFalse(extracted)

            _, extracted = load_or_extract_reference_frame(
                video, output, sample_count=5, refresh=True
            )
            self.assertTrue(extracted)


if __name__ == "__main__":
    unittest.main()
