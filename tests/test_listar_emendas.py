import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Corte_videos"))

from listar_emendas import segment_starts  # noqa: E402


def test_cut_in_the_middle_starts_a_new_segment_where_the_first_piece_ends():
    # 100 s de bruto, corta de 10 a 40 -> sobram 10 s + 60 s
    assert segment_starts([(10.0, 40.0)], total_frames=2100, fps=30) == [0, 300]


def test_cut_at_the_beginning_does_not_create_an_empty_segment():
    assert segment_starts([(0.0, 5.0), (20.0, 30.0)], total_frames=1500, fps=30) == [0, 450]


def test_overlapping_and_unsorted_cuts_are_merged():
    assert segment_starts([(30.0, 50.0), (10.0, 35.0)], total_frames=900, fps=30) == [0, 300]


def test_video_shorter_than_the_pieces_before_the_last_one_is_rejected():
    # A planilha não corresponde a este vídeo limpo
    with pytest.raises(ValueError):
        segment_starts([(10.0, 40.0), (50.0, 60.0)], total_frames=500, fps=30)
