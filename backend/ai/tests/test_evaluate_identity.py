import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from evaluate_identity import identity_metrics  # noqa: E402

A, B = (0, 0, 10, 10), (100, 0, 110, 10)


def test_one_id_per_person_for_the_whole_clip_is_perfect():
    gt = [{"claro_1": A, "escuro_1": B}] * 4
    pred = [{7: A, 8: B}] * 4
    result = identity_metrics(gt, pred, 0.5)
    assert result["idf1"] == 1.0
    assert result["trocas_de_id"] == 0
    assert result["ids_por_pessoa"] == {"claro_1": 1, "escuro_1": 1}
    assert result["ids_em_mais_de_uma_pessoa"] == 0


def test_track_broken_in_two_counts_one_switch_and_halves_idf1():
    gt = [{"claro_1": A}] * 10
    pred = [{1: A}] * 5 + [{2: A}] * 5
    result = identity_metrics(gt, pred, 0.5)
    assert result["trocas_de_id"] == 1
    assert result["ids_por_pessoa"] == {"claro_1": 2}
    assert result["idf1"] == pytest.approx(0.5)
    assert result["ids_em_mais_de_uma_pessoa"] == 0


def test_two_people_swapping_ids_is_reported_as_mixed_ids():
    gt = [{"claro_1": A, "escuro_1": B}] * 4
    pred = [{1: A, 2: B}] * 2 + [{2: A, 1: B}] * 2
    result = identity_metrics(gt, pred, 0.5)
    assert result["trocas_de_id"] == 2
    assert result["ids_em_mais_de_uma_pessoa"] == 2
    assert result["idf1"] == pytest.approx(0.5)


def test_missed_person_lowers_detection_recall_without_counting_a_switch():
    gt = [{"claro_1": A}] * 4
    pred = [{1: A}, {}, {}, {1: A}]
    result = identity_metrics(gt, pred, 0.5)
    assert result["recall_de_deteccao"] == 0.5
    assert result["trocas_de_id"] == 0
    assert result["idf1"] == pytest.approx(2 * 2 / (2 * 2 + 0 + 2))


def test_prediction_far_from_any_person_is_an_identity_false_positive():
    gt = [{"claro_1": A}] * 2
    pred = [{1: A, 9: B}] * 2
    result = identity_metrics(gt, pred, 0.5)
    assert result["idf1"] == pytest.approx(2 * 2 / (2 * 2 + 2 + 0))
