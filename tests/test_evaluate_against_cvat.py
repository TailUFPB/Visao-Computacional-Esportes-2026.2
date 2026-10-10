import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from evaluate_against_cvat import PLAYER, REF, average_precision, evaluate, iou, match_frame  # noqa: E402


def pred(box, conf=0.9, kind=PLAYER, team=0):
    return {"box": box, "conf": conf, "kind": kind, "team": team}


def gt(box, kind=PLAYER, team=0):
    return {"box": box, "kind": kind, "team": team}


def test_iou_of_identical_disjoint_and_half_overlapping_boxes():
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0
    assert iou((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(1 / 3)


def test_each_annotation_matches_only_one_prediction():
    # Duas previsões em cima da mesma pessoa: só a mais confiante conta
    preds = [pred((0, 0, 10, 10), conf=0.6), pred((0, 0, 10, 10), conf=0.9)]
    pairs = match_frame(preds, [gt((0, 0, 10, 10))], 0.5)
    assert len(pairs) == 1 and pairs[0][0]["conf"] == 0.9


def test_average_precision_perfect_and_with_false_positive_first():
    assert average_precision([0.9, 0.8], [True, True], 2) == pytest.approx(1.0)
    # O falso positivo mais confiante derruba a precisão em todo o recall: 1/2 e 2/3
    assert average_precision([0.9, 0.8, 0.7], [False, True, True], 2) == pytest.approx(0.5 * 2 / 3 + 0.5 * 2 / 3)
    assert average_precision([], [], 3) == 0.0


def test_evaluate_counts_missed_extra_wrong_team_and_referee_as_player():
    annotations = {"a.jpg": [gt((0, 0, 10, 10), team=0), gt((20, 0, 30, 10), team=1),
                             gt((40, 0, 50, 10), team=0), gt((60, 0, 70, 10), kind=REF, team=-1)]}
    predictions = {"a.jpg": [pred((0, 0, 10, 10), team=0),             # certo
                             pred((20, 0, 30, 10), team=0),            # time trocado
                             pred((60, 0, 70, 10), team=0),            # árbitro previsto como jogador
                             pred((80, 0, 90, 10), team=1)]}           # ninguém ali
    result = evaluate(predictions, annotations, 0.5)

    assert result[PLAYER]["recall"] == pytest.approx(2 / 3)   # o terceiro jogador não foi detectado
    assert result[PLAYER]["precisao"] == pytest.approx(2 / 4)
    assert result[REF]["recall"] == 0.0
    assert result["pessoa"]["recall"] == pytest.approx(3 / 4)  # sem olhar a classe, o árbitro foi encontrado
    assert result["time"] == {"jogadores_encontrados": 2, "certo": 1, "errado": 1, "sem_time": 0, "acerto": 0.5}


def test_player_with_unknown_team_counts_for_detection_but_not_for_team_accuracy():
    # Só as pernas na borda da imagem: é jogador, mas não dá para saber o time
    annotations = {"a.jpg": [gt((0, 0, 10, 10), team=0), gt((20, 0, 30, 10), team=None)]}
    predictions = {"a.jpg": [pred((0, 0, 10, 10), team=0), pred((20, 0, 30, 10), team=1)]}

    result = evaluate(predictions, annotations, 0.5)

    assert result[PLAYER]["recall"] == 1.0
    assert result[PLAYER]["anotados_sem_time_visivel"] == 1
    assert result["time"]["jogadores_encontrados"] == 1 and result["time"]["acerto"] == 1.0
