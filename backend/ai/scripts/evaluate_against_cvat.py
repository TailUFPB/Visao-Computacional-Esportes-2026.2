"""Compara o que o pipeline previu com a anotação corrigida no CVAT.

Entrada:
  - outputs/<video>/eval/predictions.jsonl (main_3x3.py --dump-every N)
  - anotação exportada do CVAT em "CVAT for images 1.1" (o .zip ou o annotations.xml)

Saída: recall, precisão e AP@IoU de jogador e de árbitro, mAP das duas classes
e acerto de time entre os jogadores encontrados.

Limite: as previsões vêm depois do corte de confiança do detector e do filtro
de quadra, então a curva precisão x recall é truncada e o AP sai menor do que
sairia com todas as detecções brutas.

Uso:
    python scripts/evaluate_against_cvat.py --eval-dir outputs/jogo/eval --annotations outputs/jogo/eval/cvat/export.zip
"""

import argparse
import json
import sys
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.detectors.players.classes import REFEREE, TEAM_PLAYER_CLASS_IDS  # noqa: E402

PLAYER, REF = "jogador", "arbitro"
# jogador_sem_time na anotação = jogador cujo time não dá para ver (ex.: só as pernas na borda):
# conta na detecção e fica fora do acerto de time
UNKNOWN_TEAM = None
GT_LABELS = {"jogador_claro": (PLAYER, 0), "jogador_escuro": (PLAYER, 1), "jogador_sem_time": (PLAYER, UNKNOWN_TEAM),
             "arbitro": (REF, -1)}

Box = Tuple[float, float, float, float]


def iou(a: Box, b: Box) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def match_frame(preds: List[dict], gts: List[dict], iou_threshold: float) -> List[Tuple[dict, dict]]:
    """Casa previsões e anotações do mesmo frame, da previsão mais confiante para a menos.

    Cada anotação casa com no máximo uma previsão. Devolve os pares (previsão, anotação).
    """
    pairs, used = [], set()
    for pred in sorted(preds, key=lambda p: -p["conf"]):
        best, best_score = None, 0.0
        for index, gt in enumerate(gts):
            overlap = iou(pred["box"], gt["box"])
            if index in used or overlap < iou_threshold:
                continue
            # Caixas quase idênticas (o detector às vezes duplica a pessoa em duas classes):
            # no empate, prefere a anotação da mesma classe da previsão
            score = overlap + (1e-6 if pred["kind"] == gt["kind"] else 0.0)
            if score > best_score:
                best, best_score = index, score
        if best is not None:
            used.add(best)
            pairs.append((pred, gts[best]))
    return pairs


def average_precision(confidences: List[float], is_true_positive: List[bool], n_gt: int) -> float:
    """Área sob a curva precisão x recall (todos os pontos, como no COCO/VOC2010+)."""
    if n_gt == 0 or not confidences:
        return 0.0
    order = np.argsort(-np.asarray(confidences))
    tp = np.cumsum(np.asarray(is_true_positive)[order])
    fp = np.cumsum(~np.asarray(is_true_positive)[order])
    recall = np.concatenate([[0.0], tp / n_gt, [tp[-1] / n_gt]])
    precision = np.concatenate([[1.0], tp / (tp + fp), [0.0]])
    precision = np.maximum.accumulate(precision[::-1])[::-1]
    return float(np.sum(np.diff(recall) * precision[1:]))


def load_predictions(path: Path) -> Dict[str, List[dict]]:
    frames = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        preds = []
        for det, team in zip(record["detections"], record["team_ids"]):
            class_id = int(det[5])
            if class_id == REFEREE:
                kind = REF
            elif class_id in TEAM_PLAYER_CLASS_IDS:
                kind = PLAYER
            else:
                continue
            preds.append({"box": tuple(det[:4]), "conf": det[4], "kind": kind, "team": team})
        frames[record["image"]] = preds
    return frames


def load_annotations(path: Path) -> Dict[str, List[dict]]:
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as archive:
            root = ET.fromstring(archive.read("annotations.xml"))
    else:
        root = ET.parse(path).getroot()
    frames = {}
    for image in root.iter("image"):
        gts = []
        for box in image.iter("box"):
            label = box.get("label")
            if label not in GT_LABELS:
                raise SystemExit(f"{image.get('name')}: rótulo '{label}' desconhecido. Esperado um de {sorted(GT_LABELS)}.")
            kind, team = GT_LABELS[label]
            gts.append({"box": tuple(float(box.get(k)) for k in ("xtl", "ytl", "xbr", "ybr")), "kind": kind, "team": team})
        frames[Path(image.get("name")).name] = gts
    return frames


def evaluate(predictions: Dict[str, List[dict]], annotations: Dict[str, List[dict]], iou_threshold: float) -> dict:
    result = {"frames": len(annotations)}
    for kind in (PLAYER, REF):
        confidences, hits, n_gt = [], [], 0
        for name, gts in annotations.items():
            kind_gts = [g for g in gts if g["kind"] == kind]
            kind_preds = [p for p in predictions.get(name, []) if p["kind"] == kind]
            matched = {id(p) for p, _ in match_frame(kind_preds, kind_gts, iou_threshold)}
            n_gt += len(kind_gts)
            confidences += [p["conf"] for p in kind_preds]
            hits += [id(p) in matched for p in kind_preds]
        tp = sum(hits)
        result[kind] = {
            "anotados": n_gt,
            "previstos": len(hits),
            "recall": tp / n_gt if n_gt else None,
            "precisao": tp / len(hits) if hits else None,
            "ap": average_precision(confidences, hits, n_gt),
        }
    result["map"] = float(np.mean([result[PLAYER]["ap"], result[REF]["ap"]]))

    # Pessoa em quadra, sem olhar a classe: mede o detector separado da confusão jogador x árbitro
    tp = n_gt = n_pred = 0
    team_right = team_wrong = team_none = 0
    for name, gts in annotations.items():
        preds = predictions.get(name, [])
        pairs = match_frame(preds, gts, iou_threshold)
        tp, n_gt, n_pred = tp + len(pairs), n_gt + len(gts), n_pred + len(preds)
        for pred, gt in pairs:
            if gt["kind"] != PLAYER or gt["team"] is UNKNOWN_TEAM:
                continue
            if pred["kind"] != PLAYER or pred["team"] < 0:
                team_none += 1
            elif pred["team"] == gt["team"]:
                team_right += 1
            else:
                team_wrong += 1
    result["pessoa"] = {"anotados": n_gt, "previstos": n_pred,
                        "recall": tp / n_gt if n_gt else None, "precisao": tp / n_pred if n_pred else None}
    found = team_right + team_wrong + team_none
    result["jogador"]["anotados_sem_time_visivel"] = sum(
        1 for gts in annotations.values() for g in gts if g["kind"] == PLAYER and g["team"] is UNKNOWN_TEAM)
    result["time"] = {"jogadores_encontrados": found, "certo": team_right, "errado": team_wrong, "sem_time": team_none,
                      "acerto": team_right / found if found else None}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--eval-dir", required=True)
    parser.add_argument("--predictions", default=None,
                        help="Outro predictions.jsonl dos mesmos frames (padrão: <eval-dir>/predictions.jsonl)")
    parser.add_argument("--annotations", required=True, help=".zip ou annotations.xml exportado do CVAT")
    parser.add_argument("--iou", type=float, default=0.5)
    args = parser.parse_args()

    predictions_path = Path(args.predictions) if args.predictions else Path(args.eval_dir) / "predictions.jsonl"
    result = evaluate(load_predictions(predictions_path),
                      load_annotations(Path(args.annotations)), args.iou)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
