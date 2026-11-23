"""Mede se o rastreador mantém o mesmo ID na mesma pessoa, contra anotação de identidade.

Entrada:
  - outputs/<video>/identidade/eval/predictions.jsonl (main_3x3.py --dump-every N num trecho contínuo)
  - anotação exportada do CVAT (o .zip ou o annotations.xml), em que o rótulo de
    cada caixa é a pessoa (claro_1, escuro_2, arbitro_1...), no formato
    "CVAT for video 1.1" ou "CVAT for images 1.1"

Saída: IDF1, trocas de ID, quantos IDs cada pessoa recebeu e quantos IDs
passaram por mais de uma pessoa.

Uso:
    python scripts/evaluate_identity.py --eval-dir outputs/jogo/identidade/eval \
        --annotations outputs/jogo/identidade/eval/cvat/export.zip
"""

import argparse
import json
import sys
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List

import numpy as np
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluate_against_cvat import Box, iou  # noqa: E402
from src.detectors.players.classes import REFEREE, TEAM_PLAYER_CLASS_IDS  # noqa: E402

PENDING_PREFIX = "revisar_"  # rótulo provisório da pré-anotação: a pessoa ainda não foi identificada


def match_frame(gts: Dict[str, Box], preds: Dict[int, Box], iou_threshold: float) -> Dict[str, int]:
    """Casa pessoas anotadas e IDs previstos do mesmo frame maximizando o IoU total."""
    if not gts or not preds:
        return {}
    people, track_ids = list(gts), list(preds)
    overlap = np.array([[iou(gts[p], preds[t]) for t in track_ids] for p in people])
    rows, cols = linear_sum_assignment(-overlap)
    return {people[r]: track_ids[c] for r, c in zip(rows, cols) if overlap[r, c] >= iou_threshold}


def identity_metrics(gt_frames: List[Dict[str, Box]], pred_frames: List[Dict[int, Box]], iou_threshold: float) -> dict:
    """gt_frames[i] = {pessoa: caixa} e pred_frames[i] = {track_id: caixa} do mesmo frame."""
    together = Counter()  # (pessoa, track_id) -> frames em que casaram
    history = defaultdict(list)  # pessoa -> sequência de track_ids com que casou
    for gts, preds in zip(gt_frames, pred_frames):
        for person, track_id in match_frame(gts, preds, iou_threshold).items():
            together[(person, track_id)] += 1
            history[person].append(track_id)

    n_gt = sum(len(f) for f in gt_frames)
    n_pred = sum(len(f) for f in pred_frames)
    n_matched = sum(together.values())

    # IDF1: cada pessoa fica com um único ID (o casamento que mais cobre frames)
    people = sorted({p for p, _ in together})
    track_ids = sorted({t for _, t in together})
    idtp = 0
    if together:
        counts = np.array([[together[(p, t)] for t in track_ids] for p in people])
        rows, cols = linear_sum_assignment(-counts)
        idtp = int(counts[rows, cols].sum())

    owners = defaultdict(set)
    for person, track_id in together:
        owners[track_id].add(person)

    return {
        "frames": len(gt_frames),
        "pessoas_anotadas": len({p for f in gt_frames for p in f}),
        "ids_previstos": len({t for f in pred_frames for t in f}),
        "recall_de_deteccao": n_matched / n_gt if n_gt else None,
        "idf1": 2 * idtp / (n_gt + n_pred) if n_gt + n_pred else None,
        "id_recall": idtp / n_gt if n_gt else None,
        "id_precisao": idtp / n_pred if n_pred else None,
        "trocas_de_id": sum(sum(a != b for a, b in zip(ids, ids[1:])) for ids in history.values()),
        "ids_por_pessoa": {p: len(set(ids)) for p, ids in sorted(history.items())},
        "ids_em_mais_de_uma_pessoa": sum(len(p) > 1 for p in owners.values()),
    }


def load_predictions(path: Path) -> Dict[str, Dict[int, Box]]:
    frames = {}
    next_untracked = -1
    for line in path.read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        preds = {}
        for det in record["detections"]:
            if int(det[5]) != REFEREE and int(det[5]) not in TEAM_PLAYER_CLASS_IDS:
                continue
            track_id = int(det[6]) if len(det) > 6 else -1
            if track_id < 0:  # sem ID: conta como um ID que só existe neste frame
                track_id, next_untracked = next_untracked, next_untracked - 1
            preds[track_id] = tuple(det[:4])
        frames[record["image"]] = preds
    return frames


def load_annotations(path: Path, image_names: List[str]) -> List[Dict[str, Box]]:
    """Lê as caixas por frame. `image_names` (ordenado) dá o frame de cada índice do formato de vídeo."""
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as archive:
            root = ET.fromstring(archive.read("annotations.xml"))
    else:
        root = ET.parse(path).getroot()

    index_of = {name: i for i, name in enumerate(image_names)}
    frames = [{} for _ in image_names]

    def add(index, label, box):
        if label.startswith(PENDING_PREFIX):
            raise SystemExit(f"{image_names[index]}: ainda há caixa com o rótulo provisório '{label}'.")
        if label in frames[index]:
            raise SystemExit(f"{image_names[index]}: a pessoa '{label}' aparece em duas caixas.")
        frames[index][label] = tuple(float(box.get(k)) for k in ("xtl", "ytl", "xbr", "ybr"))

    for track in root.iter("track"):
        for box in track.iter("box"):
            if box.get("outside") != "1" and int(box.get("frame")) < len(frames):
                add(int(box.get("frame")), track.get("label"), box)
    for image in root.iter("image"):
        for box in image.iter("box"):
            add(index_of[Path(image.get("name")).name], box.get("label"), box)
    return frames


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--eval-dir", required=True, help="Pasta gerada pelo --dump-every no trecho anotado")
    parser.add_argument("--annotations", required=True, help="Export do CVAT (.zip ou annotations.xml)")
    parser.add_argument("--predictions", default=None, help="predictions.jsonl de outra rodada (padrão: o da --eval-dir)")
    parser.add_argument("--iou", type=float, default=0.5)
    args = parser.parse_args()

    eval_dir = Path(args.eval_dir)
    image_names = sorted(p.name for p in (eval_dir / "frames").glob("*.jpg"))
    predictions = load_predictions(Path(args.predictions) if args.predictions else eval_dir / "predictions.jsonl")
    annotations = load_annotations(Path(args.annotations), image_names)
    result = identity_metrics(annotations, [predictions.get(name, {}) for name in image_names], args.iou)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
