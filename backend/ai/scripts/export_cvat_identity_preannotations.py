"""Gera o pacote de pré-anotação de identidade para o CVAT.

Lê uma pasta gerada por main_3x3.py --dump-every N num trecho contínuo e
escreve, em <pasta>/cvat/:
  - images.zip       frames para criar a task
  - annotations.xml  uma trilha por ID do pipeline (importar como "CVAT 1.1")
  - labels.json      rótulos para colar na aba "Raw" ao criar a task

Aqui o rótulo é a pessoa (claro_1, escuro_2, arbitro_1...), não a classe. Quem
está no primeiro frame já sai numerado. Uma trilha que surge depois herda o
rótulo de uma pessoa do mesmo grupo que sumiu ali perto, pouco antes; quando
não há uma candidata só, sai com um rótulo provisório `revisar_*` e quem anota
troca pelo da pessoa certa. Como o rótulo vale para a trilha inteira, basta
trocá-lo uma vez por trilha e dividir a trilha onde o ID passou de uma pessoa
para outra. Caixas duplicadas da mesma pessoa saem da pré-anotação.

Uso:
    python scripts/export_cvat_identity_preannotations.py --eval-dir outputs/jogo/identidade/eval
"""

import argparse
import json
import sys
import zipfile
from collections import Counter
from pathlib import Path
from typing import Dict, List

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.detectors.players.classes import REFEREE, TEAM_PLAYER_CLASS_IDS  # noqa: E402

GROUPS = {"claro": 4, "escuro": 4, "arbitro": 2}  # 3 em quadra + 1 reserva que entre no trecho
GROUP_COLORS = {
    "claro": ["#33cc33", "#00e5ff", "#b2ff59", "#00897b"],
    "escuro": ["#ff8800", "#ff1744", "#ffd600", "#8d6e63"],
    "arbitro": ["#ff00ff", "#aa66ff"],
}
PENDING_COLOR = "#9e9e9e"
PENDING_GROUPS = ["claro", "escuro", "arbitro", "sem_time"]
DUPLICATE_IOU = 0.7  # duas caixas acima disso no mesmo frame são a mesma pessoa
INHERIT_MAX_GAP = 5  # frames amostrados entre o sumiço de uma pessoa e a trilha que a continua
INHERIT_MIN_IOU = 0.3


def iou(a, b) -> float:
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    if width <= 0 or height <= 0:
        return 0.0
    inter = width * height
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def drop_duplicates(seen: Dict[int, Dict[int, tuple]], n_frames: int) -> None:
    """Em cada frame, de duas caixas da mesma pessoa fica a da trilha mais longa."""
    length = {track_id: len(frames) for track_id, frames in seen.items()}
    for frame in range(n_frames):
        present = sorted((t for t in seen if frame in seen[t]), key=lambda t: -length[t])
        kept = []
        for track_id in present:
            if any(iou(seen[track_id][frame], seen[k][frame]) >= DUPLICATE_IOU for k in kept):
                del seen[track_id][frame]
            else:
                kept.append(track_id)
    for track_id in [t for t, frames in seen.items() if not frames]:
        del seen[track_id]


def inherited_label(frames: Dict[int, tuple], group: str, people: Dict[str, Dict[int, tuple]]):
    """Rótulo da única pessoa do grupo que sumiu perto de onde esta trilha começa, ou None."""
    start = min(frames)
    candidates = []
    for label, occupied in people.items():
        if not label.startswith(group + "_") or set(occupied) & set(frames):
            continue
        before = [f for f in occupied if f < start]
        if not before or start - max(before) > INHERIT_MAX_GAP:
            continue
        if iou(occupied[max(before)], frames[start]) >= INHERIT_MIN_IOU:
            candidates.append(label)
    return candidates[0] if len(candidates) == 1 else None


def group_for(class_id: int, team_id: int):
    if class_id == REFEREE:
        return "arbitro"
    if class_id in TEAM_PLAYER_CLASS_IDS:
        return {0: "claro", 1: "escuro"}.get(team_id, "sem_time")
    return None  # bola, aro, número: fora da anotação


def build_tracks(records: List[dict]) -> List[dict]:
    """Agrupa as caixas por ID. Devolve [{"label", "boxes": [(frame, caixa, outside)]}].

    `outside=True` marca o frame em que a trilha some (o CVAT a esconde dali em
    diante, até a próxima caixa visível).
    """
    seen: Dict[int, Dict[int, tuple]] = {}
    groups: Dict[int, Counter] = {}
    next_untracked = -1
    for frame, record in enumerate(records):
        for det, team_id in zip(record["detections"], record["team_ids"]):
            group = group_for(int(det[5]), team_id)
            if group is None:
                continue
            track_id = int(det[6]) if len(det) > 6 else -1
            if track_id < 0:
                track_id, next_untracked = next_untracked, next_untracked - 1
            seen.setdefault(track_id, {})[frame] = tuple(det[:4])
            groups.setdefault(track_id, Counter())[group] += 1

    drop_duplicates(seen, len(records))

    numbered = Counter()
    people: Dict[str, Dict[int, tuple]] = {}  # pessoa -> caixas já atribuídas a ela
    tracks = []
    # da esquerda para a direita no primeiro frame, para a numeração ser previsível
    for track_id in sorted(seen, key=lambda t: (min(seen[t]), seen[t][min(seen[t])][0])):
        group = groups[track_id].most_common(1)[0][0]
        if 0 in seen[track_id] and group in GROUPS and numbered[group] < GROUPS[group]:
            numbered[group] += 1
            label = f"{group}_{numbered[group]}"
        else:
            label = inherited_label(seen[track_id], group, people) or f"revisar_{group}"
        if not label.startswith("revisar_"):
            people.setdefault(label, {}).update(seen[track_id])
        boxes = []
        frames = sorted(seen[track_id])
        for frame in frames:
            boxes.append((frame, seen[track_id][frame], False))
            if frame + 1 not in seen[track_id] and frame + 1 < len(records):
                boxes.append((frame + 1, seen[track_id][frame], True))
        tracks.append({"label": label, "boxes": boxes})
    return tracks


def labels_spec() -> List[dict]:
    labels = [{"name": f"{group}_{i + 1}", "color": GROUP_COLORS[group][i], "type": "rectangle", "attributes": []}
              for group, count in GROUPS.items() for i in range(count)]
    labels += [{"name": f"revisar_{group}", "color": PENDING_COLOR, "type": "rectangle", "attributes": []}
               for group in PENDING_GROUPS]
    return labels


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--eval-dir", required=True, help="Pasta gerada pelo --dump-every no trecho contínuo")
    args = parser.parse_args()

    eval_dir = Path(args.eval_dir)
    frames_dir = eval_dir / "frames"
    out_dir = eval_dir / "cvat"
    out_dir.mkdir(exist_ok=True)

    records = [json.loads(line) for line in (eval_dir / "predictions.jsonl").read_text(encoding="utf-8").splitlines()]
    records.sort(key=lambda r: r["image"])
    tracks = build_tracks(records)

    xml = ['<?xml version="1.0" encoding="utf-8"?>', "<annotations>", "  <version>1.1</version>"]
    for track_index, track in enumerate(tracks):
        xml.append(f'  <track id="{track_index}" label="{track["label"]}" source="manual">')
        for frame, (x1, y1, x2, y2), outside in track["boxes"]:
            xml.append(f'    <box frame="{frame}" outside="{int(outside)}" occluded="0" keyframe="1" '
                       f'xtl="{x1:.2f}" ytl="{y1:.2f}" xbr="{x2:.2f}" ybr="{y2:.2f}" z_order="0"></box>')
        xml.append("  </track>")
    xml.append("</annotations>")
    (out_dir / "annotations.xml").write_text("\n".join(xml) + "\n", encoding="utf-8")

    with zipfile.ZipFile(out_dir / "images.zip", "w", zipfile.ZIP_STORED) as archive:
        for record in records:
            archive.write(frames_dir / record["image"], record["image"])

    (out_dir / "labels.json").write_text(json.dumps(labels_spec(), indent=2) + "\n", encoding="utf-8")

    height, width = cv2.imread(str(frames_dir / records[0]["image"])).shape[:2]
    pending = sum(t["label"].startswith("revisar_") for t in tracks)
    print(f"{len(records)} frames ({width}x{height}), {len(tracks)} trilhas, {pending} a identificar -> {out_dir}")


if __name__ == "__main__":
    main()
