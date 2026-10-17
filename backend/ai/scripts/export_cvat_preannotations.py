"""Gera o pacote de pré-anotação do CVAT a partir do que o pipeline previu.

Lê outputs/<video>/eval (criado por main_3x3.py --dump-every N) e escreve, em
outputs/<video>/eval/cvat/:
  - images.zip       frames para criar a task
  - annotations.xml  caixas previstas, no formato "CVAT for images 1.1"
  - labels.json      rótulos para colar na aba "Raw" ao criar a task

No CVAT, quem anota corrige as caixas em vez de desenhar do zero. Jogador que
o pipeline deixou sem time sai como `jogador_sem_time` e precisa ser trocado
por um dos rótulos de time.

Uso:
    python scripts/export_cvat_preannotations.py --eval-dir outputs/jogo/eval
"""

import argparse
import json
import sys
import zipfile
from pathlib import Path
from xml.sax.saxutils import quoteattr

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.detectors.players.classes import REFEREE, TEAM_PLAYER_CLASS_IDS  # noqa: E402

TEAM_LABELS = {0: "jogador_claro", 1: "jogador_escuro"}
NO_TEAM_LABEL = "jogador_sem_time"
REFEREE_LABEL = "arbitro"
LABEL_COLORS = {
    "jogador_claro": "#33cc33",
    "jogador_escuro": "#ff8800",
    REFEREE_LABEL: "#ff00ff",
    NO_TEAM_LABEL: "#ffff00",
}


def label_for(class_id: int, team_id: int):
    if class_id == REFEREE:
        return REFEREE_LABEL
    if class_id in TEAM_PLAYER_CLASS_IDS:
        return TEAM_LABELS.get(team_id, NO_TEAM_LABEL)
    return None  # bola, aro, número: fora da anotação


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--eval-dir", required=True, help="Pasta eval gerada pelo --dump-every")
    args = parser.parse_args()

    eval_dir = Path(args.eval_dir)
    frames_dir = eval_dir / "frames"
    out_dir = eval_dir / "cvat"
    out_dir.mkdir(exist_ok=True)

    records = [json.loads(line) for line in (eval_dir / "predictions.jsonl").read_text(encoding="utf-8").splitlines()]
    records.sort(key=lambda r: r["image"])

    xml = ['<?xml version="1.0" encoding="utf-8"?>', "<annotations>", "  <version>1.1</version>"]
    n_boxes = 0
    for image_id, record in enumerate(records):
        height, width = cv2.imread(str(frames_dir / record["image"])).shape[:2]
        xml.append(f'  <image id="{image_id}" name={quoteattr(record["image"])} width="{width}" height="{height}">')
        for det, team_id in zip(record["detections"], record["team_ids"]):
            label = label_for(int(det[5]), team_id)
            if label is None:
                continue
            x1, y1, x2, y2 = det[:4]
            xml.append(f'    <box label="{label}" source="manual" occluded="0" '
                       f'xtl="{x1:.2f}" ytl="{y1:.2f}" xbr="{x2:.2f}" ybr="{y2:.2f}" z_order="0"></box>')
            n_boxes += 1
        xml.append("  </image>")
    xml.append("</annotations>")
    (out_dir / "annotations.xml").write_text("\n".join(xml) + "\n", encoding="utf-8")

    with zipfile.ZipFile(out_dir / "images.zip", "w", zipfile.ZIP_STORED) as archive:
        for record in records:
            archive.write(frames_dir / record["image"], record["image"])

    labels = [{"name": name, "color": color, "type": "rectangle", "attributes": []} for name, color in LABEL_COLORS.items()]
    (out_dir / "labels.json").write_text(json.dumps(labels, indent=2) + "\n", encoding="utf-8")

    print(f"{len(records)} frames, {n_boxes} caixas -> {out_dir}")


if __name__ == "__main__":
    main()
