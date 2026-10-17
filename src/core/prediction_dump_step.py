import json
from pathlib import Path

import cv2

from .frame_data import FrameData
from .pipeline_step import PipelineStep


class PredictionDumpStep(PipelineStep):
    """Salva, a cada `every` frames, a imagem limpa e o que o pipeline previu nela.

    Serve para avaliar o pipeline contra anotação manual: os frames salvos são
    anotados (ex.: no CVAT) e comparados com `predictions.jsonl`. Cada linha do
    arquivo é um frame, com as detecções [x1, y1, x2, y2, conf, class_id,
    track_id] e o time atribuído a cada uma (-1 = sem time).

    Deve rodar depois do TeamAssignmentStep e antes do DrawStep, que desenha
    por cima da imagem.
    """

    def __init__(self, output_dir: str, every: int):
        self.frames_dir = Path(output_dir) / "frames"
        self.frames_dir.mkdir(parents=True, exist_ok=True)
        self.predictions_path = Path(output_dir) / "predictions.jsonl"
        self.predictions_path.write_text("", encoding="utf-8")
        self.every = every

    def process(self, data: FrameData) -> FrameData:
        if data.frame_id % self.every != 0:
            return data

        name = f"frame_{data.frame_id:06d}.jpg"
        cv2.imwrite(str(self.frames_dir / name), data.image)
        record = {
            "frame_id": data.frame_id,
            "image": name,
            "detections": [[float(v) for v in det] for det in data.detections],
            "team_ids": [int(t) for t in data.team_ids],
        }
        with self.predictions_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
        return data
