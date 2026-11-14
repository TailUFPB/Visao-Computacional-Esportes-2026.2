"""Acerto/erro dos arremessos do pipeline, depois do vídeo inteiro.

É a mesma cadeia do scripts/predict_shot_outcomes.py, aplicada aos
arremessos que o main_3x3.py registrou (borda de subida do estado
SHOOTING). Para cada arremesso:
1. o release estimado é o evento + offset_frames (medido no treino);
2. na janela release - 0,3 s .. release + 3 s, o RF-DETR roda de novo com
   limiar baixo e acha a bola (o pipeline usa 0,5 e quase não vê a bola);
3. checagem da bola: se ela não chega perto do aro, não era arremesso
   (passe, drible) e o evento sai da lista;
4. o movimento da rede e o fluxo óptico entram com a bola no GBM de
   acerto/erro, que devolve "make" ou "miss".

Precisa do aro marcado na calibração (calibrate_3x3_court.py, tecla 'a'),
do modelo de acerto/erro e dos parâmetros salvos por
predict_shot_outcomes.py --save-params. Sem algum deles, o pipeline segue
sem acerto/erro (result null).
"""

import json
import joblib
import numpy as np

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, List, Optional, Sequence, Tuple, Union

from .shot_dataset.ball import BallDetections, shot_window
from .shot_dataset.clips import LABEL_SHOT, OUTCOME_MAKE, OUTCOME_MISS, Clip
from .shot_dataset.net_motion import flow_profile, net_motion_profile, summarize_profile
from .shot_dataset.outcome import OUTCOME_FEATURE_NAMES, ball_track, outcome_features
from .shot_dataset.rims import RimPosition

DEFAULT_OUTCOME_MODEL_PATH = "models/shooting/outcome_gbm.joblib"
DEFAULT_OUTCOME_PARAMS_PATH = "models/shooting/outcome_params.json"
# O dataset de acerto/erro é do 360p da LPB: o fluxo óptico da rede (px/frame) muda com a resolução
OUTCOME_FRAME_HEIGHT = 360
BALL_CONF = 0.05            # o mesmo limiar do cache de bola (extract_ball_windows.py)
MIN_DIST = OUTCOME_FEATURE_NAMES.index("min_dist")

Shot = Tuple[int, int, float, float]   # (frame, track_id, x, y), como o PlayerHeatmapTracker grava


@dataclass
class OutcomeParams:
    """Valores medidos nos jogos de treino para o detector de arremesso em uso."""
    offset_frames: int                       # mediana de release - evento
    ball_check_max_dist: Optional[float]     # larguras de aro; None = sem checagem da bola
    shot_model: str = ""                     # modelo de arremesso em que foram medidos

    def save(self, path: Union[str, Path]) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Union[str, Path]) -> "OutcomeParams":
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))


class ShotOutcomePredictor:
    def __init__(self, model_bundle: dict, rim: RimPosition, params: OutcomeParams,
                 detector: Any = None, detector_weights: str = "models/detector/rfdetr-m-basketball.pth"):
        self.model = model_bundle["model"]
        self.threshold = float(model_bundle["threshold"])
        # As features da rede vêm depois das da bola (eval_shot_outcome.py --save-model)
        self.net_names = list(model_bundle["features"][len(OUTCOME_FEATURE_NAMES):])
        self.rim = rim
        self.params = params
        self._detector = detector
        self.detector_weights = detector_weights

    @property
    def detector(self):
        if self._detector is None:
            from ..detectors.players.rfdetr_detector import RFDETRDetector
            self._detector = RFDETRDetector(weights_path=self.detector_weights, confidence=BALL_CONF)
        return self._detector

    def apply(self, video_path: Union[str, Path], shots: Sequence[Shot], fps: float
              ) -> Tuple[List[Shot], List[str]]:
        """Arremessos que passam na checagem da bola e o resultado ("make"/"miss") de cada um."""
        import cv2

        kept, results = [], []
        cap = cv2.VideoCapture(str(video_path))
        try:
            for shot in shots:
                result = self._predict(cap, int(shot[0]) + self.params.offset_frames, int(shot[1]), fps)
                if result is not None:
                    kept.append(shot)
                    results.append(result)
        finally:
            cap.release()
        return kept, results

    def _predict(self, cap, release: int, track_id: int, fps: float) -> Optional[str]:
        clip = Clip("pipeline", track_id, release, release, release, source="model", label=LABEL_SHOT)
        window = shot_window(clip, fps)
        frames, scale = _read_frames(cap, window.start, len(window))
        if not frames:
            return None
        rim = RimPosition(self.rim.x * scale, self.rim.y * scale, self.rim.width * scale, self.rim.source)

        cache = BallDetections.empty("pipeline", BALL_CONF, self.detector_weights)
        frame_ids = list(range(window.start, window.start + len(frames)))
        cache.extend(frame_ids, [d + [f] for f, image in zip(frame_ids, frames) for d in self.detector.detect(image)])
        ball = outcome_features(ball_track(clip, cache, rim, frames[0].shape[0], fps))
        max_dist = self.params.ball_check_max_dist
        if max_dist is not None and ball[MIN_DIST] > max_dist:
            return None

        net_frames = frames[release - window.start:]
        net, control = net_motion_profile(net_frames, rim)
        net = summarize_profile(clip, net, control, len(net_frames), flow=flow_profile(net_frames, rim))
        x = np.concatenate([ball, [getattr(net, n) for n in self.net_names]])[np.newaxis]
        return OUTCOME_MAKE if self.model.predict_proba(x)[0, 1] >= self.threshold else OUTCOME_MISS


def _read_frames(cap, start: int, n: int) -> Tuple[List[np.ndarray], float]:
    """Até n frames a partir de start, reduzidos a OUTCOME_FRAME_HEIGHT; e a escala aplicada."""
    import cv2

    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    frames, scale = [], 1.0
    while len(frames) < n:
        ok, frame = cap.read()
        if not ok:
            break
        if frame.shape[0] > OUTCOME_FRAME_HEIGHT:
            scale = OUTCOME_FRAME_HEIGHT / frame.shape[0]
            frame = cv2.resize(frame, (round(frame.shape[1] * scale), OUTCOME_FRAME_HEIGHT),
                               interpolation=cv2.INTER_AREA)
        frames.append(frame)
    return frames, scale


def create_shot_outcome_predictor(
    calibration_path: Union[str, Path],
    model_path: Union[str, Path] = DEFAULT_OUTCOME_MODEL_PATH,
    params_path: Union[str, Path] = DEFAULT_OUTCOME_PARAMS_PATH,
    detector_weights: str = "models/detector/rfdetr-m-basketball.pth",
) -> Tuple[Optional[ShotOutcomePredictor], str]:
    """O preditor, ou None e o motivo (falta o aro, o modelo ou os parâmetros)."""
    rim = json.loads(Path(calibration_path).read_text(encoding="utf-8")).get("rim")
    if not rim:
        return None, "calibração sem o aro (calibrate_3x3_court.py --load ..., tecla 'a')"
    if not Path(model_path).exists():
        return None, f"modelo {model_path} não encontrado"
    if not Path(params_path).exists():
        return None, f"{params_path} não encontrado (predict_shot_outcomes.py --save-params)"
    predictor = ShotOutcomePredictor(joblib.load(model_path), RimPosition(**rim), OutcomeParams.load(params_path),
                                     detector_weights=detector_weights)
    return predictor, str(model_path)
