import json

from ..core.frame_data import FrameData
from ..core.pipeline_step import PipelineStep
from .court_calibration import CalibrationObservations, solve_homography
from .half_court import HalfCourtModel


class StaticHomographyStep(PipelineStep):
    """Homografia fixa para câmera parada.

    Calcula H uma única vez a partir da calibração manual (pontos, linhas e
    arcos marcados em scripts/calibrate_3x3_court.py) e a aplica em todos os
    frames. Substitui CourtDetectionStep + HomographyStep no 3x3.
    """

    def __init__(self, calibration_path: str, court: HalfCourtModel):
        with open(calibration_path, "r", encoding="utf-8") as f:
            obs = CalibrationObservations.from_json(json.load(f))
        result = solve_homography(obs, court)
        self.H = result.H
        self.template_points = court.template_points_px()
        self.rms_m = result.rms_m
        self.n_observations = obs.total()

    def process(self, data: FrameData) -> FrameData:
        data.homography_matrix = self.H
        data.template_points = self.template_points
        return data
