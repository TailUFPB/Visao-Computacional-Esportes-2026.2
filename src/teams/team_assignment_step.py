from typing import Dict, List, Optional
import numpy as np

from ..core.frame_data import FrameData
from ..core.pipeline_step import PipelineStep
from ..detectors.players.classes import REFEREE
from ..segmentation.player_segmentation import PlayerSegmenter
from .team_classifier import TeamClassifier
from .team_vote_manager import TeamVoteManager

class TeamAssignmentStep(PipelineStep):
    """Orquestrador do fluxo de atribuição de times."""
    def __init__(
        self,
        classifier: TeamClassifier,
        segmenter: PlayerSegmenter,
        vote_manager: TeamVoteManager,
        player_class_ids: Optional[List[int]] = None,
        team_names: Optional[Dict[int, str]] = None,
        max_vote_overlap: Optional[float] = None,
        no_team_is_referee: bool = False,
    ):
        self.classifier = classifier
        self.segmenter = segmenter
        self.vote_manager = vote_manager
        
        self.player_class_ids = set(player_class_ids) if player_class_ids else {0}
        self.team_names = team_names or {0: "Time 1", 1: "Time 2"}
        # Fração da caixa coberta por outra pessoa acima da qual o jogador não vota:
        # o recorte mistura dois uniformes. None = sempre vota.
        self.max_vote_overlap = max_vote_overlap
        # Com mais de dois grupos de cor, quem cai fora dos dois times costuma ser
        # árbitro que o detector leu como jogador: troca a classe da detecção.
        self.no_team_is_referee = no_team_is_referee

    def _covered_fraction(self, idx: int, detections) -> float:
        """Maior fração da caixa `idx` coberta pela caixa de outra pessoa."""
        x1, y1, x2, y2 = detections[idx][:4]
        area = (x2 - x1) * (y2 - y1)
        if area <= 0:
            return 0.0
        covered = 0.0
        for other_idx, other in enumerate(detections):
            class_id = int(other[5])
            if other_idx == idx or (class_id not in self.player_class_ids and class_id != REFEREE):
                continue
            width = min(x2, other[2]) - max(x1, other[0])
            height = min(y2, other[3]) - max(y1, other[1])
            if width > 0 and height > 0:
                covered = max(covered, width * height / area)
        return covered

    def process(self, data: FrameData) -> FrameData:
        # 1. Prepara o FrameData
        data.team_names = self.team_names
        data.team_ids = [-1] * len(data.detections)
        data.segmentation_masks = [None] * len(data.detections)

        if not data.detections:
            return data

        # 2. Processamento de Visão (Isolado no Segmenter)
        segments = self.segmenter.get_segments(data.image)
        
        valid_indices, valid_crops, valid_track_ids = [], [], []

        for idx, det in enumerate(data.detections):
            if int(det[5]) not in self.player_class_ids:
                continue

            track_id = int(det[6]) if len(det) > 6 else -1
            box = np.array(det[:4], dtype=np.float32)
            scaled_box = self.segmenter._scale_box(box)
            
            mask = self.segmenter.find_best_mask(scaled_box, segments)
            data.segmentation_masks[idx] = mask  # Salva para o DrawStep
            
            crop = self.segmenter.crop_masked_image(data.image, scaled_box, mask)
            
            # Se a oclusão destruiu o crop, resgata do histórico
            if crop is None:
                last_team = self.vote_manager.get_last_known_team(track_id)
                if last_team >= 0:
                    data.team_ids[idx] = last_team
                continue

            if self.max_vote_overlap is not None:
                last_team = self.vote_manager.get_last_known_team(track_id)
                if last_team >= 0 and self._covered_fraction(idx, data.detections) > self.max_vote_overlap:
                    data.team_ids[idx] = last_team
                    continue

            valid_indices.append(idx)
            valid_crops.append(crop)
            valid_track_ids.append(track_id)

        # 3. Classificação e Votação Temporal
        if valid_crops:  # Removido self.calibrator.is_calibrated
            predictions, confidences = self.classifier.predict_with_confidence(valid_crops)
            
            for idx, pred_team, conf, track_id in zip(valid_indices, predictions, confidences, valid_track_ids):
                final_team_id = self.vote_manager.register_vote_and_get_winner(
                    track_id=track_id, 
                    predicted_team_id=int(pred_team), 
                    confidence=conf
                )
                data.team_ids[idx] = final_team_id
                if self.no_team_is_referee and final_team_id < 0:
                    data.detections[idx][5] = REFEREE

        return data