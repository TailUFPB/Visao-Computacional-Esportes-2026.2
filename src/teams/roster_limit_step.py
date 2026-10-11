from typing import Iterable, Optional

from ..core.frame_data import FrameData
from ..core.pipeline_step import PipelineStep
from ..detectors.players.classes import REFEREE, TEAM_PLAYER_CLASS_IDS
from .team_vote_manager import TeamVoteManager


# Listas do FrameData indexadas por detecção: precisam perder as mesmas posições
PER_DETECTION_FIELDS = ("detections", "team_ids", "segmentation_masks", "poses", "shooting_flags", "shooting_confidences")


class RosterLimitStep(PipelineStep):
    """Aplica os limites do 3x3 em cada frame: 3 jogadores por time e 2 árbitros.

    Na ordem:
    1. Duplicatas: duas caixas quase idênticas na mesma pessoa -> fica a de árbitro,
       se houver; senão, a mais confiante.
    2. Times: mais de `max_per_team` no mesmo time -> os de voto de time mais fraco
       passam para o outro time enquanto ele tiver vaga (com 6 jogadores em quadra,
       o 4º de um time costuma ser um adversário classificado errado); sem vaga,
       são removidos do frame.
    3. Arbitragem: classe `referee` e jogadores sem time contam juntos; passou de
       `max_referees` -> ficam os de detecção mais confiante, o resto é removido.

    A troca de time vale só para o frame: o histórico de votos do track não muda.
    Deve rodar depois do TeamAssignmentStep.
    """

    def __init__(
        self,
        vote_manager: TeamVoteManager,
        max_per_team: int = 3,
        max_referees: int = 2,
        duplicate_iou: float = 0.85,
        player_class_ids: Optional[Iterable[int]] = None,
    ):
        self.vote_manager = vote_manager
        self.max_per_team = max_per_team
        self.max_referees = max_referees
        self.duplicate_iou = duplicate_iou
        self.player_class_ids = set(player_class_ids) if player_class_ids else set(TEAM_PLAYER_CLASS_IDS)

    @staticmethod
    def _iou(a, b) -> float:
        ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
        iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
        union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy
        return ix * iy / union if union > 0 else 0.0

    def _is_person(self, det) -> bool:
        return int(det[5]) in self.player_class_ids or int(det[5]) == REFEREE

    def _indices_to_drop(self, data: FrameData) -> set:
        dets, teams = data.detections, data.team_ids
        people = sorted((i for i, d in enumerate(dets) if self._is_person(d)), key=lambda i: -dets[i][4])

        dropped, kept = set(), []
        for i in sorted(people, key=lambda i: int(dets[i][5]) != REFEREE):  # estável: árbitros primeiro
            if any(self._iou(dets[i], dets[j]) >= self.duplicate_iou for j in kept):
                dropped.add(i)
            else:
                kept.append(i)

        def team_of(i):
            return teams[i] if int(dets[i][5]) in self.player_class_ids else -1

        def team_strength(i):
            track_id = int(dets[i][6]) if len(dets[i]) > 6 else -1
            return (self.vote_manager.get_team_vote_share(track_id), dets[i][4])

        rosters = {team: sorted((i for i in kept if team_of(i) == team), key=team_strength, reverse=True)
                   for team in (0, 1)}
        for team, other in ((0, 1), (1, 0)):
            while len(rosters[team]) > self.max_per_team:
                weakest = rosters[team].pop()
                if len(rosters[other]) < self.max_per_team:
                    teams[weakest] = other
                    rosters[other].append(weakest)
                else:
                    dropped.add(weakest)

        referees = sorted((i for i in kept if team_of(i) == -1), key=lambda i: -dets[i][4])
        dropped.update(referees[self.max_referees:])
        return dropped

    def process(self, data: FrameData) -> FrameData:
        n = len(data.detections)
        if n == 0 or len(data.team_ids) != n:
            return data
        dropped = self._indices_to_drop(data)
        if not dropped:
            return data
        for name in PER_DETECTION_FIELDS:
            value = getattr(data, name)
            if len(value) == n:
                setattr(data, name, [v for i, v in enumerate(value) if i not in dropped])
        return data
