from typing import Iterable

from ...core.frame_data import FrameData
from ...core.pipeline_step import PipelineStep


class SegmentResetStep(PipelineStep):
    """Esquece as trilhas quando o vídeo emenda dois trechos da partida.

    No vídeo limpo (Corte_videos), cada emenda põe os jogadores em outro lugar.
    Sem reiniciar, o rastreador pode ligar a trilha de um jogador à de outro que
    apareceu perto. `segment_starts` vem de Corte_videos/listar_emendas.py.

    Deve rodar antes do DetectionStep.
    """

    def __init__(self, detector, segment_starts: Iterable[int]):
        self.detector = detector
        self.segment_starts = {int(f) for f in segment_starts if int(f) > 0}

    def process(self, data: FrameData) -> FrameData:
        if data.frame_id in self.segment_starts:
            self.detector.start_new_segment()
        return data
