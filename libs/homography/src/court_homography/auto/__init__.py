"""Homografia automática: estima a câmera pela imagem, mede a própria qualidade e se reajusta.

Camadas (cada uma só conhece as anteriores):

    camera   -> câmera física de 7 números e a homografia que ela implica
    court    -> marcas da quadra em metros (só as que todo piso de basquete tem)
    evidence -> onde há linha pintada na imagem e a nota de uma câmera contra essas linhas
    search   -> acha a câmera do zero, sem clique
    quality  -> decide se uma câmera pode ser usada (aceita, recusa e diz o porquê)
    motion   -> movimento da câmera entre frames, corte e retorno ao mesmo plano
    engine   -> máquina de estados que junta tudo em vídeo contínuo
"""

from .camera import Camera
from .engine import AutoHomographyEngine, EngineConfig, EngineOutput, State
from .evidence import LineEvidence
from .observations import SceneObservations
from .quality import QualityReport, assess
from .search import SearchResult, refine_local, search_camera

__all__ = [
    "AutoHomographyEngine", "Camera", "EngineConfig", "EngineOutput", "LineEvidence", "QualityReport",
    "SceneObservations", "SearchResult", "State", "assess", "refine_local", "search_camera",
]
