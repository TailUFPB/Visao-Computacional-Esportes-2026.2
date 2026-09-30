"""Classes do detector de basquete (dataset basquete_combined, 11 classes).

Fonte única para nomes e ids de classe usados por pipeline, scripts e
módulos de ação — evita listas/dicionários duplicados pelo código.
"""

from typing import Dict

BALL = 0
BALL_IN_BASKET = 1
NUMBER = 2
PLAYER = 3
PLAYER_IN_POSSESSION = 4
PLAYER_JUMP_SHOT = 5
PLAYER_LAYUP_DUNK = 6
PLAYER_SHOT_BLOCK = 7
PLAYER_BOX_OUT = 8
REFEREE = 9
RIM = 10

CLASS_NAMES: Dict[int, str] = {
    BALL: "ball",
    BALL_IN_BASKET: "ball-in-basket",
    NUMBER: "number",
    PLAYER: "player",
    PLAYER_IN_POSSESSION: "player-in-possession",
    PLAYER_JUMP_SHOT: "player-jump-shot",
    PLAYER_LAYUP_DUNK: "player-layup-dunk",
    PLAYER_SHOT_BLOCK: "player-shot-block",
    PLAYER_BOX_OUT: "player-box-out",
    REFEREE: "referee",
    RIM: "rim",
}

# Classes de jogador relevantes para pose/arremesso
PLAYER_CLASS_IDS = {
    PLAYER,
    PLAYER_IN_POSSESSION,
    PLAYER_JUMP_SHOT,
    PLAYER_LAYUP_DUNK,
    PLAYER_SHOT_BLOCK,
}

# Team assignment também classifica jogadores em box-out
TEAM_PLAYER_CLASS_IDS = PLAYER_CLASS_IDS | {PLAYER_BOX_OUT}

# Classes que o detector já rotula como ação de arremesso (prior fraco)
SHOOTING_CLASS_IDS = {PLAYER_JUMP_SHOT, PLAYER_LAYUP_DUNK}

CLASS_IDS_BY_NAME: Dict[str, int] = {name: class_id for class_id, name in CLASS_NAMES.items()}


def canonical_class_map(model_class_names: Dict[int, str]) -> Dict[int, int]:
    """Traduz os ids de classe de um modelo para os ids canônicos deste módulo, pelo nome.

    Cada detector numera as classes do seu jeito: o checkpoint do RF-DETR,
    por exemplo, tem 10 classes indexadas a partir de 1 (0 é a
    supercategoria do export COCO do Roboflow) e não tem player-box-out.
    Classes com nome desconhecido ficam fora do mapa.
    """
    return {
        int(model_id): CLASS_IDS_BY_NAME[name]
        for model_id, name in model_class_names.items()
        if name in CLASS_IDS_BY_NAME
    }
