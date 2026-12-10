"""Negativos de defensor: o jogador colado em quem arremessou, gerados só para o treino.

O modelo olha a pose de um jogador por vez, e um defensor que sobe com o
braço esticado para contestar parece um arremessador: é o erro "alvo
errado" da revisão. Os clipes rotulados quase nunca cobrem esse defensor,
então o treino quase não vê o contraexemplo.

Um lance tem um arremessador só. Para cada arremesso rotulado, os outros
jogadores colados nele no release viram clipes "não arremesso" em memória
(source=defender). Nada é gravado no clips.csv: o rótulo vem do arremesso,
não de uma anotação nova.
"""

from typing import List, Sequence

from ...detectors.players.classes import TEAM_PLAYER_CLASS_IDS
from .clips import LABEL_NO_SHOT, LABEL_SHOT, Clip
from .diagnostics import ID_SWITCH_IOU, NEIGHBOR_DIST_H, box_distance_h, box_iou
from .tracks import GameTracks

SOURCE_DEFENDER = "defender"
OTHER_SHOT_S = 1.0   # vizinho com arremesso próprio tão perto (ex.: tapinha) não vira negativo


def defender_clips(
    tracks: GameTracks, game_clips: Sequence[Clip], window_size: int, max_dist_h: float = NEIGHBOR_DIST_H,
) -> List[Clip]:
    """Clipes "não arremesso" dos jogadores colados no arremessador, no frame do release.

    Ficam de fora:
    - o vizinho com box sobreposto (IoU >= ID_SWITCH_IOU): pode ser troca de
      ID, e aí ele seria o próprio arremessador;
    - o vizinho com um clipe rotulado cobrindo o lance: o rótulo dele manda;
    - o vizinho com um arremesso rotulado a menos de OTHER_SHOT_S.
    A janela é o release ± meia janela, a mesma região dos positivos.
    """
    by_frame = tracks.indices_by_frame()
    shots = [c for c in game_clips if c.label == LABEL_SHOT]
    half = window_size // 2
    other_shot = int(round(OTHER_SHOT_S * tracks.fps))
    made: List[Clip] = []
    for shot in shots:
        rows = by_frame.get(shot.center_frame, [])
        shooter = next((r for r in rows if int(tracks.track_ids[r]) == shot.track_id), None)
        if shooter is None:
            continue
        shooter_box = tracks.boxes[shooter]
        start, end = shot.center_frame - half, shot.center_frame + half
        for row in rows:
            track_id = int(tracks.track_ids[row])
            if track_id == shot.track_id or int(tracks.class_ids[row]) not in TEAM_PLAYER_CLASS_IDS:
                continue
            box = tracks.boxes[row]
            if box_distance_h(shooter_box, box) >= max_dist_h or box_iou(shooter_box, box) >= ID_SWITCH_IOU:
                continue
            covered = any(c.track_id == track_id and c.start_frame <= end and start <= c.end_frame
                          for c in (*game_clips, *made))
            shoots = any(c.track_id == track_id and abs(c.center_frame - shot.center_frame) <= other_shot
                         for c in shots)
            if covered or shoots:
                continue
            made.append(Clip(shot.game_id, track_id, shot.center_frame, start, end,
                             source=SOURCE_DEFENDER, label=LABEL_NO_SHOT))
    return made
