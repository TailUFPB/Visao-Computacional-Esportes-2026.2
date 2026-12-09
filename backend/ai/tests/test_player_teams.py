"""O time de cada jogador é o mais votado nos frames, não o do último frame em que ele apareceu."""

import numpy as np

from src.detectors.players.classes import TEAM_PLAYER_CLASS_IDS
from src.stats.player_heatmap_stats import PlayerHeatmapTracker

PLAYER_CLASS = min(TEAM_PLAYER_CLASS_IDS)
TRACK_ID = 7
UNKNOWN_TEAM = -1


def tracker_after(teams_per_frame):
    tracker = PlayerHeatmapTracker(fps=30)
    tracker.set_court_dimensions(300, 220)
    detection = [100, 50, 120, 100, 0.9, PLAYER_CLASS, TRACK_ID]
    for frame, team in enumerate(teams_per_frame):
        tracker.update_from_frame(frame, [detection], np.eye(3), team_ids=[team])
    return tracker


def test_team_is_the_majority_not_the_last_frame():
    tracker = tracker_after([0, 0, 0, 1])

    assert tracker.player_teams[TRACK_ID] == 0


def test_unknown_team_frames_do_not_erase_the_known_team():
    tracker = tracker_after([1, 1, UNKNOWN_TEAM, UNKNOWN_TEAM, UNKNOWN_TEAM])

    assert tracker.player_teams[TRACK_ID] == 1


def test_player_never_classified_stays_unknown():
    tracker = tracker_after([UNKNOWN_TEAM, UNKNOWN_TEAM])

    assert tracker.player_teams[TRACK_ID] == UNKNOWN_TEAM
