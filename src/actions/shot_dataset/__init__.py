"""Dataset de clipes de arremesso: cache de tracks, candidatos, rótulos, treino e avaliação por evento."""

from .clips import (
    LABEL_NO_SHOT,
    LABEL_PENDING,
    LABEL_SHOT,
    LABEL_UNSURE,
    OUTCOME_MAKE,
    OUTCOME_MISS,
    OUTCOME_PENDING,
    OUTCOME_UNSURE,
    SHOT_TYPE_FREE_THROW,
    SOURCE_MANUAL,
    VALID_LABELS,
    VALID_OUTCOMES,
    Clip,
    MiningConfig,
    load_clips,
    merge_new_clips,
    mine_candidates,
    save_clips,
)
from .events import EventMetrics, ShotEvent, detect_events, match_events
from .layout import (
    GameSplit,
    RimRegion,
    ShotDatasetLayout,
    dataset_fingerprint,
    load_rims,
    make_game_split,
    save_rims,
    write_manifest,
)
from .replay import ReplayResult, replay_game
from .tracks import CachedPoseEstimator, GameTracks, TrackRecorderStep

__all__ = [
    "LABEL_NO_SHOT", "LABEL_PENDING", "LABEL_SHOT", "LABEL_UNSURE", "SOURCE_MANUAL", "VALID_LABELS",
    "OUTCOME_MAKE", "OUTCOME_MISS", "OUTCOME_PENDING", "OUTCOME_UNSURE", "SHOT_TYPE_FREE_THROW",
    "VALID_OUTCOMES",
    "Clip", "MiningConfig", "load_clips", "merge_new_clips", "mine_candidates", "save_clips",
    "EventMetrics", "ShotEvent", "detect_events", "match_events",
    "GameSplit", "RimRegion", "ShotDatasetLayout", "dataset_fingerprint", "load_rims",
    "make_game_split", "save_rims", "write_manifest",
    "ReplayResult", "replay_game",
    "CachedPoseEstimator", "GameTracks", "TrackRecorderStep",
]
