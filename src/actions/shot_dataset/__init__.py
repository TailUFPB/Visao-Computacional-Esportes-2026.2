"""Dataset de clipes de arremesso: cache de tracks, candidatos, rótulos, treino e avaliação por evento."""

from .clips import (
    LABEL_NO_SHOT,
    LABEL_PENDING,
    LABEL_REBOUND,
    LABEL_SHOT,
    LABEL_UNSURE,
    NEGATIVE_LABELS,
    SOURCE_MANUAL,
    VALID_LABELS,
    Clip,
    MiningConfig,
    clip_key,
    load_clips,
    merge_new_clips,
    mine_candidates,
    rebound_review_queue,
    save_clips,
    update_clips,
)
from .events import EventMetrics, ShotEvent, detect_events, match_events
from .layout import GameSplit, ShotDatasetLayout, dataset_fingerprint, extend_game_split, make_game_split, write_manifest
from .replay import ReplayResult, replay_game
from .tracks import CachedPoseEstimator, GameTracks, TrackRecorderStep

__all__ = [
    "LABEL_NO_SHOT", "LABEL_PENDING", "LABEL_REBOUND", "LABEL_SHOT", "LABEL_UNSURE", "NEGATIVE_LABELS",
    "SOURCE_MANUAL", "VALID_LABELS",
    "Clip", "MiningConfig", "load_clips", "merge_new_clips", "mine_candidates", "rebound_review_queue",
    "save_clips", "clip_key", "update_clips",
    "EventMetrics", "ShotEvent", "detect_events", "match_events",
    "GameSplit", "ShotDatasetLayout", "dataset_fingerprint", "extend_game_split", "make_game_split", "write_manifest",
    "ReplayResult", "replay_game",
    "CachedPoseEstimator", "GameTracks", "TrackRecorderStep",
]
