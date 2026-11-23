"""Dataset de clipes de arremesso: cache de tracks, candidatos, rótulos, treino e avaliação por evento."""

from .clips import (
    LABEL_NO_SHOT,
    LABEL_PENDING,
    LABEL_REBOUND,
    LABEL_SHOT,
    LABEL_UNSURE,
    MOMENT_LABELS,
    NEGATIVE_LABELS,
    NO_RIM_FRAME,
    OUTCOME_MAKE,
    OUTCOME_MISS,
    OUTCOME_PENDING,
    OUTCOME_UNSURE,
    SHOT_TYPE_DUNK,
    SHOT_TYPE_FREE_THROW,
    SHOT_TYPE_JUMP_SHOT,
    SHOT_TYPE_LAYUP,
    SHOT_TYPE_NAMES,
    SOURCE_MANUAL,
    SOURCE_POST_SHOT,
    VALID_LABELS,
    Clip,
    LabelMergeReport,
    MiningConfig,
    OutcomeMergeReport,
    clip_key,
    load_clips,
    merge_labels,
    merge_new_clips,
    merge_outcomes,
    mine_candidates,
    rebound_review_queue,
    same_shot_twins,
    save_clips,
    shot_type_review_queue,
    take_games,
    update_clips,
)
from .events import EventMetrics, ShotEvent, detect_events, match_events
from .layout import GameSplit, ShotDatasetLayout, dataset_fingerprint, extend_game_split, make_game_split, write_manifest
from .replay import ReplayResult, replay_game
from .rims import RimPosition, RimTimeline, guess_rim, load_rims, save_rims
from .tracks import CachedPoseEstimator, GameTracks, TrackRecorderStep

__all__ = [
    "LABEL_NO_SHOT", "LABEL_PENDING", "LABEL_REBOUND", "LABEL_SHOT", "LABEL_UNSURE", "MOMENT_LABELS", "NEGATIVE_LABELS",
    "NO_RIM_FRAME", "OUTCOME_MAKE", "OUTCOME_MISS", "OUTCOME_PENDING", "OUTCOME_UNSURE",
    "SHOT_TYPE_DUNK", "SHOT_TYPE_FREE_THROW", "SHOT_TYPE_JUMP_SHOT", "SHOT_TYPE_LAYUP", "SHOT_TYPE_NAMES",
    "SOURCE_MANUAL", "SOURCE_POST_SHOT", "VALID_LABELS",
    "Clip", "LabelMergeReport", "MiningConfig", "OutcomeMergeReport", "clip_key", "load_clips", "merge_labels",
    "merge_new_clips", "merge_outcomes", "mine_candidates", "rebound_review_queue", "same_shot_twins", "save_clips",
    "shot_type_review_queue", "take_games", "update_clips",
    "EventMetrics", "ShotEvent", "detect_events", "match_events",
    "GameSplit", "ShotDatasetLayout", "dataset_fingerprint", "extend_game_split", "make_game_split", "write_manifest",
    "ReplayResult", "replay_game",
    "RimPosition", "RimTimeline", "guess_rim", "load_rims", "save_rims",
    "CachedPoseEstimator", "GameTracks", "TrackRecorderStep",
]
