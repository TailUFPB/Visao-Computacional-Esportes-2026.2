"""Dataset de clipes de arremesso: cache de tracks, candidatos, rótulos, treino e avaliação por evento."""

from .clips import (
    LABEL_NO_SHOT,
    LABEL_PENDING,
    LABEL_REBOUND,
    LABEL_SHOT,
    LABEL_UNSURE,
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
    update_clips,
)
from .ball import BallDetections, frames_to_cover, shot_window
from .events import EventMetrics, ShotEvent, detect_events, match_events
from .layout import GameSplit, ShotDatasetLayout, dataset_fingerprint, extend_game_split, make_game_split, write_manifest
from .net_motion import (
    NetMotionConfig,
    OutcomeFeatures,
    OutcomeMetrics,
    best_threshold,
    compute_outcome_features,
    labeled_pairs,
    load_outcome_features,
    flow_profile,
    needs_update,
    net_motion_profile,
    rule_predicts_make,
    save_outcome_features,
    summarize_profile,
)
from .replay import ReplayResult, replay_game
from .rims import RimPosition, guess_rim, load_rims, save_rims
from .tracks import CachedPoseEstimator, GameTracks, TrackRecorderStep

__all__ = [
    "LABEL_NO_SHOT", "LABEL_PENDING", "LABEL_REBOUND", "LABEL_SHOT", "LABEL_UNSURE", "NEGATIVE_LABELS",
    "NO_RIM_FRAME", "OUTCOME_MAKE", "OUTCOME_MISS", "OUTCOME_PENDING", "OUTCOME_UNSURE",
    "SHOT_TYPE_DUNK", "SHOT_TYPE_FREE_THROW", "SHOT_TYPE_JUMP_SHOT", "SHOT_TYPE_LAYUP", "SHOT_TYPE_NAMES",
    "SOURCE_MANUAL", "VALID_LABELS",
    "Clip", "LabelMergeReport", "MiningConfig", "OutcomeMergeReport", "clip_key", "load_clips", "merge_labels",
    "merge_new_clips", "merge_outcomes", "mine_candidates", "rebound_review_queue", "same_shot_twins", "save_clips",
    "shot_type_review_queue", "update_clips",
    "BallDetections", "frames_to_cover", "shot_window",
    "EventMetrics", "ShotEvent", "detect_events", "match_events",
    "GameSplit", "ShotDatasetLayout", "dataset_fingerprint", "extend_game_split", "make_game_split", "write_manifest",
    "NetMotionConfig", "OutcomeFeatures", "OutcomeMetrics", "best_threshold", "compute_outcome_features",
    "labeled_pairs", "load_outcome_features", "net_motion_profile", "flow_profile", "needs_update", "rule_predicts_make", "save_outcome_features",
    "summarize_profile",
    "ReplayResult", "replay_game",
    "RimPosition", "guess_rim", "load_rims", "save_rims",
    "CachedPoseEstimator", "GameTracks", "TrackRecorderStep",
]
