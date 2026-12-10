import csv

import numpy as np
import pytest

from src.actions.shot_dataset import (
    LABEL_NO_SHOT,
    LABEL_REBOUND,
    LABEL_SHOT,
    NO_RIM_FRAME,
    OUTCOME_MAKE,
    OUTCOME_MISS,
    OUTCOME_PENDING,
    SHOT_TYPE_DUNK,
    SHOT_TYPE_FREE_THROW,
    SHOT_TYPE_JUMP_SHOT,
    SHOT_TYPE_LAYUP,
    Clip,
    GameTracks,
    RimPosition,
    RimTimeline,
    guess_rim,
    load_clips,
    load_rims,
    merge_labels,
    merge_outcomes,
    same_shot_twins,
    save_clips,
    save_rims,
    shot_type_review_queue,
)
from src.detectors.players.classes import PLAYER, RIM


def clip(track_id: int, center: int, label: str = LABEL_SHOT, game_id: str = "G", **kw) -> Clip:
    return Clip(game_id, track_id, center, center - 30, center + 30, "rule", label=label, **kw)


# ----- clips.csv -----

def test_outcome_fields_round_trip_csv(tmp_path):
    path = tmp_path / "clips.csv"
    made = clip(1, 100, outcome=OUTCOME_MAKE, rim_frame=140, shot_type=SHOT_TYPE_FREE_THROW,
                outcome_annotator="ana", outcome_at="2026-10-14T00:00:00+00:00")
    save_clips(path, [made, clip(2, 300)])
    loaded = {c.track_id: c for c in load_clips(path)}
    assert loaded[1] == made
    assert loaded[2].outcome == OUTCOME_PENDING and loaded[2].rim_frame == NO_RIM_FRAME


def test_old_csv_without_outcome_columns_still_loads(tmp_path):
    """CSVs anteriores ao --outcome não têm as colunas novas: os rótulos não mudam."""
    path = tmp_path / "clips.csv"
    old_columns = ["clip_id", "game_id", "track_id", "center_frame", "start_frame", "end_frame",
                   "source", "rule_score", "label", "annotator", "labeled_at", "notes"]
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=old_columns)
        writer.writeheader()
        writer.writerow({"clip_id": "G:1:100", "game_id": "G", "track_id": 1, "center_frame": 100,
                         "start_frame": 70, "end_frame": 130, "source": "rule", "rule_score": 0.8,
                         "label": LABEL_SHOT, "annotator": "ana", "labeled_at": "", "notes": ""})
    (loaded,) = load_clips(path)
    assert loaded.label == LABEL_SHOT and loaded.annotator == "ana"
    assert loaded.outcome == OUTCOME_PENDING and loaded.rim_frame == NO_RIM_FRAME


def test_invalid_outcome_is_rejected(tmp_path):
    path = tmp_path / "clips.csv"
    save_clips(path, [clip(1, 100, outcome="cesta")])
    with pytest.raises(ValueError, match="outcome inválido"):
        load_clips(path)


@pytest.mark.parametrize("shot_type", [SHOT_TYPE_JUMP_SHOT, SHOT_TYPE_LAYUP, SHOT_TYPE_DUNK])
def test_shot_types_round_trip_csv(tmp_path, shot_type):
    path = tmp_path / "clips.csv"
    save_clips(path, [clip(1, 100, outcome=OUTCOME_MAKE, shot_type=shot_type)])
    (loaded,) = load_clips(path)
    assert loaded.shot_type == shot_type


def test_invalid_shot_type_is_rejected(tmp_path):
    path = tmp_path / "clips.csv"
    save_clips(path, [clip(1, 100, shot_type="gancho")])
    with pytest.raises(ValueError, match="shot_type inválido"):
        load_clips(path)


def test_type_review_queue_has_only_shots_with_outcome_and_no_type():
    clips = [
        clip(1, 100, outcome=OUTCOME_MAKE),                                   # entra
        clip(2, 200, outcome=OUTCOME_MISS, shot_type=SHOT_TYPE_LAYUP),        # já tem tipo
        clip(3, 300),                                                         # sem resultado
        clip(4, 400, label=LABEL_NO_SHOT),                                    # não é arremesso
        clip(5, 500, game_id="H", outcome=OUTCOME_MAKE),                      # outro jogo
    ]
    assert [c.clip_id for c in shot_type_review_queue(clips, ["G"])] == ["G:1:100"]
    assert len(shot_type_review_queue(clips)) == 2


def test_same_shot_twins_finds_id_switch_duplicates():
    clips = [
        clip(1, 1000), clip(2, 1005),              # mesmo release, outro track: troca de ID
        clip(3, 1100),                             # outro arremesso
        clip(4, 1002, label=LABEL_NO_SHOT),        # não é arremesso
        clip(5, 1000, game_id="H"),                # outro jogo
    ]
    twins = same_shot_twins(clips)
    assert twins == {"G:1:1000": ["G:2:1005"], "G:2:1005": ["G:1:1000"]}


# ----- rims.json -----

def _tracks(class_ids, boxes) -> GameTracks:
    n = len(class_ids)
    return GameTracks(
        game_id="G", video_path="v.mp4", fps=30.0, frame_size=(360, 640),
        frame_ids=np.arange(n, dtype=np.int32), track_ids=np.full(n, -1, np.int32),
        boxes=np.asarray(boxes, np.float32).reshape(n, 4), confidences=np.ones(n, np.float32),
        class_ids=np.asarray(class_ids, np.int16), keypoints=np.full((n, 17, 3), np.nan, np.float32),
    )


def test_guess_rim_uses_median_of_rim_detections():
    rim_box = [470, 88, 490, 96]
    tracks = _tracks([RIM, RIM, RIM, RIM, PLAYER],
                     [rim_box, rim_box, rim_box, [250, 80, 270, 88], [0, 0, 50, 100]])
    rim = guess_rim(tracks)
    assert (rim.x, rim.y, rim.width, rim.source) == (480, 92, 20, "detector")


def test_guess_rim_falls_back_to_default_without_detections():
    rim = guess_rim(_tracks([PLAYER], [[0, 0, 50, 100]]))
    assert rim.source == "default" and 0 < rim.x < 640 and 0 < rim.y < 360


def test_rims_round_trip(tmp_path):
    path = tmp_path / "rims.json"
    assert load_rims(path) == {}
    rims = {"G": RimTimeline.single(RimPosition(480.0, 92.0, 20.0, "manual"))}
    save_rims(path, rims)
    assert load_rims(path) == rims


# ----- formato da primeira versão do --outcome (Pedro) -----

def test_loads_first_version_formats(tmp_path):
    csv_path = tmp_path / "clips.csv"
    csv_path.write_text(
        "clip_id,game_id,track_id,center_frame,start_frame,end_frame,source,rule_score,label,annotator,"
        "labeled_at,notes,outcome,rim_frame,shot_type,outcome_annotator,outcome_labeled_at\n"
        "G:1:100,G,1,100,70,130,rule,0.8,shot,ana,,,make,140,,pedro,2026-10-14T10:00:00+00:00\n"
        "G:2:300,G,2,300,270,330,rule,0.8,shot,ana,,,unsure,,,pedro,2026-10-14T10:01:00+00:00\n"
    )
    made, unsure = load_clips(csv_path)
    assert (made.outcome, made.rim_frame, made.outcome_at) == (OUTCOME_MAKE, 140, "2026-10-14T10:00:00+00:00")
    assert unsure.rim_frame == NO_RIM_FRAME

    rims_path = tmp_path / "rims.json"
    rims_path.write_text('{"G": {"x": 480.0, "y": 92.0, "half_size": 80.0}}')
    assert load_rims(rims_path)["G"].at(0) == RimPosition(480.0, 92.0, 20.0, "manual")
    save_rims(rims_path, load_rims(rims_path))      # regrava no formato atual
    assert "width" in rims_path.read_text()


# ----- junção dos resultados de duas cópias -----

def test_merge_outcomes_fills_only_pending():
    ours = [
        clip(1, 100, outcome=OUTCOME_MAKE, rim_frame=140),     # já anotado aqui, igual lá
        clip(2, 300, outcome=OUTCOME_MISS, rim_frame=330),     # já anotado aqui, diferente lá
        clip(3, 500),                                          # pendente aqui
        clip(4, 700),                                          # pendente; lá o release foi ajustado
        clip(5, 900, label=LABEL_NO_SHOT),
    ]
    theirs = [
        clip(1, 100, outcome=OUTCOME_MAKE, rim_frame=141),
        clip(2, 300, outcome=OUTCOME_MAKE, rim_frame=330),
        clip(3, 500, outcome=OUTCOME_MISS, rim_frame=540, shot_type=SHOT_TYPE_FREE_THROW, outcome_annotator="pedro"),
        clip(4, 706, outcome=OUTCOME_MAKE, rim_frame=740),
        clip(5, 900, outcome=OUTCOME_MAKE, rim_frame=940),     # é shot lá, não aqui
        clip(6, 1100),                                         # pendente lá: ignorado
    ]
    report = merge_outcomes(ours, theirs)
    assert report.same == ["G:1:100"] and report.copied == ["G:3:500"]
    assert report.moved == ["G:4:706 -> G:4:700"] and report.unmatched == ["G:5:900"]
    assert len(report.conflicts) == 1 and report.conflicts[0].startswith("G:2:300")
    assert (ours[1].outcome, ours[2].outcome, ours[2].shot_type, ours[2].outcome_annotator) == \
        (OUTCOME_MISS, OUTCOME_MISS, SHOT_TYPE_FREE_THROW, "pedro")
    assert (ours[3].outcome, ours[3].rim_frame, ours[3].center_frame) == (OUTCOME_MAKE, 740, 700)


def test_merge_outcomes_copies_type_when_outcome_matches():
    ours = [
        clip(1, 100, outcome=OUTCOME_MAKE, rim_frame=140),                                # sem tipo aqui
        clip(2, 300, outcome=OUTCOME_MAKE, rim_frame=340, shot_type=SHOT_TYPE_DUNK),      # tipo diferente lá
        clip(3, 500, outcome=OUTCOME_MISS, rim_frame=540, shot_type=SHOT_TYPE_LAYUP),     # sem tipo lá
    ]
    theirs = [
        clip(1, 100, outcome=OUTCOME_MAKE, rim_frame=140, shot_type=SHOT_TYPE_LAYUP),
        clip(2, 300, outcome=OUTCOME_MAKE, rim_frame=340, shot_type=SHOT_TYPE_LAYUP),
        clip(3, 500, outcome=OUTCOME_MISS, rim_frame=540),
    ]
    report = merge_outcomes(ours, theirs)
    assert report.typed == ["G:1:100"] and report.same == ["G:3:500"]
    assert len(report.conflicts) == 1 and report.conflicts[0].startswith("G:2:300")
    assert [c.shot_type for c in ours] == [SHOT_TYPE_LAYUP, SHOT_TYPE_DUNK, SHOT_TYPE_LAYUP]


def test_merge_labels_adds_new_games_and_keeps_existing_labels():
    ours = [
        clip(1, 100, label=""),                # pendente aqui
        clip(2, 300, label=LABEL_NO_SHOT),     # vira rebote
        clip(3, 500, label=LABEL_SHOT),        # divergente: fica o daqui
    ]
    theirs = [
        clip(1, 100, label=LABEL_REBOUND, annotator="pedro"),
        clip(2, 300, label=LABEL_REBOUND),
        clip(3, 500, label=LABEL_NO_SHOT),
        clip(7, 100, game_id="NOVO", outcome=OUTCOME_MAKE, shot_type=SHOT_TYPE_LAYUP),
        clip(8, 900, label=""),                # candidato novo, ainda pendente
    ]
    report = merge_labels(ours, theirs)
    assert report.labeled == ["G:1:100"] and report.refined == ["G:2:300"]
    assert report.added == ["NOVO:7:100", "G:8:900"]
    assert len(report.conflicts) == 1 and report.conflicts[0].startswith("G:3:500")
    by_id = {c.clip_id: c for c in ours}
    assert by_id["G:1:100"].label == LABEL_REBOUND and by_id["G:1:100"].annotator == "pedro"
    assert by_id["G:3:500"].label == LABEL_SHOT
    assert by_id["NOVO:7:100"].shot_type == SHOT_TYPE_LAYUP
    assert by_id["NOVO:7:100"] is not theirs[3]


def test_merge_labels_keeps_release_adjusted_in_the_other_copy():
    ours = [Clip("G", 1, 100, 70, 130, "rule")]
    theirs = [Clip("G", 1, 108, 70, 130, "rule", label=LABEL_SHOT)]
    report = merge_labels(ours, theirs)
    assert report.labeled == ["G:1:108"] and (ours[0].label, ours[0].center_frame) == (LABEL_SHOT, 108)


def test_three_copies_merge_into_one_dataset():
    """Três pessoas, cada uma em jogos diferentes: tudo chega à cópia final."""
    final: list = []
    for game_id, shot_type in (("A", SHOT_TYPE_JUMP_SHOT), ("B", SHOT_TYPE_DUNK), ("C", SHOT_TYPE_LAYUP)):
        copy = [clip(1, 100, game_id=game_id, outcome=OUTCOME_MAKE, rim_frame=140, shot_type=shot_type),
                clip(2, 300, game_id=game_id, label=LABEL_REBOUND)]
        merge_labels(final, copy)
        assert merge_outcomes(final, copy).conflicts == []
    assert len(final) == 6
    assert {c.shot_type for c in final if c.label == LABEL_SHOT} == \
        {SHOT_TYPE_JUMP_SHOT, SHOT_TYPE_DUNK, SHOT_TYPE_LAYUP}
    assert sum(c.label == LABEL_REBOUND for c in final) == 3
