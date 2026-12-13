"""Small cases whose scores can be worked out by hand, so TrackEval is not taken on trust."""

import numpy as np
import pytest

from matchtracker.evaluation.tracking import IdBoxes, box_iou, combine, score_sequence, summary

BOX = np.array([[0.0, 0.0, 10.0, 10.0]])
OTHER = np.array([[50.0, 50.0, 60.0, 60.0]])
NOTHING = IdBoxes(np.zeros(0, np.int64), np.zeros((0, 4)))


def one(track_id: int, box: np.ndarray = BOX) -> IdBoxes:
    return IdBoxes(np.array([track_id]), box)


def test_iou_of_half_overlapping_boxes():
    shifted = np.array([[5.0, 0.0, 15.0, 10.0]])  # shares 50 of 150 square pixels
    assert box_iou(BOX, shifted)[0, 0] == pytest.approx(1 / 3)
    assert box_iou(BOX, OTHER)[0, 0] == 0


def test_perfect_tracking_scores_one():
    truth = [one(7)] * 4
    found = [one(3)] * 4  # the tracker's own ID numbers do not matter
    scores = summary(score_sequence(truth, found))
    assert scores["hota"] == scores["mota"] == scores["idf1"] == 1
    assert scores["id_switches"] == 0


def test_id_switch_halfway():
    # One person for 4 frames; the tracker calls them 1, 1, then 2, 2.
    truth = [one(7)] * 4
    found = [one(1), one(1), one(2), one(2)]
    scores = summary(score_sequence(truth, found))
    # MOTA = 1 - (misses + false alarms + switches) / labelled = 1 - 1/4
    assert scores["mota"] == pytest.approx(0.75)
    # IDF1: the best single tracker ID covers 2 of the 4 frames: 2 * 2 / (4 + 4)
    assert scores["idf1"] == pytest.approx(0.5)
    # Every match is a perfect detection (DetA 1), but each shares its ID with only half
    # of the person's frames (AssA 0.5). HOTA = sqrt(DetA * AssA).
    assert scores["det_a"] == pytest.approx(1)
    assert scores["ass_a"] == pytest.approx(0.5)
    assert scores["hota"] == pytest.approx(np.sqrt(0.5), abs=1e-4)


def test_misses_and_false_alarms():
    truth = [one(7), one(7)]
    found = [NOTHING, one(1, OTHER)]  # frame 1: missed; frame 2: a box in the wrong place
    scores = summary(score_sequence(truth, found))
    assert scores["misses"] == 2
    assert scores["false_positives"] == 1
    assert scores["mota"] == pytest.approx(1 - 3 / 2)  # MOTA can go below zero


def test_videos_are_combined_by_counts_not_averaged():
    good = score_sequence([one(1)] * 3, [one(1)] * 3)
    missed = score_sequence([one(1)], [NOTHING])
    scores = summary(combine({"a": good, "b": missed}))
    assert scores["labelled_boxes"] == 4
    assert scores["mota"] == pytest.approx(0.75)  # an average of 1 and 0 would give 0.5


def test_frames_must_line_up():
    with pytest.raises(ValueError, match="same frames"):
        score_sequence([one(1)] * 2, [one(1)])
