import numpy as np
import pytest

from matchtracker.evaluation.ball import BallCounts, count_hits

BALL = np.array([[100, 100, 110, 110]], np.float32)  # 10 px wide, centre (105, 105)
NONE = np.zeros((0, 4), np.float32)


def test_counts_hits_misses_and_false_alarms():
    reported = [(105.0, 105.0), (130.0, 105.0), None, (5.0, 5.0)]
    truth = [BALL, BALL, BALL, NONE]
    counts = count_hits(reported, truth, radius_widths=2)  # within 20 px
    assert counts == BallCounts(frames=4, labelled=3, reported=3, correct=1)
    scores = counts.summary()
    assert scores["precision"] == pytest.approx(1 / 3, abs=1e-4)
    assert scores["recall"] == pytest.approx(1 / 3, abs=1e-4)


def test_radius_is_measured_in_ball_widths():
    near = [(124.0, 105.0)]  # 19 px from the centre: inside 2 widths of a 10 px ball
    assert count_hits(near, [BALL], 2).correct == 1
    assert count_hits(near, [BALL], 1).correct == 0


def test_either_of_two_labelled_balls_counts():
    two = np.array([[0, 0, 10, 10], [100, 100, 110, 110]], np.float32)
    assert count_hits([(105.0, 105.0)], [two], 1).correct == 1


def test_counts_add_up_across_clips():
    a = BallCounts(10, 8, 6, 5)
    assert (a + a).summary()["recall"] == pytest.approx(5 / 8)


def test_frames_must_line_up():
    with pytest.raises(ValueError, match="same frames"):
        count_hits([None], [BALL, BALL], 1)
