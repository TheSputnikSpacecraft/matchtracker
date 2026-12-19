import numpy as np
import pytest

from matchtracker.config import BallSettings
from matchtracker.detection.detector import Detections
from matchtracker.tracking.ball import BallFrame, BallTrack

SETTINGS = BallSettings(start_score=0.5, gate_widths=3, max_gap=2)
NONE = Detections(np.zeros((0, 4)), np.zeros(0), np.zeros(0))


def balls(*found: tuple[float, float, float]) -> Detections:
    """Balls 10 px wide, given as (centre x, centre y, score)."""
    xyxy = np.array([[x - 5, y - 5, x + 5, y + 5] for x, y, _ in found], np.float64)
    return Detections(xyxy.reshape(-1, 4), np.array([s for *_, s in found]), np.full(len(found), 3))


def run(frames: list[Detections], settings: BallSettings = SETTINGS) -> list[BallFrame]:
    track = BallTrack(settings)
    out = [f for frame in frames for f in track.push(frame)]
    return out + track.flush()


def positions(frames: list[BallFrame]) -> list[tuple[float, float] | None]:
    return [f.position for f in frames]


def test_every_frame_comes_out_once_and_in_order():
    frames = [balls((0, 0, 0.9)), NONE, balls((20, 0, 0.9)), NONE, NONE, NONE, NONE]
    assert len(run(frames)) == len(frames)


def test_output_waits_max_gap_plus_one_frames():
    track = BallTrack(SETTINGS)
    released = [len(track.push(balls((0, 0, 0.9)))) for _ in range(5)]
    assert released == [0, 0, 0, 1, 1]


def test_a_gap_of_max_gap_frames_is_filled_on_a_straight_line():
    frames = [balls((0, 0, 0.9)), NONE, NONE, balls((30, 0, 0.9))]
    out = run(frames)
    assert positions(out) == [(0, 0), (10, 0), (20, 0), (30, 0)]
    assert [f.filled for f in out] == [False, True, True, False]


def test_filling_can_be_turned_off_for_comparison():
    track = BallTrack(SETTINGS, fill_gaps=False)
    frames = [balls((0, 0, 0.9)), NONE, NONE, balls((30, 0, 0.9))]
    out = [f for frame in frames for f in track.push(frame)] + track.flush()
    assert positions(out) == [(0, 0), None, None, (30, 0)]


def test_a_longer_gap_is_left_empty():
    frames = [balls((0, 0, 0.9)), NONE, NONE, NONE, balls((40, 0, 0.9))]
    assert positions(run(frames)) == [(0, 0), None, None, None, (40, 0)]


def test_a_weak_far_candidate_does_not_start_a_ball():
    assert positions(run([balls((0, 0, 0.2))])) == [None]


def test_the_candidate_near_the_prediction_wins_over_a_stronger_one_far_away():
    # The ball moves 10 px a frame. A spare ball elsewhere scores higher, but is out of reach.
    frames = [
        balls((0, 0, 0.9)),
        balls((10, 0, 0.9)),
        balls((20, 0, 0.2), (500, 300, 0.95)),
    ]
    assert positions(run(frames))[2] == (20, 0)


def test_a_jump_beyond_reach_is_not_the_ball():
    # Reach is 3 ball widths (30 px) per frame; 100 px away is something else.
    frames = [balls((0, 0, 0.9)), balls((100, 0, 0.95))]
    assert positions(run(frames)) == [(0, 0), None]


def test_after_losing_it_a_strong_candidate_anywhere_restarts():
    frames = [balls((0, 0, 0.9)), NONE, NONE, NONE, balls((900, 0, 0.9))]
    assert positions(run(frames))[-1] == (900, 0)


@pytest.mark.parametrize("max_gap", [0, 1, 3])
def test_no_frames_are_lost_whatever_the_gap_setting(max_gap):
    settings = BallSettings(start_score=0.5, gate_widths=3, max_gap=max_gap)
    frames = [balls((i * 5.0, 0, 0.9)) if i % 3 else NONE for i in range(20)]
    assert len(run(frames, settings)) == 20
