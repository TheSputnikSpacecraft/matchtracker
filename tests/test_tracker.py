from matchtracker.detection.classes import PLAYER, REFEREE
from matchtracker.tracking.tracker import RoleVotes


def test_one_wrong_guess_does_not_change_a_role():
    roles = RoleVotes()
    guesses = [REFEREE, REFEREE, PLAYER, REFEREE]
    assert [roles.vote(1, g) for g in guesses] == [REFEREE] * 4


def test_people_vote_separately():
    roles = RoleVotes()
    roles.vote(1, REFEREE)
    assert roles.vote(2, PLAYER) == PLAYER


# The trackers come from Ultralytics, which CI does not install (no PyTorch there).
def _tracker(method: str):
    import pytest

    pytest.importorskip("ultralytics")
    from matchtracker.config import TrackingSettings
    from matchtracker.tracking.tracker import PlayerTracker

    settings = TrackingSettings(
        method=method,
        camera_motion="sparseOptFlow" if method == "botsort" else "none",
        high_threshold=0.25,
        low_threshold=0.1,
        new_track_threshold=0.25,
        lost_frames=30,
        match_threshold=0.8,
    )
    return PlayerTracker(settings)


def _follow_through_a_sudden_pan(method: str) -> list[list[int]]:
    """A player stands still. The camera is still for 4 frames, then suddenly pans, so in
    the picture the player jumps 60 px left each frame."""
    import numpy as np

    from matchtracker.detection.detector import Detections

    tracker, ids, left = _tracker(method), [], 1000.0
    for t in range(10):
        shift = 0 if t < 4 else -60
        left += shift
        box = Detections(np.array([[left, 500, left + 40, 600]]), np.ones(1), np.zeros(1))
        motion = np.array([[1.0, 0, shift], [0, 1, 0]])
        ids.append([track.id for track in tracker.update(box, (1080, 1920), motion)])
    return ids


def test_camera_motion_keeps_the_id_through_a_sudden_pan():
    assert _follow_through_a_sudden_pan("botsort") == [[1]] * 10


def test_without_camera_motion_a_sudden_pan_loses_the_player():
    # The tracker expects the player to stay put; a 40 px box moved 60 px no longer overlaps.
    # (A steady pan is learnt by the Kalman filter within a few frames; a sudden one is not.)
    ids = _follow_through_a_sudden_pan("bytetrack")
    assert ids[:4] == [[1]] * 4
    assert [1] not in ids[4:]
