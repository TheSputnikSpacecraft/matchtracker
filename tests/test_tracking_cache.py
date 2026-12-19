import numpy as np

from matchtracker.data.soccernet import LabelledClip, LabelledFrame, LabelledObject
from matchtracker.data.tracking_cache import NO_TEAM, CachedClip, Truth
from matchtracker.detection.classes import BALL, PLAYER, REFEREE
from matchtracker.detection.detector import Detections


def make_clip() -> LabelledClip:
    first = (
        LabelledObject(5, "player", "right", (10, 20, 4, 8), None),
        LabelledObject(9, "ball", None, (1, 1, 2, 2), None),
    )
    second = (LabelledObject(6, "referee", None, (0, 0, 1, 1), None),)
    frames = (
        LabelledFrame("000001.jpg", 200, 100, first, {}),
        LabelledFrame("000002.jpg", 200, 100, (), {}),
        LabelledFrame("000003.jpg", 200, 100, second, {}),
    )
    return LabelledClip("SNGS-001", "8", 25, frames)


def make_cached() -> CachedClip:
    truth = Truth.from_clip(make_clip())
    found = Detections(np.array([[0.0, 0, 1, 1], [2, 2, 3, 3]]), np.array([0.9, 0.4]), np.zeros(2))
    shift = np.eye(2, 3)
    shift[0, 2] = 7
    motion = {1: np.stack([np.eye(2, 3), shift, np.eye(2, 3)])}
    found_frame = np.array([0, 2], np.int32)
    return CachedClip("SNGS-001", "8", 3, 100, 200, truth, found, found_frame, motion)


def test_labels_become_corner_boxes_with_class_and_team_numbers():
    truth = Truth.from_clip(make_clip())
    assert truth.frame.tolist() == [0, 0, 2]
    assert truth.xyxy[0].tolist() == [10, 20, 14, 28]
    assert truth.cls.tolist() == [PLAYER, BALL, REFEREE]
    assert truth.team.tolist() == [1, NO_TEAM, NO_TEAM]


def test_rows_are_found_by_frame():
    clip = make_cached()
    assert clip.people_at(0).track_id.tolist() == [5]  # the ball is not a person
    assert len(clip.people_at(1).track_id) == 0
    assert clip.found_at(1).scores.tolist() == []
    assert clip.found_at(2).scores.tolist() == [0.4]
    assert clip.balls_at(0).tolist() == [[1, 1, 3, 3]]
    assert len(clip.balls_at(2)) == 0


def test_save_and_load_give_the_same_clip(tmp_path):
    path = tmp_path / "SNGS-001.partial"
    make_cached().save(path)
    assert path.exists()  # numpy did not add ".npz" to the name
    loaded = CachedClip.load(path)
    assert (loaded.name, loaded.game_id, loaded.frames, loaded.height) == ("SNGS-001", "8", 3, 100)
    assert np.array_equal(loaded.truth.xyxy, make_cached().truth.xyxy)
    assert loaded.found_at(0).scores.tolist() == [np.float32(0.9)]
    assert loaded.motion[1][1][0, 2] == 7
