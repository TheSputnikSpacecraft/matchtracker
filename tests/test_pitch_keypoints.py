import numpy as np
import pytest

from matchtracker.config import load_keypoints
from matchtracker.data.soccernet import LabelledFrame, LabelledObject
from matchtracker.pitch.calibrate import apply, calibrate, project
from matchtracker.pitch.geometry import flip_index, landmarks, marks
from matchtracker.pitch.keypoints import (
    MISSING,
    VISIBLE,
    HomographyHold,
    homography_from_keypoints,
    keypoint_label,
)

LANDMARKS = landmarks(105, 68)
USE = load_keypoints().use

# A made-up camera: pitch metres -> image pixels, looking at the left half.
TO_IMAGE = np.array([[14.0, -3.0, 1500.0], [0.5, 9.0, 600.0], [0.0004, -0.0012, 1.0]])
TRUE_H = np.linalg.inv(TO_IMAGE)  # image -> pitch, as the code stores it


def test_landmarks_are_symmetric_and_flip_onto_each_other():
    flip = flip_index(LANDMARKS)
    assert len(LANDMARKS) == len(set(LANDMARKS)) == 33
    for i, j in enumerate(flip):
        assert LANDMARKS[j] == (-LANDMARKS[i][0] + 0.0, LANDMARKS[i][1])
        assert flip[j] == i


def test_labels_mark_landmarks_outside_the_picture_missing():
    label = keypoint_label(TRUE_H, LANDMARKS, 1920, 1080)
    seen = [v for *_, v in label]
    assert VISIBLE in seen and MISSING in seen
    for (x, y, v), pixel in zip(label, project(TRUE_H, LANDMARKS), strict=True):
        if v == VISIBLE:
            assert (x * 1920, y * 1080) == pytest.approx(tuple(pixel))


def test_labels_do_not_depend_on_the_homographys_sign():
    # A homography and its negative are the same mapping; labels must not change.
    assert keypoint_label(-TRUE_H, LANDMARKS, 1920, 1080) == keypoint_label(
        TRUE_H, LANDMARKS, 1920, 1080
    )


def test_found_keypoints_give_back_the_homography():
    pixels = project(TRUE_H, LANDMARKS)
    keypoints = np.c_[pixels, np.ones(len(pixels))]
    h = homography_from_keypoints(keypoints, LANDMARKS, USE)
    assert h is not None
    probe = np.array([[900.0, 700.0], [300.0, 400.0]])
    assert apply(h, probe) == pytest.approx(apply(TRUE_H, probe), abs=0.01)


def test_one_wrong_keypoint_is_outvoted():
    pixels = project(TRUE_H, LANDMARKS)[:12]
    pixels[0] += 300  # badly misplaced
    keypoints = np.c_[pixels, np.ones(len(pixels))]
    h = homography_from_keypoints(keypoints, LANDMARKS[:12], USE)
    assert h is not None
    assert apply(h, pixels[1:2]) == pytest.approx(np.array([LANDMARKS[1]]), abs=0.05)


def test_too_few_or_collinear_keypoints_give_nothing():
    pixels = project(TRUE_H, LANDMARKS)
    keypoints = np.c_[pixels, np.ones(len(pixels))]
    assert homography_from_keypoints(keypoints[:3], LANDMARKS[:3], USE) is None
    on_halfway_line = [0, 1, 2, 3, 4]  # all at x = 0
    assert (
        homography_from_keypoints(
            keypoints[on_halfway_line], [LANDMARKS[i] for i in on_halfway_line], USE
        )
        is None
    )
    weak = keypoints.copy()
    weak[:, 2] = 0.1
    assert homography_from_keypoints(weak, LANDMARKS, USE) is None


def test_a_homography_that_films_the_car_park_is_rejected():
    pixels = project(TRUE_H, LANDMARKS)
    keypoints = np.c_[pixels, np.ones(len(pixels))]
    keypoints[:, :2] += [5000, 0]  # every keypoint shifted far off: the centre maps off-pitch
    assert homography_from_keypoints(keypoints, LANDMARKS, USE) is None


def test_calibration_recovers_a_camera_from_line_points():
    """Label a frame as SoccerNet would (line points and people), then fit it back."""
    pitch_marks = marks(105, 68)

    def labelled(xs: np.ndarray, ys: np.ndarray) -> tuple:
        """Points along a pitch line as SoccerNet stores them: image position, scaled 0-1."""
        return tuple(map(tuple, project(TRUE_H, np.c_[xs, ys].tolist()) / [1920, 1080]))

    along = np.linspace(-50, -40, 5)
    lines = {
        "Side line top": labelled(along, np.full(5, -34.0)),
        "Big rect. left top": labelled(along, np.full(5, -20.16)),
        "Big rect. left main": labelled(np.full(5, -36.0), np.linspace(-15, 15, 5)),
    }
    people = []
    for k, place in enumerate(
        [(-45.0, -10.0), (-30.0, 5.0), (-40.0, 20.0), (-20.0, -15.0), (-25.0, 25.0)]
    ):
        fx, fy = project(TRUE_H, [place])[0]
        people.append(LabelledObject(k, "player", None, (fx - 10, fy - 60, 20, 60), place))
    frame = LabelledFrame("000001.jpg", 1920, 1080, tuple(people), lines)
    fitted = calibrate(frame, pitch_marks, person_weight=0.5, robust_scale_m=0.5)
    assert fitted is not None
    assert fitted.line_error_m < 0.01
    probe = np.array([[1000.0, 800.0]])
    assert apply(fitted.homography, probe) == pytest.approx(apply(TRUE_H, probe), abs=0.05)


def test_hold_keeps_the_last_fit_only_briefly_and_never_across_a_cut() -> None:
    fit = np.eye(3)
    hold = HomographyHold(max_frames=2)
    assert hold.update(None) is None  # nothing to hold yet
    assert hold.update(fit) is fit
    assert hold.update(None) is fit
    assert hold.update(None) is fit
    assert hold.update(None) is None  # held 2 frames, then dropped
    assert hold.update(fit) is fit
    assert hold.update(None, cut=True) is None  # a new shot: the old view means nothing
