"""Pitch keypoints: labels for training, and a homography from what the model finds.

The model learns where the landmarks of matchtracker.pitch.geometry appear in a picture.
Four or more found landmarks, with their known positions in metres, give the homography.
RANSAC fits it from random groups of four and keeps the fit most points agree with, so a
few misplaced keypoints do not spoil it.
"""

from collections.abc import Sequence

import cv2
import numpy as np
from numpy.typing import NDArray

from matchtracker.config import KeypointUseSettings
from matchtracker.pitch.calibrate import Homography, apply, project

VISIBLE, MISSING = 2, 0  # YOLO pose visibility flags


def keypoint_label(
    h: Homography, points: Sequence[tuple[float, float]], width: int, height: int
) -> list[tuple[float, float, int]]:
    """Each landmark's place in the picture, scaled 0-1, or (0, 0, MISSING) if outside it."""
    # A landmark behind the camera would project to a mirrored place. The homography's
    # last row tells the two sides apart, but its overall sign is arbitrary, so compare
    # with the spot the middle of the picture shows, which is in front by definition.
    inverse = np.linalg.inv(h)
    in_view = apply(h, np.array([[width / 2, height / 2]]))[0]
    front = np.sign(np.append(in_view, 1.0) @ inverse[2])
    depth = front * (np.c_[np.array(points), np.ones(len(points))] @ inverse[2])
    out = []
    for (x, y), d in zip(project(h, points), depth, strict=True):
        if d > 0 and 0 <= x < width and 0 <= y < height:
            out.append((float(x / width), float(y / height), VISIBLE))
        else:
            out.append((0.0, 0.0, MISSING))
    return out


def homography_from_keypoints(
    keypoints: NDArray[np.float64],
    points: Sequence[tuple[float, float]],
    settings: KeypointUseSettings,
    image_size: tuple[int, int] = (1920, 1080),
    pitch_size: tuple[float, float] = (105.0, 68.0),
) -> Homography | None:
    """``keypoints``: K x 3 (x, y in pixels, confidence), in landmark order. None if too few
    confident keypoints, if they all lie on one line (a homography needs spread), or if the
    result puts the middle of the picture far off the pitch."""
    found = keypoints[:, 2] >= settings.min_confidence
    if found.sum() < settings.min_keypoints:
        return None
    pixels = keypoints[found, :2].astype(np.float64)
    metres = np.array(points, np.float64)[found]
    centred = metres - metres.mean(axis=0)
    if np.linalg.matrix_rank(centred, tol=1.0) < 2:  # all within 1 m of one line
        return None
    found_h, inliers = cv2.findHomography(pixels, metres, cv2.RANSAC, settings.ransac_threshold_m)
    if found_h is None or inliers is None or inliers.sum() < settings.min_keypoints:
        return None
    h: Homography = np.asarray(found_h, np.float64)
    centre = apply(h, np.array([[image_size[0] / 2, image_size[1] / 2]]))[0]
    limit = np.array(pitch_size) / 2 + settings.max_centre_outside_m
    if not np.all(np.abs(centre) <= limit):
        return None
    return h
