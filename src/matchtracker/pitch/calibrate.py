"""Work out one frame's image-to-pitch homography from SoccerNet's labels.

SoccerNet gives no camera parameters, but it does label points along each pitch line and
each person's position in metres. The homography is fitted so that every labelled line
point lands on its line (a far touchline point on y = -34 m, a centre-circle point 9.15 m
from the spot) and every person's feet land where they are labelled. Line points are spread
across the picture, so they pin the far side down far better than a cluster of players.

The result is used to make training labels for the keypoint model, and to judge it.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray
from scipy.optimize import least_squares

from matchtracker.data.soccernet import LabelledFrame
from matchtracker.pitch.geometry import Mark, StraightLine

Homography = NDArray[np.float64]  # 3 x 3, image pixels -> pitch metres


def apply(h: Homography, points: NDArray[np.float64]) -> NDArray[np.float64]:
    """Map N x 2 points through ``h``."""
    if len(points) == 0:
        return np.zeros((0, 2))
    return np.asarray(cv2.perspectiveTransform(points.reshape(-1, 1, 2), h)[:, 0])


def _mark_error(mark: Mark, pitch: NDArray[np.float64]) -> NDArray[np.float64]:
    """Distance in metres from each point to the line or circle."""
    if isinstance(mark, StraightLine):
        return np.asarray(pitch @ np.array([mark.a, mark.b]) - mark.c)
    return np.asarray(np.hypot(pitch[:, 0] - mark.x, pitch[:, 1] - mark.y) - mark.radius)


@dataclass(frozen=True)
class Calibration:
    homography: Homography
    line_error_m: float  # median distance of the labelled line points from their lines
    person_error_m: float  # median distance of the labelled people from their positions
    line_points: int


def calibrate(
    frame: LabelledFrame,
    pitch_marks: dict[str, Mark],
    person_weight: float,
    robust_scale_m: float,
    previous: Homography | None = None,
) -> Calibration | None:
    """Fit from the labelled people's positions, or, with fewer than 4 of them, from
    ``previous`` (the frame before: the camera moves little between frames). None if
    neither is available."""
    people = [o for o in frame.objects if o.pitch_xy is not None and o.cls != "ball"]
    feet = np.array([(o.xywh[0] + o.xywh[2] / 2, o.xywh[1] + o.xywh[3]) for o in people])
    places = np.array([o.pitch_xy for o in people], np.float64).reshape(-1, 2)
    start = None
    if len(people) >= 4:
        start, _ = cv2.findHomography(feet, places, cv2.RANSAC, robust_scale_m * 2)
    if start is None:
        start = previous
    if start is None:
        return None
    feet = feet.reshape(-1, 2)

    lines: list[tuple[Mark, NDArray[np.float64]]] = []
    for name, points in frame.lines.items():
        if name in pitch_marks and points:
            pixels = np.array(points, np.float64) * [frame.width, frame.height]
            lines.append((pitch_marks[name], pixels))

    def residuals(params: NDArray[np.float64]) -> NDArray[np.float64]:
        h = np.append(params, 1.0).reshape(3, 3)
        parts = [_mark_error(mark, apply(h, pixels)) for mark, pixels in lines]
        parts.append(person_weight * (apply(h, feet) - places).ravel())
        return np.concatenate(parts)

    # soft_l1: errors past robust_scale_m count less, so one bad label cannot drag the fit.
    start = start / start[2, 2]
    fit = least_squares(residuals, start.ravel()[:8], loss="soft_l1", f_scale=robust_scale_m)
    h = np.append(fit.x, 1.0).reshape(3, 3)
    line_errors = [np.abs(_mark_error(m, apply(h, p))) for m, p in lines]
    flat = np.concatenate(line_errors) if line_errors else np.zeros(0)
    return Calibration(
        homography=h,
        line_error_m=float(np.median(flat)) if len(flat) else float("nan"),
        person_error_m=float(np.median(np.linalg.norm(apply(h, feet) - places, axis=1)))
        if len(people)
        else float("nan"),
        line_points=len(flat),
    )


def project(h: Homography, pitch_points: Sequence[tuple[float, float]]) -> NDArray[np.float64]:
    """Where pitch points (metres) appear in the image (pixels): the inverse mapping."""
    return apply(np.linalg.inv(h), np.array(pitch_points, np.float64))
