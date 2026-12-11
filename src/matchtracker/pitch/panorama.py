"""Map panorama pixels to pitch metres.

A homography is a 3x3 matrix mapping one flat plane to another, but it needs straight lines
to stay straight. The stitched panorama bends them, so mapping takes two steps:

1. Lens: treat the panorama as a sphere around the camera. A pixel's offset from the centre
   is an angle, and the tangent of that angle gives a flat, undistorted view.
2. Homography: map that flat view to the pitch.

The lens has two unknowns, its focal length and vertical centre. A search finds the values
that minimise the error on reference points with known pitch positions. The horizontal centre
is not an unknown: shifting it equals turning the camera sideways, and the homography already
absorbs any rotation.
"""

from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import minimize

Array = NDArray[np.float64]

_MAX_ANGLE = np.radians(85)  # the tangent explodes at 90 degrees
_SCALE = 1000.0  # keeps flat coordinates pixel-sized, which is better for OpenCV's solver
_MIN_POINTS = 8
_FAILED = 1e3  # error assigned to impossible lenses during the search


@dataclass(frozen=True)
class SphericalLens:
    focal: float
    cx: float
    cy: float

    def flatten(self, pixels: Array) -> Array:
        """Undistort N x 2 pixels. Points too far off-axis become NaN."""
        theta = (pixels[:, 0] - self.cx) / self.focal
        phi = (pixels[:, 1] - self.cy) / self.focal
        flat = np.column_stack([np.tan(theta), np.tan(phi) / np.cos(theta)]) * _SCALE
        flat[(np.abs(theta) > _MAX_ANGLE) | (np.abs(phi) > _MAX_ANGLE)] = np.nan
        return flat


def _fit_homography(source: Array, target: Array) -> Array | None:
    if not np.isfinite(source).all():
        return None
    matrix, _ = cv2.findHomography(source, target)
    return None if matrix is None else np.asarray(matrix, np.float64)


def _apply(matrix: Array, points: Array) -> Array:
    return np.asarray(cv2.perspectiveTransform(points[None], matrix)[0], np.float64)


@dataclass(frozen=True)
class PanoramaMapper:
    lens: SphericalLens
    homography: Array

    @classmethod
    def fit(
        cls, pixels: ArrayLike, metres: ArrayLike, image_size: tuple[int, int]
    ) -> "PanoramaMapper":
        """Fit to matching points. ``image_size`` is (width, height)."""
        px, m = np.asarray(pixels, np.float64), np.asarray(metres, np.float64)
        if len(px) != len(m) or len(px) < _MIN_POINTS:
            raise ValueError(f"need at least {_MIN_POINTS} matching points")
        width, height = image_size

        def error(params: ArrayLike) -> float:
            focal, cy = np.asarray(params, np.float64)
            if focal <= 0:
                return _FAILED
            flat = SphericalLens(focal, width / 2, cy).flatten(px)
            matrix = _fit_homography(flat, m)
            if matrix is None:
                return _FAILED
            return float(np.linalg.norm(_apply(matrix, flat) - m, axis=1).mean())

        # A coarse grid first: Nelder-Mead only walks downhill, so it needs a good start.
        starts = [
            (width * f, height * c)
            for f in (0.32, 0.36, 0.4, 0.5, 0.7, 1.0)
            for c in (0.0, 0.25, 0.5, 0.75)
        ]
        start = min(starts, key=error)
        best = minimize(error, start, method="Nelder-Mead", options={"maxiter": 800})
        lens = SphericalLens(float(best.x[0]), width / 2, float(best.x[1]))
        matrix = _fit_homography(lens.flatten(px), m)
        if matrix is None:
            raise ValueError("could not fit a homography to these points")
        return cls(lens, matrix)

    def to_pitch(self, pixels: ArrayLike) -> Array:
        """Map N x 2 pixels to metres from the centre spot. Unmappable points become NaN."""
        points = np.asarray(pixels, np.float64).reshape(-1, 2)
        out = np.full_like(points, np.nan)
        flat = self.lens.flatten(points)
        ok = np.isfinite(flat).all(axis=1)
        if ok.any():
            out[ok] = _apply(self.homography, flat[ok])
        return out


def on_pitch(points: Array, length_m: float, width_m: float, margin_m: float) -> NDArray[np.bool_]:
    """True for points on the pitch or within the margin. NaN counts as off."""
    limit = np.array([length_m / 2 + margin_m, width_m / 2 + margin_m])
    return np.asarray((np.abs(points) <= limit).all(axis=1))
