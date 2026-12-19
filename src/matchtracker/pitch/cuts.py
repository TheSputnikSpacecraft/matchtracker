"""Spot camera cuts: the picture's colours change all at once.

Within one shot, consecutive frames have nearly the same mix of colours. At a cut to
another camera (or a replay) the mix jumps. Tracks and the homography must then start
afresh: positions from the old shot mean nothing in the new one.
"""

import cv2
import numpy as np
from numpy.typing import NDArray

HUE_BINS, SATURATION_BINS = 16, 8
SMALL = (160, 90)  # colours do not need detail; shrinking makes it cheap


def colour_histogram(image: NDArray[np.uint8]) -> NDArray[np.float32]:
    """Share of pixels in each hue x saturation bin (sums to 1)."""
    hsv = cv2.cvtColor(cv2.resize(image, SMALL, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [HUE_BINS, SATURATION_BINS], [0, 180, 0, 256])
    return np.asarray(hist.ravel() / max(float(hist.sum()), 1.0), np.float32)


def change(a: NDArray[np.float32], b: NDArray[np.float32]) -> float:
    """0 for the same colours, up to 1 for none in common (Bhattacharyya distance)."""
    return float(cv2.compareHist(a, b, cv2.HISTCMP_BHATTACHARYYA))


class CutDetector:
    def __init__(self, threshold: float) -> None:
        self._threshold = threshold
        self._last: NDArray[np.float32] | None = None

    def __call__(self, image: NDArray[np.uint8]) -> bool:
        """True if this frame starts a new shot."""
        return self.check(colour_histogram(image))

    def check(self, histogram: NDArray[np.float32]) -> bool:
        cut = self._last is not None and change(self._last, histogram) > self._threshold
        self._last = histogram
        return cut
