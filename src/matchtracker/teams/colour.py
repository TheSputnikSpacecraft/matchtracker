"""Baseline: the colour of a player's shirt, with the grass removed."""

import cv2
import numpy as np
from numpy.typing import NDArray

from matchtracker.config import TeamSettings

Image = NDArray[np.uint8]


def to_lab_units(lab: NDArray[np.float64]) -> NDArray[np.float64]:
    """OpenCV's 8-bit Lab stores L as 0-255 and a, b offset by 128. Proper Lab has L in 0-100
    and a, b around 0, which is the scale the "equal steps look equally different" property
    holds in. Without this, brightness counts 2.55 times too much: a shirt in shadow lands
    nearer a different kit than its own one in the sun."""
    return np.column_stack([lab[:, 0] * 100 / 255, lab[:, 1] - 128, lab[:, 2] - 128])


def shirt_colours(crops: list[Image], settings: TeamSettings) -> NDArray[np.float64]:
    """One colour per player crop: the median of the shirt area, in Lab (N x 3).

    Lab separates brightness from colour, and equal steps look about equally different to
    people, so distances between kits make sense. The median ignores a stray arm or number.
    """
    out = np.zeros((len(crops), 3))
    for i, crop in enumerate(crops):
        height, width = crop.shape[:2]
        top, bottom = (round(height * f) for f in settings.shirt_rows)
        left, right = (round(width * f) for f in settings.shirt_columns)
        shirt = crop[top:bottom, left:right]
        hsv = cv2.cvtColor(shirt, cv2.COLOR_BGR2HSV).reshape(-1, 3)
        low, high = settings.grass_hue
        grass = (hsv[:, 0] >= low) & (hsv[:, 0] <= high) & (hsv[:, 1] >= settings.grass_saturation)
        lab = cv2.cvtColor(shirt, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float64)
        kept = lab[~grass] if (~grass).sum() >= settings.min_shirt_pixels else lab
        out[i] = np.median(kept, axis=0)
    return to_lab_units(out)
