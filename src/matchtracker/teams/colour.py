"""Baseline: the colour of a player's shirt, with the grass removed."""

import cv2
import numpy as np
from numpy.typing import NDArray

from matchtracker.config import TeamSettings

Image = NDArray[np.uint8]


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
    return out
