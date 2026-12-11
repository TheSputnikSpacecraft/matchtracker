"""Draw labels on a frame so a human can check them."""

import cv2
import numpy as np
from numpy.typing import NDArray

from matchtracker.data.soccernet import LabelledFrame, LabelledObject

Image = NDArray[np.uint8]

# Colours are BGR, OpenCV's channel order.
_LEFT, _RIGHT = (255, 140, 0), (60, 60, 255)
_REFEREE, _BALL, _LINE = (0, 255, 255), (255, 255, 255), (80, 220, 80)


def _colour(obj: LabelledObject) -> tuple[int, int, int]:
    if obj.cls == "ball":
        return _BALL
    if obj.cls == "referee":
        return _REFEREE
    return _LEFT if obj.team == "left" else _RIGHT


def draw_labels(image: Image, frame: LabelledFrame) -> Image:
    """Return a copy with pitch lines, boxes, IDs and pitch positions drawn."""
    out = image.copy()
    for points in frame.lines.values():
        pixels = np.array([(x * frame.width, y * frame.height) for x, y in points], np.int32)
        cv2.polylines(out, [pixels.reshape(-1, 1, 2)], False, _LINE, 2)
    for obj in frame.objects:
        x, y, w, h = (round(v) for v in obj.xywh)
        colour = _colour(obj)
        cv2.rectangle(out, (x, y), (x + w, y + h), colour, 2)
        text = f"{obj.cls[:2]}{obj.track_id}"
        if obj.pitch_xy:
            text += f" {obj.pitch_xy[0]:.0f},{obj.pitch_xy[1]:.0f}m"
        cv2.putText(out, text, (x, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour, 1, cv2.LINE_AA)
    return out
