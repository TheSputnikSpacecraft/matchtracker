"""Parse SoccerTrack v2 box and calibration files.

Boxes cover the 22 players only: no ball and no referees. Frames are numbered from 0.
"""

import csv
import re
from collections import defaultdict
from collections.abc import Iterable, Mapping

from matchtracker.data.soccernet import LabelledObject

_POINT = re.compile(r"^\(([\d.]+),\s*([\d.]+)\)$")


def parse_boxes(rows: Iterable[str]) -> dict[int, tuple[LabelledObject, ...]]:
    """Read MOT rows (``frame,id,x,y,w,h,...``) into objects per frame.

    The file does not mark goalkeepers or teams, so everyone is a "player" with no team.
    """
    frames: dict[int, list[LabelledObject]] = defaultdict(list)
    for frame, track_id, x, y, w, h, *_ in csv.reader(rows):
        box = (float(x), float(y), float(w), float(h))
        frames[int(frame)].append(LabelledObject(int(track_id), "player", None, box, None))
    return {frame: tuple(objects) for frame, objects in frames.items()}


def parse_keypoints(
    raw: Mapping[str, list[float]], length_m: float, width_m: float
) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    """Return (image pixel, pitch metre) pairs.

    The file measures from a pitch corner. We shift the origin to the centre spot so both
    datasets share one coordinate system.
    """
    pairs = []
    for name, (px, py) in raw.items():
        match = _POINT.match(name)
        if not match:
            raise ValueError(f"unexpected keypoint name: {name!r}")
        x, y = float(match.group(1)), float(match.group(2))
        pairs.append(((float(px), float(py)), (x - length_m / 2, y - width_m / 2)))
    return pairs
