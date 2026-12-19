"""Split a wide frame into overlapping tiles and merge the results.

YOLO shrinks its input, so a distant player in a 4096 px panorama becomes a few pixels.
Running it on tiles keeps full resolution. Tiles overlap so a player on a seam is whole in
at least one of them.
"""

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]


def tile_starts(total: int, tile: int, overlap: int) -> list[int]:
    """Left edges of evenly spaced tiles covering ``total`` pixels."""
    if not 0 <= overlap < tile:
        raise ValueError("overlap must be at least 0 and smaller than the tile")
    if total <= tile:
        return [0]
    count = math.ceil((total - overlap) / (tile - overlap))
    return [i * (total - tile) // (count - 1) for i in range(count)]


def merge_tiles(
    boxes: Array, scores: Array, groups: NDArray[Any], tiles: Array, max_overlap: float
) -> NDArray[np.intp]:
    """Indices to keep after removing objects seen in two tiles, best score first.

    Only boxes in the same group (people or balls) are compared.

    Overlap is intersection over the *smaller* box, not IoU: half a player cut by a seam
    lies entirely inside the full box, yet their IoU is low. Boxes from the same tile are
    never merged here, because YOLO has already removed its own duplicates.
    """
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    kept: list[int] = []
    for i in np.argsort(-scores, kind="stable"):
        for k in kept:
            if tiles[i] == tiles[k] or groups[i] != groups[k]:
                continue
            size = np.minimum(boxes[i, 2:], boxes[k, 2:]) - np.maximum(boxes[i, :2], boxes[k, :2])
            smaller = min(areas[i], areas[k])
            if size.min() > 0 and size.prod() >= max_overlap * smaller:
                break
        else:
            kept.append(int(i))
    return np.array(kept, dtype=np.intp)


def rows_around(ys: Sequence[float], margin: int, height: int) -> tuple[int, int]:
    """Image rows from ``margin`` above the highest point to ``margin`` below the lowest.

    Each camera frames the pitch differently, so the rows to search come from that match's
    own calibration points, not from fixed numbers.
    """
    top = max(0, int(min(ys)) - margin)
    bottom = min(height, int(max(ys)) + margin + 1)
    return top, bottom
