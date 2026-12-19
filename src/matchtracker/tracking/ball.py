"""Follow one ball through the frames, and fill short gaps where it was missed.

Each frame may have several ball candidates (spare balls, heads, socks) or none. We keep a
prediction of where the ball should be (last position plus its last velocity) and accept the
best candidate close to it. Distances are counted in ball widths, so the same settings work
for a 13 px ball on TV and a 6 px ball in the panorama.

A gap can only be filled once the ball is seen again, so output is held back ``max_gap + 1``
frames: a frame is released when nothing that happens later can change it.
"""

from collections import deque
from dataclasses import dataclass

import numpy as np

from matchtracker.config import BallSettings
from matchtracker.detection.detector import Detections

Position = tuple[float, float]  # centre, in pixels


@dataclass(frozen=True)
class BallFrame:
    position: Position | None
    filled: bool = False  # True if drawn between two sightings, not seen in this frame


class BallTrack:
    def __init__(self, settings: BallSettings, fill_gaps: bool = True) -> None:
        """``fill_gaps=False`` only exists to measure what filling adds."""
        self._s = settings
        self._fill_gaps = fill_gaps
        self._last: Position | None = None
        self._velocity = (0.0, 0.0)  # pixels per processed frame
        self._width = 0.0
        self._missed = 0
        self._pending: deque[Position | None] = deque()  # not yet released, oldest first

    def _choose(self, balls: Detections) -> int | None:
        """Index of the accepted candidate, or None."""
        if len(balls.scores) == 0:
            return None
        centres = (balls.xyxy[:, :2] + balls.xyxy[:, 2:]) / 2
        if self._last is not None:
            steps = self._missed + 1
            expected = np.add(self._last, np.multiply(self._velocity, steps))
            distance = np.linalg.norm(centres - expected, axis=1)
            reach = self._s.gate_widths * self._width * steps
            near = np.flatnonzero(distance <= reach)
            if len(near):
                return int(near[np.argmax(balls.scores[near])])
            return None
        best = int(np.argmax(balls.scores))
        return best if balls.scores[best] >= self._s.start_score else None

    def push(self, balls: Detections) -> list[BallFrame]:
        """Add one processed frame's ball detections; return the frames now final."""
        chosen = self._choose(balls)
        if chosen is None:
            self._missed += 1
            if self._missed > self._s.max_gap:  # lost: the next ball starts afresh
                self._last, self._velocity = None, (0.0, 0.0)
            self._pending.append(None)
        else:
            box = balls.xyxy[chosen]
            centre = (float(box[0] + box[2]) / 2, float(box[1] + box[3]) / 2)
            if self._last is not None:
                steps = self._missed + 1
                self._velocity = (
                    (centre[0] - self._last[0]) / steps,
                    (centre[1] - self._last[1]) / steps,
                )
            self._last, self._width, self._missed = centre, float(box[2] - box[0]), 0
            self._pending.append(centre)
        return self._release(final=False)

    def flush(self) -> list[BallFrame]:
        """Release everything still held back (the video has ended)."""
        return self._release(final=True)

    def _release(self, final: bool) -> list[BallFrame]:
        out: list[BallFrame] = []
        # A sighting is released only once the next max_gap + 1 frames are known, so the end of
        # any fillable gap is already here.
        keep = 0 if final else self._s.max_gap + 1
        while len(self._pending) > keep:
            head = self._pending.popleft()
            if head is not None:
                out.append(BallFrame(head))
                out.extend(self._fill_after(head))
            else:
                out.append(BallFrame(None))
        return out

    def _fill_after(self, start: Position) -> list[BallFrame]:
        """If the ball reappears within ``max_gap`` frames, draw it on the line between."""
        gap = 0
        while gap < len(self._pending) and self._pending[gap] is None:
            gap += 1
        if not self._fill_gaps or gap == 0 or gap == len(self._pending) or gap > self._s.max_gap:
            return []
        end = self._pending[gap]
        assert end is not None
        filled = []
        for k in range(1, gap + 1):
            share = k / (gap + 1)
            point = (start[0] + (end[0] - start[0]) * share, start[1] + (end[1] - start[1]) * share)
            filled.append(BallFrame(point, filled=True))
            self._pending.popleft()
        return filled
