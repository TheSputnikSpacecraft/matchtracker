"""ByteTrack: links boxes between frames so each person keeps one ID.

Each track predicts where its box goes next (a Kalman filter). Confident detections are
matched to those predictions by overlap first; leftover tracks then try weak detections,
which are often the same player half hidden.
"""

from collections import Counter, defaultdict
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np

from matchtracker.config import TrackingSettings
from matchtracker.detection.detector import Detections


@dataclass(frozen=True)
class Track:
    id: int
    role: int  # a person class from matchtracker.detection.classes
    xyxy: tuple[float, float, float, float]

    @property
    def foot(self) -> tuple[float, float]:
        """Bottom centre of the box: roughly where the player touches the ground."""
        left, _, right, bottom = self.xyxy
        return (left + right) / 2, bottom


class RoleVotes:
    """Settles each person's role by majority.

    The detector may call someone a player in one frame and a referee in the next. Nobody
    changes role mid-match, so the most common answer so far wins.
    """

    def __init__(self) -> None:
        self._votes: defaultdict[int, Counter[int]] = defaultdict(Counter)

    def vote(self, track_id: int, role: int) -> int:
        votes = self._votes[track_id]
        votes[role] += 1
        return votes.most_common(1)[0][0]


class PlayerTracker:
    def __init__(self, settings: TrackingSettings) -> None:
        from ultralytics.trackers.byte_tracker import BYTETracker

        self._tracker = BYTETracker(
            SimpleNamespace(
                track_high_thresh=settings.high_threshold,
                track_low_thresh=settings.low_threshold,
                new_track_thresh=settings.new_track_threshold,
                track_buffer=settings.lost_frames,
                match_thresh=settings.match_threshold,
                fuse_score=True,
            )
        )
        # IDs come from a counter shared by the whole process; restart it for each session.
        self._tracker.reset_id()
        self._roles = RoleVotes()

    def update(self, people: Detections, frame_size: tuple[int, int]) -> list[Track]:
        """``frame_size`` is (height, width)."""
        from ultralytics.engine.results import Boxes

        rows = np.column_stack([people.xyxy, people.scores, people.classes]).astype(np.float32)
        # Each output row is: left, top, right, bottom, id, score, class, detection index.
        output = self._tracker.update(Boxes(rows, frame_size))
        return [
            Track(
                int(row[4]),
                self._roles.vote(int(row[4]), int(row[6])),
                (float(row[0]), float(row[1]), float(row[2]), float(row[3])),
            )
            for row in output
        ]
