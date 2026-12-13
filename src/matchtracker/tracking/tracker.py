"""Link boxes between frames so each person keeps one ID: ByteTrack or BoT-SORT.

Each track predicts where its box goes next (a Kalman filter). Confident detections are
matched to those predictions by overlap first; leftover tracks then try weak detections,
which are often the same player half hidden. BoT-SORT also shifts every prediction by the
camera's own movement, which matters when a TV camera pans.
"""

from collections import Counter, defaultdict
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
from numpy.typing import NDArray

from matchtracker.config import TrackingSettings
from matchtracker.detection.detector import Detections

Warp = NDArray[np.float64]  # 2 x 3 affine: how image points moved since the last frame
NO_MOTION: Warp = np.eye(2, 3)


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


class CameraMotion:
    """Estimates how the whole image moved since the previous call (sparse optical flow).

    It needs only the pictures, not the detections, so evaluation can compute it once per
    frame and save it (scripts/cache_tracking.py).
    """

    def __init__(self) -> None:
        from ultralytics.trackers.utils.gmc import GMC

        self._gmc = GMC(method="sparseOptFlow")

    def __call__(self, image: NDArray[np.uint8]) -> Warp:
        return np.asarray(self._gmc.apply(image), np.float64)


class _GivenMotion:
    """Takes the place of Ultralytics' own motion estimator inside BoT-SORT.

    Ultralytics would estimate motion from the image itself. Handing it a warp computed
    elsewhere lets saved motion be replayed without the frames.
    """

    method = "given"

    def __init__(self) -> None:
        self.warp = NO_MOTION

    def apply(self, raw_frame: object, detections: object = None) -> Warp:
        return self.warp

    def reset_params(self) -> None:
        self.warp = NO_MOTION


# Ultralytics only applies motion when it is handed an image; ours is never looked at.
_UNUSED_IMAGE = np.zeros((1, 1, 3), np.uint8)


class PlayerTracker:
    def __init__(self, settings: TrackingSettings) -> None:
        from ultralytics.trackers.bot_sort import BOTSORT
        from ultralytics.trackers.byte_tracker import BYTETracker

        args = SimpleNamespace(
            track_high_thresh=settings.high_threshold,
            track_low_thresh=settings.low_threshold,
            new_track_thresh=settings.new_track_threshold,
            track_buffer=settings.lost_frames,
            match_thresh=settings.match_threshold,
            fuse_score=True,
            # BoT-SORT only. Motion is handed in (below); the last four only matter with an
            # appearance model (re-identification), which is off: matching uses overlap only.
            gmc_method=None,
            proximity_thresh=0.5,
            appearance_thresh=0.8,
            with_reid=False,
            model="auto",
        )
        self._motion: _GivenMotion | None = None
        if settings.method == "botsort":
            self._tracker = BOTSORT(args)
            self._motion = _GivenMotion()
            self._tracker.gmc = self._motion
        else:
            self._tracker = BYTETracker(args)
        # IDs come from a counter shared by the whole process; restart it for each session.
        self._tracker.reset_id()
        self._roles = RoleVotes()

    def update(
        self, people: Detections, frame_size: tuple[int, int], motion: Warp | None = None
    ) -> list[Track]:
        """``frame_size`` is (height, width). ``motion`` is ignored by ByteTrack."""
        from ultralytics.engine.results import Boxes

        rows = np.column_stack([people.xyxy, people.scores, people.classes]).astype(np.float32)
        image = None
        if self._motion is not None:
            self._motion.warp = NO_MOTION if motion is None else motion
            image = _UNUSED_IMAGE
        # Each output row is: left, top, right, bottom, id, score, class, detection index.
        output = self._tracker.update(Boxes(rows, frame_size), image)
        return [
            Track(
                int(row[4]),
                self._roles.vote(int(row[4]), int(row[6])),
                (float(row[0]), float(row[1]), float(row[2]), float(row[3])),
            )
            for row in output
        ]
