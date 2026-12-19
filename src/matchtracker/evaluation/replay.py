"""Run a tracker over a saved clip (matchtracker.data.tracking_cache) and score it."""

from collections.abc import Callable

import numpy as np

from matchtracker.config import TrackingSettings
from matchtracker.data.tracking_cache import CachedClip
from matchtracker.detection.detector import Detections
from matchtracker.evaluation.tracking import IdBoxes, Raw, score_sequence
from matchtracker.tracking.tracker import PlayerTracker, Track

KeepTracks = Callable[[list[Track]], list[Track]]


def track_clip(
    clip: CachedClip,
    settings: TrackingSettings,
    stride: int,
    use_labels: bool = False,
    keep: KeepTracks | None = None,
) -> Raw:
    """Track every ``stride``-th frame and score the result against the labels.

    ``use_labels`` feeds the tracker the labelled boxes instead of our detections, so only
    the tracker's own mistakes remain. ``keep`` drops tracks before scoring, as the live
    demo drops people it places off the pitch.
    """
    tracker = PlayerTracker(settings)
    use_motion = settings.method == "botsort" and settings.camera_motion != "none"
    truth, found = [], []
    for t in range(0, clip.frames, stride):
        people = clip.people_at(t)
        if use_labels:
            ones = np.ones(len(people.cls))
            given = Detections(people.xyxy.astype(np.float64), ones, people.cls.astype(np.float64))
        else:
            given = clip.found_at(t).people()
        motion = clip.motion[stride][t] if use_motion else None
        tracks = tracker.update(given, (clip.height, clip.width), motion)
        if keep is not None:
            tracks = keep(tracks)
        truth.append(IdBoxes(people.track_id.astype(np.int64), people.xyxy.astype(np.float64)))
        found.append(
            IdBoxes(
                np.array([k.id for k in tracks], np.int64),
                np.array([k.xyxy for k in tracks], np.float64).reshape(-1, 4),
            )
        )
    return score_sequence(truth, found)
