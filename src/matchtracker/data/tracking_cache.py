"""Everything tracking evaluation needs from one SoccerNet clip, saved without the pictures.

Detecting and measuring camera motion need the frames and a GPU, so they run once on Kaggle
(scripts/cache_tracking.py). Trackers are then compared and tuned on a laptop from these
files. No images are stored: SoccerNet frames are not to be shared.
"""

from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from matchtracker.data.soccernet import LabelledClip
from matchtracker.detection.classes import BALL, CLASS_NAMES
from matchtracker.detection.detector import Detections

IntArray = NDArray[np.int32]
FloatArray = NDArray[np.float32]
TEAMS = ("left", "right")
NO_TEAM = -1


def _frame_bounds(frame: IntArray, frames: int) -> IntArray:
    """Rows of frame t are ``bounds[t]:bounds[t + 1]`` (rows are sorted by frame)."""
    return np.searchsorted(frame, np.arange(frames + 1)).astype(np.int32)


@dataclass(frozen=True)
class Truth:
    """Labelled boxes, one row each. ``frame`` is sorted."""

    frame: IntArray
    track_id: IntArray
    xyxy: FloatArray
    cls: IntArray  # ids from matchtracker.detection.classes
    team: IntArray  # index into TEAMS, or NO_TEAM

    @classmethod
    def from_clip(cls, clip: LabelledClip) -> "Truth":
        rows = [
            (
                t,
                o.track_id,
                *o.xywh,
                CLASS_NAMES.index(o.cls),
                TEAMS.index(o.team) if o.team else -1,
            )
            for t, frame in enumerate(clip.frames)
            for o in frame.objects
        ]
        table = np.array(rows, np.float64).reshape(-1, 8)
        xyxy = table[:, 2:6].copy()
        xyxy[:, 2:] += xyxy[:, :2]
        return cls(
            frame=table[:, 0].astype(np.int32),
            track_id=table[:, 1].astype(np.int32),
            xyxy=xyxy.astype(np.float32),
            cls=table[:, 6].astype(np.int32),
            team=table[:, 7].astype(np.int32),
        )


@dataclass(frozen=True)
class CachedClip:
    name: str
    game_id: str
    frames: int
    height: int
    width: int
    truth: Truth
    detections: Detections  # every frame's detections, stacked; see detection_frame
    detection_frame: IntArray  # sorted
    # stride -> (frames, 2, 3). Entry t is the camera's movement from frame t - stride to t,
    # measured only on frames that stride processes (t divisible by stride).
    motion: dict[int, NDArray[np.float64]]

    @cached_property
    def _truth_rows(self) -> IntArray:
        return _frame_bounds(self.truth.frame, self.frames)

    @cached_property
    def _found_rows(self) -> IntArray:
        return _frame_bounds(self.detection_frame, self.frames)

    def found_at(self, t: int) -> Detections:
        part = slice(self._found_rows[t], self._found_rows[t + 1])
        d = self.detections
        return Detections(d.xyxy[part], d.scores[part], d.classes[part])

    def people_at(self, t: int) -> Truth:
        """Labelled people (not the ball) in frame t."""
        part = slice(self._truth_rows[t], self._truth_rows[t + 1])
        tr = self.truth
        keep = tr.cls[part] != BALL
        return Truth(
            tr.frame[part][keep],
            tr.track_id[part][keep],
            tr.xyxy[part][keep],
            tr.cls[part][keep],
            tr.team[part][keep],
        )

    def balls_at(self, t: int) -> FloatArray:
        """Labelled ball boxes in frame t (usually one; sometimes none or two)."""
        part = slice(self._truth_rows[t], self._truth_rows[t + 1])
        return np.asarray(self.truth.xyxy[part][self.truth.cls[part] == BALL], np.float32)

    def save(self, path: Path) -> None:
        arrays: dict[str, Any] = {
            "name": np.array(self.name),
            "game_id": np.array(self.game_id),
            "shape": np.array([self.frames, self.height, self.width], np.int32),
            "truth_frame": self.truth.frame,
            "truth_id": self.truth.track_id,
            "truth_xyxy": self.truth.xyxy,
            "truth_class": self.truth.cls,
            "truth_team": self.truth.team,
            "found_frame": self.detection_frame,
            "found_xyxy": self.detections.xyxy.astype(np.float32),
            "found_score": self.detections.scores.astype(np.float32),
            "found_class": self.detections.classes.astype(np.int32),
        }
        arrays |= {f"motion_{stride}": warps for stride, warps in self.motion.items()}
        with path.open("wb") as file:  # a file handle stops numpy adding ".npz" to the name
            np.savez_compressed(file, **arrays)

    @classmethod
    def load(cls, path: Path) -> "CachedClip":
        # allow_pickle=False: a downloaded file must not be able to run code when opened.
        with np.load(path, allow_pickle=False) as f:
            frames, height, width = (int(v) for v in f["shape"])
            return cls(
                name=str(f["name"]),
                game_id=str(f["game_id"]),
                frames=frames,
                height=height,
                width=width,
                truth=Truth(
                    f["truth_frame"],
                    f["truth_id"],
                    f["truth_xyxy"],
                    f["truth_class"],
                    f["truth_team"],
                ),
                detections=Detections(
                    f["found_xyxy"].astype(np.float64),
                    f["found_score"].astype(np.float64),
                    f["found_class"].astype(np.float64),
                ),
                detection_frame=f["found_frame"],
                motion={
                    int(key.removeprefix("motion_")): f[key]
                    for key in f.files
                    if key.startswith("motion_")
                },
            )
