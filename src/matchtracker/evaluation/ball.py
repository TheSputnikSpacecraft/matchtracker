"""Ball scores: how often the reported ball is the real one, and how often it is found."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

Position = tuple[float, float]


@dataclass(frozen=True)
class BallCounts:
    frames: int
    labelled: int  # frames with at least one labelled ball
    reported: int  # frames where we report a ball
    correct: int  # reported frames whose ball is near a labelled ball

    def __add__(self, other: "BallCounts") -> "BallCounts":
        return BallCounts(
            self.frames + other.frames,
            self.labelled + other.labelled,
            self.reported + other.reported,
            self.correct + other.correct,
        )

    def summary(self) -> dict[str, float | int]:
        precision = self.correct / self.reported if self.reported else 0.0
        recall = self.correct / self.labelled if self.labelled else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        return {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "frames": self.frames,
            "labelled": self.labelled,
            "reported": self.reported,
            "correct": self.correct,
        }


def count_hits(
    reported: Sequence[Position | None],
    truth: Sequence[NDArray[np.float32]],
    radius_widths: float,
) -> BallCounts:
    """``truth[t]`` holds frame t's labelled ball boxes (left, top, right, bottom).

    A report is correct if its centre is within ``radius_widths`` ball widths of a labelled
    ball's centre. A frame with a ball reported but none labelled counts against precision.
    Recall counts correct frames out of frames with a labelled ball, so a frame with two
    labelled balls (it happens) needs only one of them.
    """
    if len(reported) != len(truth):
        raise ValueError("reports and labels must cover the same frames")
    labelled = reported_count = correct = 0
    for position, boxes in zip(reported, truth, strict=True):
        labelled += len(boxes) > 0
        if position is None:
            continue
        reported_count += 1
        if len(boxes):
            centres = (boxes[:, :2] + boxes[:, 2:]) / 2
            widths = np.maximum(boxes[:, 2] - boxes[:, 0], 1)
            distance = np.linalg.norm(centres - np.asarray(position), axis=1)
            correct += bool((distance <= radius_widths * widths).any())
    return BallCounts(len(truth), labelled, reported_count, correct)
