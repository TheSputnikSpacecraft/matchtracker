"""Scoring passes and interceptions against SoccerTrack's labels.

SoccerTrack labels touches (PASS, DRIVE, ...) with the team that made them, not "pass
completed" or "interception". Both come from what happened next: a pass whose next labelled
touch is by the same team was completed; by the other team, intercepted. If the next label is
a stoppage (ball out, goal), the pass had no receiver and is left out.

A found event counts as correct if it pairs with a labelled event of the same kind within the
tolerance. Pairs are one to one, chosen to pair as many as possible.
"""

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

KINDS = ("pass", "interception")


def labelled_events(
    actions: list[dict[str, Any]], pass_labels: list[str], stoppage_labels: list[str]
) -> list[tuple[str, int]]:
    """(kind, frame) for every labelled pass with a receiver. ``actions``: label, frame, team."""
    ordered = sorted(actions, key=lambda a: a["frame"])
    found = []
    for action, following in zip(ordered, ordered[1:], strict=False):
        if action["label"] not in pass_labels or following["label"] in stoppage_labels:
            continue
        kind = "pass" if following["team"] == action["team"] else "interception"
        found.append((kind, int(action["frame"])))
    return found


@dataclass(frozen=True)
class EventCounts:
    found: int = 0
    labelled: int = 0
    correct: int = 0

    def __add__(self, other: "EventCounts") -> "EventCounts":
        return EventCounts(
            self.found + other.found,
            self.labelled + other.labelled,
            self.correct + other.correct,
        )

    def summary(self) -> dict[str, float | int]:
        precision = self.correct / self.found if self.found else 0.0
        recall = self.correct / self.labelled if self.labelled else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        return {
            "found": self.found,
            "labelled": self.labelled,
            "correct": self.correct,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
        }


def count_matches(found: list[int], labelled: list[int], tolerance: int) -> EventCounts:
    """Frames of found and labelled events of one kind; pairs at most ``tolerance`` apart."""
    if not found or not labelled:
        return EventCounts(len(found), len(labelled), 0)
    gap = np.abs(np.subtract.outer(np.array(found), np.array(labelled)))
    too_far = gap > tolerance
    # Every allowed pair costs the same, so the assignment pairs as many as possible; the
    # tiny time term breaks ties towards closer pairs.
    cost = np.where(too_far, 1.0, gap / (10.0 * (tolerance + 1)) - 1.0)
    rows, cols = linear_sum_assignment(cost)
    correct = int((~too_far[rows, cols]).sum())
    return EventCounts(len(found), len(labelled), correct)


def score(
    found: list[tuple[str, int]], labelled: list[tuple[str, int]], tolerance: int
) -> dict[str, EventCounts]:
    return {
        kind: count_matches(
            [f for k, f in found if k == kind], [f for k, f in labelled if k == kind], tolerance
        )
        for kind in KINDS
    }
