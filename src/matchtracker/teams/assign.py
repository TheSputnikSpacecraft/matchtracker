"""Group player descriptions into two teams with k-means, then label new players.

k-means puts two centres among the points and moves each to the middle of the points
nearest to it, until they settle. With two kits on the pitch, the two groups are the teams.
Which group is called team 0 is arbitrary.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.cluster.vq import kmeans2

Features = NDArray[np.float64]


@dataclass(frozen=True)
class TeamModel:
    centres: Features  # 2 x D

    @classmethod
    def fit(cls, features: Features, seed: int) -> "TeamModel":
        if len(features) < 2:
            raise ValueError("need at least two players to find two teams")
        # k-means++ start, fixed seed: the same crops always give the same teams.
        centres, _ = kmeans2(features, 2, minit="++", seed=np.random.default_rng(seed))
        return cls(np.asarray(centres, np.float64))

    def predict(self, features: Features) -> NDArray[np.int64]:
        distance = np.linalg.norm(features[:, None, :] - self.centres[None], axis=2)
        return np.asarray(np.argmin(distance, axis=1), np.int64)


class TeamSides:
    """Which goal each team defends, learnt from where its players have been so far.

    A goalkeeper's kit matches neither team, so keepers go by position: a keeper in the left
    half defends the left goal. Which team defends it cannot be read from one frame (when a
    team attacks, both crowd into one half), but over time the defending-left team's players
    stand further left on average. ``x`` is metres along the touchline, negative on the left.
    """

    def __init__(self) -> None:
        self._sum = np.zeros(2)
        self._count = np.zeros(2)

    def add(self, players_x: Sequence[float], players_team: Sequence[int]) -> None:
        for x, team in zip(players_x, players_team, strict=True):
            if not np.isnan(x):
                self._sum[team] += x
                self._count[team] += 1

    def keeper_team(self, keeper_x: float) -> int | None:
        if np.isnan(keeper_x) or (self._count == 0).any():
            return None
        left = int(np.argmin(self._sum / self._count))
        return left if keeper_x < 0 else 1 - left


def agreement(predicted: Sequence[int], truth: Sequence[int]) -> float:
    """Share of players put in the right team, trying both ways of naming the two groups."""
    same = float(np.mean(np.asarray(predicted) == np.asarray(truth)))
    return max(same, 1 - same)
