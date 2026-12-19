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


def goalkeeper_team(
    keeper_x: float, players_x: Sequence[float], players_team: Sequence[int]
) -> int | None:
    """A goalkeeper's kit matches neither team, so use position: a keeper stands in their
    own half, so they belong to the team whose players are, on average, nearer to them
    along the pitch. ``x`` is metres along the touchline."""
    xs, teams = np.asarray(players_x, np.float64), np.asarray(players_team)
    means = [xs[teams == team].mean() if (teams == team).any() else np.nan for team in (0, 1)]
    if np.isnan(means).any() or np.isnan(keeper_x):
        return None
    return int(np.argmin([abs(keeper_x - m) for m in means]))


def agreement(predicted: Sequence[int], truth: Sequence[int]) -> float:
    """Share of players put in the right team, trying both ways of naming the two groups."""
    same = float(np.mean(np.asarray(predicted) == np.asarray(truth)))
    return max(same, 1 - same)
