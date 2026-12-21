"""Teams in the live pipeline: learn the two kits from the first seconds, then vote per track.

A player's team is the majority of their recent descriptions (the last ``vote_window``), not
of all of them: when the tracker moves an ID onto another player, which happens hundreds of
times a match, the old votes would otherwise label the new player for good. Each track is
described every ``describe_every`` frames, so an expensive describer such as SigLIP can be
run less often. Goalkeepers go by which goal they stand at (TeamSides); referees get no team.
"""

from collections import Counter, defaultdict, deque
from collections.abc import Callable, Sequence

import cv2
import numpy as np
from numpy.typing import NDArray

from matchtracker.config import TeamSettings
from matchtracker.detection.classes import GOALKEEPER, PLAYER
from matchtracker.teams.assign import TeamModel, TeamSides
from matchtracker.tracking.tracker import Track

Describe = Callable[[list[NDArray[np.uint8]]], NDArray[np.float64]]


def crop(
    image: NDArray[np.uint8], box: Sequence[float], size: tuple[int, int]
) -> NDArray[np.uint8] | None:
    """The box's pixels, resized to ``size`` (width, height); None if it is a sliver."""
    left, top, right, bottom = (round(v) for v in box)
    part = image[max(top, 0) : max(bottom, 0), max(left, 0) : max(right, 0)]
    if part.shape[0] < 4 or part.shape[1] < 4:
        return None
    return np.asarray(cv2.resize(part, size, interpolation=cv2.INTER_AREA), np.uint8)


class LiveTeams:
    def __init__(self, settings: TeamSettings, describe: Describe) -> None:
        self._s, self._describe = settings, describe
        self._frames = 0
        self._learning: list[NDArray[np.float64]] = []
        self._pending: defaultdict[int, list[NDArray[np.float64]]] = defaultdict(list)
        self._model: TeamModel | None = None
        self._votes: defaultdict[int, deque[int]] = defaultdict(
            lambda: deque(maxlen=settings.vote_window)
        )
        self._sides = TeamSides()

    def update(
        self, image: NDArray[np.uint8], tracks: Sequence[Track], pitch_x: Sequence[float]
    ) -> list[int | None]:
        """Each track's team (0 or 1), or None: referee, or not known yet."""
        self._frames += 1
        size = self._s.crop_size
        describe_now = (self._frames - 1) % self._s.describe_every == 0
        wanted = [
            (t, c)
            for t in (tracks if describe_now else [])
            if t.role == PLAYER and (c := crop(image, t.xyxy, size)) is not None
        ]
        if wanted:
            features = self._describe([c for _, c in wanted])
            for (track, _), feature in zip(wanted, features, strict=True):
                if self._model is None:
                    self._learning.append(feature)
                    self._pending[track.id].append(feature)
                else:
                    self._votes[track.id].append(int(self._model.predict(feature[None])[0]))
        if (
            self._model is None
            and self._frames >= self._s.learn_frames
            and len(self._learning) >= 2
        ):
            self._model = TeamModel.fit(np.array(self._learning), self._s.seed)
            for track_id, seen in self._pending.items():  # count what was seen so far
                self._votes[track_id].extend(int(k) for k in self._model.predict(np.array(seen)))
            self._pending.clear()

        teams: list[int | None] = [
            Counter(self._votes[t.id]).most_common(1)[0][0]
            if t.role == PLAYER and self._votes.get(t.id)
            else None
            for t in tracks
        ]
        players = [
            (x, team) for t, x, team in zip(tracks, pitch_x, teams, strict=True) if team is not None
        ]
        self._sides.add([x for x, _ in players], [k for _, k in players])
        for i, track in enumerate(tracks):
            if track.role == GOALKEEPER:
                teams[i] = self._sides.keeper_team(pitch_x[i])
        return teams
