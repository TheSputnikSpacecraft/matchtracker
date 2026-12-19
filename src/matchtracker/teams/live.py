"""Teams in the live pipeline: learn the two kits from the first seconds, then vote per track.

Each track is described a limited number of times (``samples_per_track``), so an expensive
describer such as SigLIP costs little once everyone has been seen. A player's team is the
majority of their votes, as roles are; goalkeepers go by position, referees get no team.
"""

from collections import Counter, defaultdict
from collections.abc import Callable, Sequence

import cv2
import numpy as np
from numpy.typing import NDArray

from matchtracker.config import TeamSettings
from matchtracker.detection.classes import GOALKEEPER, PLAYER
from matchtracker.teams.assign import TeamModel, goalkeeper_team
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
    def __init__(
        self,
        settings: TeamSettings,
        describe: Describe,
        crop_size: tuple[int, int],
        samples_per_track: int,
    ) -> None:
        self._s, self._describe = settings, describe
        self._size, self._samples = crop_size, samples_per_track
        self._frames = 0
        self._learning: list[NDArray[np.float64]] = []
        self._pending: defaultdict[int, list[NDArray[np.float64]]] = defaultdict(list)
        self._model: TeamModel | None = None
        self._votes: defaultdict[int, Counter[int]] = defaultdict(Counter)
        self._described: Counter[int] = Counter()

    def update(
        self, image: NDArray[np.uint8], tracks: Sequence[Track], pitch_x: Sequence[float]
    ) -> list[int | None]:
        """Each track's team (0 or 1), or None: referee, or not known yet."""
        self._frames += 1
        wanted = [
            (t, c)
            for t in tracks
            if t.role == PLAYER
            and self._described[t.id] < self._samples
            and (c := crop(image, t.xyxy, self._size)) is not None
        ]
        if wanted:
            features = self._describe([c for _, c in wanted])
            for (track, _), feature in zip(wanted, features, strict=True):
                self._described[track.id] += 1
                if self._model is None:
                    self._learning.append(feature)
                    self._pending[track.id].append(feature)
                else:
                    self._votes[track.id][int(self._model.predict(feature[None])[0])] += 1
        if (
            self._model is None
            and self._frames >= self._s.learn_frames
            and len(self._learning) >= 2
        ):
            self._model = TeamModel.fit(np.array(self._learning), self._s.seed)
            for track_id, seen in self._pending.items():  # count what was seen so far
                for team in self._model.predict(np.array(seen)):
                    self._votes[track_id][int(team)] += 1
            self._pending.clear()

        teams: list[int | None] = [
            self._votes[t.id].most_common(1)[0][0]
            if t.role == PLAYER and self._votes[t.id]
            else None
            for t in tracks
        ]
        players = [
            (x, team) for t, x, team in zip(tracks, pitch_x, teams, strict=True) if team is not None
        ]
        for i, track in enumerate(tracks):
            if track.role == GOALKEEPER and players:
                teams[i] = goalkeeper_team(
                    pitch_x[i], [x for x, _ in players], [k for _, k in players]
                )
        return teams
