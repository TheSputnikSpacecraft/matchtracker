"""Possession, passes and interceptions, from where the players and the ball are.

A player *controls* the ball in a frame when it is within ``control_radius_m`` of their feet
and they are the closest player. Control becomes *possession* once the same player has had it
for ``min_hold_frames`` processed frames in a row, so a ball rolling past someone's feet does
not count. When possession moves from player A to player B:

- same team: a pass, timed at the last frame A controlled the ball (the kick);
- other team: an interception, timed the same way.

Frames with no ball seen change nothing: the last owner keeps the ball until someone else is
seen with it. Referees and players with no team yet are never owners.

This works only from the frame messages, so the live demo, recorded replays and evaluation all
run the same code.
"""

from dataclasses import dataclass

import numpy as np

from matchtracker.config import EventSettings
from matchtracker.engine.messages import Event, EventKind, FrameMessage, Person, Point, Team


@dataclass
class _Owner:
    person: Person
    first_frame: int  # first frame of this run of control
    last_frame: int  # latest frame they controlled the ball
    last_point: Point
    frames: int  # processed frames in a row they controlled it


class PossessionTracker:
    def __init__(self, settings: EventSettings, fps: float) -> None:
        self._settings = settings
        self._fps = fps
        self._owner: _Owner | None = None  # confirmed possession
        self._candidate: _Owner | None = None  # in control, not yet confirmed
        self.frames_by_team: dict[Team, int] = {0: 0, 1: 0}

    @property
    def team(self) -> Team | None:
        return None if self._owner is None else self._owner.person.team

    def _controller(self, message: FrameMessage) -> Person | None:
        ball = message.ball
        players = [p for p in message.people if p.role != "referee" and p.team is not None]
        if ball is None or not players:
            return None
        distance = np.hypot([p.x - ball.x for p in players], [p.y - ball.y for p in players])
        nearest = int(np.argmin(distance))
        return players[nearest] if distance[nearest] <= self._settings.control_radius_m else None

    def update(self, message: FrameMessage) -> list[Event]:
        """Read one processed frame; return the events it confirms (usually none)."""
        events: list[Event] = []
        person = self._controller(message)
        ball = message.ball
        if person is None or ball is None:
            if ball is not None:
                self._candidate = None  # the ball is loose: a run of control has ended
        elif self._owner is not None and person.id == self._owner.person.id:
            self._owner.last_frame, self._owner.last_point = message.frame, ball
            self._owner.person = person  # its team label may have been refined
            self._candidate = None
        else:
            if self._candidate is not None and self._candidate.person.id == person.id:
                self._candidate.frames += 1
                self._candidate.last_frame, self._candidate.last_point = message.frame, ball
                self._candidate.person = person
            else:
                self._candidate = _Owner(person, message.frame, message.frame, ball, 1)
            if self._candidate.frames >= self._settings.min_hold_frames:
                events = self._hand_over(self._candidate)
                self._owner, self._candidate = self._candidate, None
        if self.team is not None:
            self.frames_by_team[self.team] += 1
        return events

    def _hand_over(self, new: _Owner) -> list[Event]:
        old = self._owner
        if old is None or old.person.team is None or new.person.team is None:
            return []
        flight_s = (new.first_frame - old.last_frame) / self._fps
        if flight_s > self._settings.max_flight_s:
            return []  # too long to be one pass: the ball was lost track of in between
        kind: EventKind = "pass" if old.person.team == new.person.team else "interception"
        return [
            Event(
                kind=kind,
                frame=old.last_frame,
                team=old.person.team,
                from_id=old.person.id,
                to_id=new.person.id,
                start=old.last_point,
                end=Point(x=new.person.x, y=new.person.y),
            )
        ]
