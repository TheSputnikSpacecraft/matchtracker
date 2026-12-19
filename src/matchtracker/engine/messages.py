"""The JSON messages sent to the browser. frontend/src/types.ts mirrors these.

Positions are metres from the centre spot: x to the right, y towards the camera.
"""

from typing import Literal

from pydantic import BaseModel

SCHEMA_VERSION = 4

Role = Literal["player", "goalkeeper", "referee"]
ROLES: tuple[Role, ...] = ("player", "goalkeeper", "referee")  # indexed by detector class
Team = Literal[0, 1]
TEAMS: tuple[Team, ...] = (0, 1)


class Point(BaseModel):
    x: float
    y: float


class Person(Point):
    id: int
    role: Role
    team: Team | None  # which group is 0 is arbitrary; None for referees and unknowns


EventKind = Literal["pass", "interception"]


class Event(BaseModel):
    """The ball moving from one player to another: a teammate (pass) or not (interception)."""

    kind: EventKind
    frame: int  # when it left ``from_id``
    team: Team  # the team that had the ball
    from_id: int
    to_id: int
    start: Point
    end: Point


class StageTimes(BaseModel):
    """Milliseconds spent on this frame."""

    read: float
    detect: float
    track: float
    map: float
    preview: float  # includes skipping to the next frame
    total: float


class HelloMessage(BaseModel):
    type: Literal["hello"] = "hello"
    schema_version: int = SCHEMA_VERSION
    pitch_length_m: float
    pitch_width_m: float


class FrameMessage(BaseModel):
    type: Literal["frame"] = "frame"
    frame: int
    video_time_s: float
    people: list[Person]
    ball: Point | None
    possession: Team | None = None  # the team with the ball, as of this frame
    events: list[Event] = []  # confirmed now; each says which earlier frame it happened in
    times_ms: StageTimes


class StatusMessage(BaseModel):
    type: Literal["status"] = "status"
    state: Literal["idle", "running", "finished", "failed"]
    match: str | None = None
    error: str | None = None
