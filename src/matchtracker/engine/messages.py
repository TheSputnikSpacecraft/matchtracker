"""The JSON messages sent to the browser. frontend/src/types.ts mirrors these.

Positions are metres from the centre spot: x to the right, y towards the camera.
"""

from typing import Literal

from pydantic import BaseModel

SCHEMA_VERSION = 2

Role = Literal["player", "goalkeeper", "referee"]
ROLES: tuple[Role, ...] = ("player", "goalkeeper", "referee")  # indexed by detector class


class Point(BaseModel):
    x: float
    y: float


class Person(Point):
    id: int
    role: Role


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
    times_ms: StageTimes


class StatusMessage(BaseModel):
    type: Literal["status"] = "status"
    state: Literal["idle", "running", "finished", "failed"]
    match: str | None = None
    error: str | None = None
