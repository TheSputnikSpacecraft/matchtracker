"""Parse SoccerNet Game State Reconstruction labels into typed records.

Pitch coordinates are metres with the origin at the centre spot: x runs along the
touchline, y across the pitch, increasing towards the main camera.
"""

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

# SoccerNet category id -> our detector class. Pitch (5), camera (6) and "other" people
# (7, e.g. staff) are deliberately left out: they are not detector classes.
CLASS_BY_CATEGORY: dict[int, str] = {1: "player", 2: "goalkeeper", 3: "referee", 4: "ball"}
PITCH_CATEGORY = 5


@dataclass(frozen=True)
class LabelledObject:
    track_id: int
    cls: str
    team: str | None  # "left" / "right" from the camera's view; None for referee and ball
    xywh: tuple[float, float, float, float]  # top-left x, y, width, height in pixels
    pitch_xy: tuple[float, float] | None  # foot point in metres


@dataclass(frozen=True)
class LabelledFrame:
    file_name: str
    width: int
    height: int
    objects: tuple[LabelledObject, ...]
    lines: Mapping[str, tuple[tuple[float, float], ...]]  # name -> points, normalised 0-1


@dataclass(frozen=True)
class LabelledClip:
    name: str
    game_id: str
    fps: float
    frames: tuple[LabelledFrame, ...]

    def class_counts(self) -> Counter[str]:
        return Counter(obj.cls for frame in self.frames for obj in frame.objects)


def _parse_object(ann: Mapping[str, Any]) -> LabelledObject:
    box = ann["bbox_image"]
    pitch = ann.get("bbox_pitch")
    return LabelledObject(
        track_id=int(ann["track_id"]),
        cls=CLASS_BY_CATEGORY[ann["category_id"]],
        team=(ann.get("attributes") or {}).get("team"),
        xywh=(float(box["x"]), float(box["y"]), float(box["w"]), float(box["h"])),
        pitch_xy=(float(pitch["x_bottom_middle"]), float(pitch["y_bottom_middle"]))
        if pitch
        else None,
    )


def parse_clip(raw: Mapping[str, Any]) -> LabelledClip:
    """Convert one decoded ``Labels-GameState.json`` file."""
    objects: dict[str, list[LabelledObject]] = defaultdict(list)
    lines: dict[str, dict[str, tuple[tuple[float, float], ...]]] = {}
    for ann in raw["annotations"]:
        category = ann["category_id"]
        if category in CLASS_BY_CATEGORY:
            objects[ann["image_id"]].append(_parse_object(ann))
        elif category == PITCH_CATEGORY:
            lines[ann["image_id"]] = {
                name: tuple((float(p["x"]), float(p["y"])) for p in points)
                for name, points in ann["lines"].items()
            }

    info = raw["info"]
    return LabelledClip(
        name=str(info["name"]),
        game_id=str(info["game_id"]),
        fps=float(info["frame_rate"]),
        frames=tuple(
            LabelledFrame(
                file_name=image["file_name"],
                width=int(image["width"]),
                height=int(image["height"]),
                objects=tuple(objects[image["image_id"]]),
                lines=lines.get(image["image_id"], {}),
            )
            for image in raw["images"]
        ),
    )


def shared_games(games_by_split: Mapping[str, Iterable[str]]) -> dict[str, list[str]]:
    """Return games that appear in more than one split: possible train/test leakage.

    Clips from one match share kits, lighting and players, so a model could score well on
    a "test" clip by having memorised that match.
    """
    splits: dict[str, set[str]] = defaultdict(set)
    for split, games in games_by_split.items():
        for game in games:
            splits[game].add(split)
    return {game: sorted(found) for game, found in sorted(splits.items()) if len(found) > 1}
