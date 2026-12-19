"""SoccerTrack's full-match tracking, and where each 4-minute clip sits inside it (M5).

The pass labels count frames from the start of each half's video, but the 4-minute clips we
use start somewhere undocumented inside a half. The full-match tracking file gives every
player's pitch position in every frame of the half. Mapping the clip's own labelled boxes to
metres and sliding them along the half until the positions line up finds the offset, and
says which clip box is which player (and so their team). Nothing from our own system is used,
so the alignment cannot flatter it.

The file also holds a ball position. SoccerTrack rebuilt it from the event labels, so it is
never an input to pass detection: that would leak the answers. It is used for one thing only:
finding which frame numbering the labels use (at a labelled touch, this ball sits on the
player who made it).
"""

import xml.etree.ElementTree as ET
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import linear_sum_assignment

HALVES = ("FIRST_HALF", "SECOND_HALF")


@dataclass(frozen=True)
class FullPlayer:
    id: str
    team_id: str
    goalkeeper: bool


@dataclass(frozen=True)
class Half:
    period: str
    first_frame: int  # frame number of row 0, in the half video's numbering
    player_ids: tuple[str, ...]
    positions: NDArray[np.float32]  # frames x players x 2, scaled 0-1 along each side; NaN absent
    ball: NDArray[np.float32]  # frames x 2; label-derived, see the module docstring


def read_players(metadata: Path) -> tuple[dict[str, FullPlayer], dict[str, str]]:
    """Players by id, and each team id's side ("home" or "away")."""
    root = ET.parse(metadata).getroot()
    players = {
        p.attrib["id"]: FullPlayer(
            p.attrib["id"], p.attrib["teamId"], p.attrib.get("position") == "GK"
        )
        for p in root.iter("player")
        if "id" in p.attrib and "teamId" in p.attrib  # skip other <player> entries
    }
    sides = {t.attrib["id"]: t.attrib["side"] for t in root.iter("team")}
    return players, sides


Seen = dict[str, tuple[float, float]]


def _loc(text: str) -> tuple[float, float]:
    x, y = (float(v) for v in text.strip("[]").split(","))
    return x, y


def _frames(data: Path) -> Iterator[tuple[str, int, Seen, tuple[float, float] | None]]:
    for _, element in ET.iterparse(data, events=("end",)):
        if element.tag != "frame":
            continue
        seen = {p.attrib["playerId"]: _loc(p.attrib["loc"]) for p in element.iter("player")}
        ball = element.find("ball")
        where = None if ball is None else _loc(ball.attrib["loc"])
        yield element.attrib["eventPeriod"], int(element.attrib["frameNumber"]), seen, where
        element.clear()  # the file is large: free each frame once read


def read_halves(data: Path) -> dict[str, Half]:
    rows: dict[str, list[tuple[int, Seen, tuple[float, float] | None]]] = {h: [] for h in HALVES}
    for period, number, seen, ball in _frames(data):
        if period in rows:
            rows[period].append((number, seen, ball))
    halves = {}
    for period, frames in rows.items():
        if not frames:
            continue
        ids = tuple(sorted({pid for _, seen, _ in frames for pid in seen}))
        index = {pid: i for i, pid in enumerate(ids)}
        first = frames[0][0]
        count = frames[-1][0] - first + 1
        positions = np.full((count, len(ids), 2), np.nan, np.float32)
        balls = np.full((count, 2), np.nan, np.float32)
        for number, seen, ball in frames:
            for pid, xy in seen.items():
                positions[number - first, index[pid]] = xy
            if ball is not None:
                balls[number - first] = ball
        halves[period] = Half(period, first, ids, positions, balls)
    return halves


@dataclass(frozen=True)
class Alignment:
    period: str
    offset: int  # half-video frame = clip frame + offset
    flip: tuple[int, int]  # signs that turn the file's axes into ours
    median_error_m: float  # how far matched players are apart once aligned
    identity: dict[int, str]  # clip box id -> full-match player id


def to_metres(
    xy: NDArray[np.float32], flip: tuple[int, int], length: float, width: float
) -> NDArray[np.float64]:
    return np.asarray((xy.astype(np.float64) - 0.5) * [length, width] * flip)


def _match_cost(
    a: NDArray[np.float64], b: NDArray[np.float64], cap_m: float
) -> tuple[float, NDArray[np.int64], NDArray[np.int64]]:
    """Mean distance of the best one-to-one pairing (each capped, so one stray player
    cannot dominate), with the pairing."""
    b = b[~np.isnan(b[:, 0])]
    if len(a) == 0 or len(b) == 0:
        return cap_m, np.zeros(0, np.int64), np.zeros(0, np.int64)
    distance = np.minimum(np.linalg.norm(a[:, None] - b[None], axis=2), cap_m)
    rows, cols = linear_sum_assignment(distance)
    return float(distance[rows, cols].mean()), rows, cols


def align(
    clip_metres: dict[int, NDArray[np.float64]],
    clip_ids: dict[int, NDArray[np.int64]],
    halves: dict[str, Half],
    length: float,
    width: float,
    samples: list[int],
    coarse_step: int,
    cap_m: float,
) -> Alignment:
    """``clip_metres[t]``: the clip's labelled players in metres at clip frame t (ids in
    ``clip_ids[t]``). Tries every offset in both halves and all four axis directions on the
    ``samples`` frames, then refines around the best."""

    def cost(half: Half, offset: int, flip: tuple[int, int]) -> float:
        total = 0.0
        for t in samples:
            row = t + offset - half.first_frame
            if not 0 <= row < len(half.positions):
                return cap_m
            total += _match_cost(
                clip_metres[t], to_metres(half.positions[row], flip, length, width), cap_m
            )[0]
        return total / len(samples)

    flips = [(sx, sy) for sx in (1, -1) for sy in (1, -1)]
    best = (np.inf, "", 0, (1, 1))
    for period, half in halves.items():
        last = half.first_frame + len(half.positions) - 1 - max(samples)
        for flip in flips:
            for offset in range(half.first_frame, last + 1, coarse_step):
                c = cost(half, offset, flip)
                if c < best[0]:
                    best = (c, period, offset, flip)
    _, period, coarse, flip = best
    half = halves[period]
    offset = min(
        range(coarse - coarse_step, coarse + coarse_step + 1), key=lambda o: cost(half, o, flip)
    )

    # Who is who: the most common pairing for each clip box over the sampled frames.
    votes: dict[int, dict[str, int]] = {}
    errors = []
    for t in samples:
        row = t + offset - half.first_frame
        full = to_metres(half.positions[row], flip, length, width)
        present = ~np.isnan(full[:, 0])
        ids = np.array(half.player_ids)[present]
        _, rows, cols = _match_cost(clip_metres[t], full[present], cap_m)
        for r, c in zip(rows, cols, strict=True):
            errors.append(float(np.linalg.norm(clip_metres[t][r] - full[present][c])))
            box = int(clip_ids[t][r])
            votes.setdefault(box, {})
            votes[box][ids[c]] = votes[box].get(ids[c], 0) + 1
    identity = {box: max(v, key=v.__getitem__) for box, v in votes.items()}
    return Alignment(period, offset, flip, float(np.median(errors)), identity)


def label_shift(
    half: Half, label_frames: NDArray[np.int64], player_rows: NDArray[np.int64], coarse_step: int
) -> tuple[int, float]:
    """The shift s with tracking frame = label frame + s, and the median distance (in pitch
    fractions) from the label-derived ball to the labelled player at that shift.

    Different matches number their tracking frames differently, so this is measured rather
    than assumed. ``player_rows``: each label's player, as a column of ``half.positions``.
    """
    lowest = half.first_frame - int(label_frames.max())
    highest = half.first_frame + len(half.ball) - 1 - int(label_frames.min())

    def spread(shift: int, frames: NDArray[np.int64], players: NDArray[np.int64]) -> float:
        rows = frames + shift - half.first_frame
        inside = (rows >= 0) & (rows < len(half.ball))
        if inside.sum() < len(frames) // 2:
            return np.inf  # most labels would fall outside the half: not a candidate
        gap = half.ball[rows[inside]] - half.positions[rows[inside], players[inside]]
        distance = np.hypot(gap[:, 0], gap[:, 1])
        distance = distance[~np.isnan(distance)]
        return float(np.median(distance)) if len(distance) else np.inf

    step = max(1, len(label_frames) // 200)  # a sample is enough to find the rough place
    sample = (label_frames[::step], player_rows[::step])
    coarse = min(range(lowest, highest + 1, coarse_step), key=lambda s: spread(s, *sample))
    fine = range(coarse - coarse_step, coarse + coarse_step + 1)
    best = min(fine, key=lambda s: spread(s, label_frames, player_rows))
    return best, spread(best, label_frames, player_rows)
