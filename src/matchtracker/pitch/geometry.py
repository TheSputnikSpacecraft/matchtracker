"""A standard pitch in metres: its marked lines, circles and named landmark points.

Origin at the centre spot, x along the touchlines (left goal at x = -length/2), y across
the pitch increasing towards the main camera, as SoccerNet labels positions. Sizes are the
IFAB Laws of the Game.
"""

from dataclasses import dataclass

GOAL_AREA_DEPTH, GOAL_AREA_HALF_WIDTH = 5.5, 9.16
PENALTY_AREA_DEPTH, PENALTY_AREA_HALF_WIDTH = 16.5, 20.16
PENALTY_SPOT, CIRCLE_RADIUS = 11.0, 9.15


@dataclass(frozen=True)
class StraightLine:
    """Points (x, y) with a*x + b*y = c, where (a, b) has length 1."""

    a: float
    b: float
    c: float


@dataclass(frozen=True)
class Circle:
    x: float
    y: float
    radius: float


Mark = StraightLine | Circle


def marks(length: float, width: float) -> dict[str, Mark]:
    """SoccerNet's line names -> where those lines are. Goal posts and crossbars stand
    above the grass, so they are not on the pitch plane and are left out."""
    half_l, half_w = length / 2, width / 2
    out: dict[str, Mark] = {
        "Side line top": StraightLine(0, 1, -half_w),
        "Side line bottom": StraightLine(0, 1, half_w),
        "Side line left": StraightLine(1, 0, -half_l),
        "Side line right": StraightLine(1, 0, half_l),
        "Middle line": StraightLine(1, 0, 0),
        "Circle central": Circle(0, 0, CIRCLE_RADIUS),
    }
    for side, sign in (("left", -1), ("right", 1)):
        out |= {
            f"Big rect. {side} main": StraightLine(1, 0, sign * (half_l - PENALTY_AREA_DEPTH)),
            f"Big rect. {side} top": StraightLine(0, 1, -PENALTY_AREA_HALF_WIDTH),
            f"Big rect. {side} bottom": StraightLine(0, 1, PENALTY_AREA_HALF_WIDTH),
            f"Small rect. {side} main": StraightLine(1, 0, sign * (half_l - GOAL_AREA_DEPTH)),
            f"Small rect. {side} top": StraightLine(0, 1, -GOAL_AREA_HALF_WIDTH),
            f"Small rect. {side} bottom": StraightLine(0, 1, GOAL_AREA_HALF_WIDTH),
            f"Circle {side}": Circle(sign * (half_l - PENALTY_SPOT), 0, CIRCLE_RADIUS),
        }
    return out


def landmarks(length: float, width: float) -> list[tuple[float, float]]:
    """Points a keypoint model learns to find. Symmetric: every (x, y) has its (-x, y),
    which flip augmentation needs. Most lie where lines meet or on a circle, so the model
    sees a marking there; the centre spot and penalty spots are painted too."""
    half_l, half_w = length / 2, width / 2
    arc_y = (CIRCLE_RADIUS**2 - (PENALTY_AREA_DEPTH - PENALTY_SPOT) ** 2) ** 0.5
    points = [
        (0.0, -half_w),
        (0.0, half_w),
        (0.0, 0.0),
        (0.0, -CIRCLE_RADIUS),
        (0.0, CIRCLE_RADIUS),
    ]
    for sign in (-1, 1):
        goal_line, box, small = (
            sign * half_l,
            sign * (half_l - PENALTY_AREA_DEPTH),
            sign * (half_l - GOAL_AREA_DEPTH),
        )
        points += [
            (goal_line, -half_w),
            (goal_line, half_w),
            (goal_line, -PENALTY_AREA_HALF_WIDTH),
            (goal_line, PENALTY_AREA_HALF_WIDTH),
            (box, -PENALTY_AREA_HALF_WIDTH),
            (box, PENALTY_AREA_HALF_WIDTH),
            (goal_line, -GOAL_AREA_HALF_WIDTH),
            (goal_line, GOAL_AREA_HALF_WIDTH),
            (small, -GOAL_AREA_HALF_WIDTH),
            (small, GOAL_AREA_HALF_WIDTH),
            (sign * (half_l - PENALTY_SPOT), 0.0),
            (box, -arc_y),
            (box, arc_y),
            (sign * CIRCLE_RADIUS, 0.0),
        ]
    return points


def flip_index(points: list[tuple[float, float]]) -> list[int]:
    """For each landmark, the index of its mirror image across the halfway line."""
    return [points.index((-x if x else 0.0, y)) for x, y in points]
