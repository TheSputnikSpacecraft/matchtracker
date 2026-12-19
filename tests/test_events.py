from matchtracker.config import EventSettings
from matchtracker.engine.messages import FrameMessage, Person, Point, StageTimes
from matchtracker.evaluation.events import count_matches, labelled_events, score
from matchtracker.events.possession import PossessionTracker

SETTINGS = EventSettings(control_radius_m=1.5, min_hold_frames=2, max_flight_s=3.0)
FPS = 25.0
TIMES = StageTimes(read=0, detect=0, track=0, map=0, preview=0, total=0)
# Players 1 and 2 are team 0, 3 is team 1, 9 is the referee.
PEOPLE = [
    Person(id=1, role="player", team=0, x=0, y=0),
    Person(id=2, role="player", team=0, x=20, y=0),
    Person(id=3, role="player", team=1, x=40, y=0),
    Person(id=9, role="referee", team=None, x=10, y=0),
]
AT = {p.id: (p.x, p.y) for p in PEOPLE}


def frame(t: int, ball: tuple[float, float] | None) -> FrameMessage:
    point = None if ball is None else Point(x=ball[0], y=ball[1])
    return FrameMessage(frame=t, video_time_s=t / FPS, people=PEOPLE, ball=point, times_ms=TIMES)


def run(balls: list[tuple[float, float] | None], settings: EventSettings = SETTINGS):
    tracker = PossessionTracker(settings, FPS)
    events = [e for t, b in enumerate(balls) for e in tracker.update(frame(2 * t, b))]
    return tracker, events


def at(pid: int, dx: float = 0.5) -> tuple[float, float]:
    x, y = AT[pid]
    return (x + dx, y)


def test_pass_between_teammates_is_timed_at_the_kick() -> None:
    flight = [(x, 0.0) for x in (5, 10, 15)]
    _, events = run([at(1)] * 3 + flight + [at(2)] * 3)
    assert [(e.kind, e.from_id, e.to_id, e.frame, e.team) for e in events] == [
        ("pass", 1, 2, 4, 0)  # the last frame player 1 had it: step 2, frame 4
    ]


def test_ball_to_an_opponent_is_an_interception() -> None:
    _, events = run([at(1)] * 3 + [at(3)] * 3)
    assert [(e.kind, e.from_id, e.to_id, e.team) for e in events] == [("interception", 1, 3, 0)]


def test_a_single_frame_near_someone_is_not_a_touch() -> None:
    _, events = run([at(1)] * 3 + [at(2)] + [(30.0, 5.0)] * 3 + [at(1)] * 3)
    assert events == []


def test_missing_ball_keeps_the_owner() -> None:
    tracker, events = run([at(1)] * 3 + [None] * 5 + [at(1)] * 2)
    assert events == [] and tracker.team == 0


def test_the_referee_never_has_the_ball() -> None:
    tracker, events = run([at(1)] * 3 + [at(9, 0.0)] * 3 + [at(2)] * 3)
    assert [(e.from_id, e.to_id) for e in events] == [(1, 2)]


def test_too_long_in_the_air_is_not_a_pass() -> None:
    flight = [None] * 40  # 80 frames = 3.2 s at stride 2
    _, events = run([at(1)] * 3 + flight + [at(2)] * 3)
    assert events == []


def test_possession_time_counts_frames_per_team() -> None:
    tracker, _ = run([at(1)] * 4 + [at(3)] * 4)
    # Team 0 from its 2nd frame to the 5th (when team 1 is confirmed), team 1 after that.
    assert tracker.frames_by_team == {0: 4, 1: 3}


def test_labels_become_passes_and_interceptions() -> None:
    actions = [
        {"label": "PASS", "frame": 10, "team": "left"},
        {"label": "DRIVE", "frame": 30, "team": "left"},
        {"label": "PASS", "frame": 50, "team": "left"},
        {"label": "PASS", "frame": 70, "team": "right"},
        {"label": "HIGH PASS", "frame": 90, "team": "right"},
        {"label": "OUT", "frame": 120, "team": "right"},
    ]
    assert labelled_events(actions, ["PASS", "HIGH PASS"], ["OUT"]) == [
        ("pass", 10),
        ("interception", 50),
        # 70: followed by a pass by the same team
        ("pass", 70),
        # 90 goes out: no receiver, not scored
    ]


def test_matching_is_one_to_one_within_tolerance() -> None:
    assert count_matches([10, 11, 40], [10, 60], 5).correct == 1
    assert count_matches([10, 20], [14, 24], 5).correct == 2  # not 10-14 then 20 left alone
    assert count_matches([], [1], 5).summary()["recall"] == 0.0


def test_score_keeps_kinds_apart() -> None:
    counts = score([("pass", 10), ("interception", 50)], [("interception", 10)], 5)
    assert counts["pass"].correct == 0 and counts["interception"].correct == 0
    assert counts["interception"].labelled == 1
