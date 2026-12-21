"""Passes and interceptions on SoccerTrack v2: found from our own output, scored against labels.

    uv run --extra vision python scripts/align_soccertrack.py --match 117093 132877 128057 132831
    uv run --extra vision python eval/panorama_tracking.py --cache   # saved detections
    uv run --extra vision python eval/events.py --record             # the pipeline's messages
    uv run --extra vision python eval/events.py

--record runs the demo's pipeline (configs/default.yaml) over each match from the saved
detections and keeps its frame messages in data/replays/. Scoring then replays them through
the possession rules. Only our detected ball is used: SoccerTrack's ball track was rebuilt
from the same labels being scored, so it would leak the answers.

Methods:
- nearest_player (baseline): whoever is closest to the ball has it; every change is an event.
- rules: control radius, a minimum hold and a longest flight, tuned on the validation matches.
- rules_labelled_players: the same rules on SoccerTrack's labelled player boxes and teams,
  still with our ball. The gap to "rules" is what our tracking and team errors cost.

Also reported: team accuracy on the panorama (our team for each box that overlaps a labelled
player, with the better of the two ways to name the teams), and a check that the labels'
timing lines up with the video: how far our ball is from the labelled passer at each pass.
"""

import argparse
import itertools
import json
import os
from collections.abc import Iterator
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from matchtracker.config import EventSettings, Settings, load_events_eval, load_settings, offline
from matchtracker.data.soccertrack import parse_boxes, parse_keypoints
from matchtracker.data.tracking_cache import CachedClip
from matchtracker.detection.detector import Detections
from matchtracker.engine.messages import FrameMessage, Person
from matchtracker.engine.pipeline import Image, clip_paths, run_clip
from matchtracker.evaluation.events import KINDS, EventCounts, labelled_events, score
from matchtracker.events.possession import PossessionTracker
from matchtracker.pitch.panorama import PanoramaMapper

DETECTIONS = Path("data/tracking/soccertrack")
ALIGNED = Path("data/events")
REPLAYS = Path("data/replays")
RESULTS = Path("eval/results/events.json")
TUNING = Path("eval/results/events_tuning.json")
FPS = 25.0
NEAREST_PLAYER = EventSettings(control_radius_m=1e9, min_hold_frames=1, max_flight_s=1e9)


# ---- recording ----------------------------------------------------------------------------


def record(match: str) -> str:
    settings = offline(load_settings())
    # Detections are already saved, so read video in this worker and skip the detect thread
    # (pool workers may not start processes of their own).
    pipeline = settings.pipeline.model_copy(update={"reader": "inline", "detect_ahead": False})
    settings = settings.model_copy(update={"pipeline": pipeline})
    clip = CachedClip.load(DETECTIONS / f"{match}.npz")
    frames = iter(range(0, clip.frames, settings.pipeline.frame_stride))

    def saved(_image: Image, _rows: tuple[int, int]) -> Detections:
        return clip.found_at(next(frames))

    REPLAYS.mkdir(parents=True, exist_ok=True)
    path = REPLAYS / f"{match}.jsonl"
    with path.open("w", encoding="utf-8", newline="\n") as out:
        for update in run_clip(settings, match, detect=saved, previews=False):
            row = {"message": update.message.model_dump(), "boxes": update.boxes}
            out.write(json.dumps(row) + "\n")
    return match


def read_replay(match: str) -> tuple[list[FrameMessage], list[dict[int, list[float]]]]:
    messages, boxes = [], []
    with (REPLAYS / f"{match}.jsonl").open(encoding="utf-8") as rows:
        for line in rows:
            row = json.loads(line)
            messages.append(FrameMessage.model_validate(row["message"]))
            boxes.append({int(k): v for k, v in row["boxes"].items()})
    return messages, boxes


# ---- labelled players ---------------------------------------------------------------------


class Labels:
    """One match's labelled boxes, and what the alignment says about them."""

    def __init__(self, settings: Settings, match: str) -> None:
        self.aligned = json.loads((ALIGNED / f"{match}.json").read_text(encoding="utf-8"))
        root = settings.data.root / "soccertrack"
        with (root / "mot" / f"{match}.txt").open(encoding="utf-8") as rows:
            self.boxes = parse_boxes(rows)
        video, keypoints = clip_paths(settings, match)
        capture = cv2.VideoCapture(str(video))
        size = (
            int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        )
        capture.release()
        raw = json.loads(keypoints.read_text(encoding="utf-8"))
        pairs = parse_keypoints(raw, settings.pitch.length_m, settings.pitch.width_m)
        self.mapper = PanoramaMapper.fit([p for p, _ in pairs], [m for _, m in pairs], size)
        self.team = {
            int(box): (0 if info["team_side"] == "home" else 1)
            for box, info in self.aligned["boxes"].items()
        }
        self.keeper = {
            int(box): bool(info["goalkeeper"]) for box, info in self.aligned["boxes"].items()
        }
        self.box_of_player = {
            info["player_id"]: int(box) for box, info in self.aligned["boxes"].items()
        }

    def xyxy(self, t: int) -> tuple[list[int], np.ndarray]:
        objects = self.boxes.get(t, ())
        table = np.array([o.xywh for o in objects], np.float64).reshape(-1, 4)
        table[:, 2:] += table[:, :2]
        return [o.track_id for o in objects], table

    def people(self, t: int) -> list[Person]:
        ids, table = self.xyxy(t)
        if not ids:
            return []
        feet = np.column_stack([(table[:, 0] + table[:, 2]) / 2, table[:, 3]])
        return [
            Person(
                id=i,
                role="goalkeeper" if self.keeper.get(i) else "player",
                team=self.team.get(i),  # type: ignore[arg-type]
                x=float(x),
                y=float(y),
            )
            for i, (x, y) in zip(ids, self.mapper.to_pitch(feet), strict=True)
        ]


def _iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    top_left = np.maximum(a[:, None, :2], b[None, :, :2])
    bottom_right = np.minimum(a[:, None, 2:], b[None, :, 2:])
    overlap = np.prod(np.clip(bottom_right - top_left, 0, None), axis=2)
    area_a = np.prod(a[:, 2:] - a[:, :2], axis=1)
    area_b = np.prod(b[:, 2:] - b[:, :2], axis=1)
    return np.asarray(overlap / (area_a[:, None] + area_b[None] - overlap))


def team_agreement(
    messages: list[FrameMessage], boxes: list[dict[int, list[float]]], labels: Labels
) -> dict[str, Any]:
    """Our team for every tracked box overlapping a labelled player (IoU >= 0.5)."""
    pairs = []  # (ours, labelled)
    for message, ours in zip(messages, boxes, strict=True):
        ids, truth = labels.xyxy(message.frame)
        teams = {p.id: p.team for p in message.people}
        mine = [i for i in ours if teams.get(i) is not None]
        if not ids or not mine:
            continue
        overlap = _iou(np.array([ours[i] for i in mine]), truth)
        rows, cols = linear_sum_assignment(-overlap)
        for r, c in zip(rows, cols, strict=True):
            if overlap[r, c] >= 0.5 and ids[c] in labels.team:
                pairs.append((teams[mine[r]], labels.team[ids[c]]))
    table = np.array(pairs).reshape(-1, 2)
    same = float((table[:, 0] == table[:, 1]).mean()) if len(table) else 0.0
    return {"boxes": len(table), "accuracy": round(max(same, 1 - same), 4)}


def ball_timing(
    messages: list[FrameMessage], labels: Labels, touch_labels: list[str], stride: int
) -> dict[str, Any]:
    """The shift (clip frame = label frame + shift) that puts our ball closest to the
    labelled player at their touches, searched over every possible value.

    Used to fix the label clock where the file cannot (see scripts/align_soccertrack.py), and
    checked against the file's answer where it can. It fits one number per match, from a
    different quantity (ball-to-toucher distance) than the one scored (events found).
    """
    frames = len(messages)
    columns = sorted(labels.team)
    column = {box: i for i, box in enumerate(columns)}
    where = np.full((frames, len(columns), 2), np.nan)
    ball = np.full((frames, 2), np.nan)
    for k, message in enumerate(messages):
        if message.ball is not None:
            ball[k] = (message.ball.x, message.ball.y)
        for person in labels.people(message.frame):
            if person.id in column:
                where[k, column[person.id]] = (person.x, person.y)
    touches = [
        e
        for e in labels.aligned["half_events"]
        if e["label"] in touch_labels and labels.box_of_player.get(e["player_id"]) in column
    ]
    label_frame = np.array([e["label_frame"] for e in touches])
    player = np.array([column[labels.box_of_player[e["player_id"]]] for e in touches])
    clip_frames = frames * stride

    def spread(shift: int) -> tuple[float, int, float]:
        t = label_frame + shift
        inside = (t >= 0) & (t < clip_frames)
        rows = t[inside] // stride
        gap = np.hypot(*(ball[rows] - where[rows, player[inside]]).T)
        gap = gap[~np.isnan(gap)]
        if len(gap) < 15:  # too few touches seen to judge
            return np.inf, len(gap), 0.0
        return float(np.median(gap)), len(gap), float((gap <= 2).mean())

    shifts = range(-int(label_frame.max()), clip_frames - int(label_frame.min()) + 1)
    results = {c: spread(c) for c in shifts}
    best = min(results, key=lambda c: results[c][0])
    elsewhere = min(v[0] for c, v in results.items() if abs(c - best) > 2 * FPS)
    median, count, close = results[best]
    return {
        "shift": best,
        "median_m": round(median, 2),
        "touches_with_ball_seen": count,
        "within_2m": round(close, 4),
        "best_median_m_over_2s_away": round(elsewhere, 2),
    }


def labelled_in_clip(
    labels: Labels, shift: int, clip_frames: int, pass_labels: list[str], stoppage_labels: list[str]
) -> list[tuple[str, int]]:
    """Labelled passes and interceptions, in clip frames."""
    events = labelled_events(
        [e | {"frame": e["label_frame"] + shift} for e in labels.aligned["half_events"]],
        pass_labels,
        stoppage_labels,
    )
    return [(kind, f) for kind, f in events if 0 <= f < clip_frames]


# ---- scoring ------------------------------------------------------------------------------


def find_events(
    messages: Iterator[FrameMessage] | list[FrameMessage], rules: EventSettings
) -> list[tuple[str, int]]:
    tracker = PossessionTracker(rules, FPS)
    return [(e.kind, e.frame) for m in messages for e in tracker.update(m)]


def with_labelled_players(messages: list[FrameMessage], labels: Labels) -> list[FrameMessage]:
    return [m.model_copy(update={"people": labels.people(m.frame)}) for m in messages]


def evaluate(
    inputs: dict[str, tuple[list[FrameMessage], list[tuple[str, int]]]],
    rules: EventSettings,
    tolerance: int,
) -> dict[str, Any]:
    total = {kind: EventCounts() for kind in KINDS}
    by_match = {}
    for match, (messages, truth) in inputs.items():
        counts = score(find_events(messages, rules), truth, tolerance)
        by_match[match] = {kind: c.summary() for kind, c in counts.items()}
        total = {kind: total[kind] + counts[kind] for kind in KINDS}
    overall = {kind: c.summary() for kind, c in total.items()}
    mean_f1 = (overall["pass"]["f1"] + overall["interception"]["f1"]) / 2
    return {"overall": overall, "mean_f1": round(mean_f1, 4), "by_match": by_match}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true", help="record the pipeline's messages")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 4))
    args = parser.parse_args()

    settings, options = load_settings(), load_events_eval()
    validation, test = settings.data.soccertrack_validation, settings.data.soccertrack_test
    if args.record:
        with Pool(args.workers) as pool:
            for match in pool.imap_unordered(record, validation + test):
                print(f"{match}: recorded", flush=True)
        return

    tolerance = round(options.tolerance_s * FPS)
    ours, labelled, checks = {}, {}, {}
    for match in validation + test:
        labels = Labels(settings, match)
        messages, boxes = read_replay(match)
        stride = settings.pipeline.frame_stride
        from_ball = ball_timing(messages, labels, options.touch_labels, stride)
        from_file = labels.aligned["timing"]["label_to_clip"]
        shift = from_ball["shift"] if from_file is None else from_file
        clip_frames = labels.aligned["clip_frames"]
        truth = labelled_in_clip(
            labels, shift, clip_frames, options.pass_labels, options.stoppage_labels
        )
        ours[match] = (messages, truth)
        labelled[match] = (with_labelled_players(messages, labels), truth)
        checks[match] = {
            "team_accuracy": team_agreement(messages, boxes, labels),
            "label_clock": {
                "used": shift,
                "source": "file" if from_file is not None else "our ball",
                "from_file": from_file,
                "from_our_ball": from_ball,
            },
            "labelled_events": {k: sum(1 for kind, _ in truth if kind == k) for k in KINDS},
        }
        print(match, checks[match], flush=True)

    grid = options.grid
    tried = []
    for radius, hold, flight in itertools.product(
        grid.control_radius_m, grid.min_hold_frames, grid.max_flight_s
    ):
        rules = EventSettings(control_radius_m=radius, min_hold_frames=hold, max_flight_s=flight)
        result = evaluate({m: ours[m] for m in validation}, rules, tolerance)
        tried.append(
            {
                "rules": rules.model_dump(),
                "mean_f1": result["mean_f1"],
                "overall": result["overall"],
            }
        )
    best = max(tried, key=lambda r: r["mean_f1"])
    chosen = EventSettings.model_validate(best["rules"])
    TUNING.write_text(
        json.dumps(
            {"chosen_by": "mean F1 on the validation matches", "best": best, "tried": tried},
            indent=1,
        )
        + "\n",
        encoding="utf-8",
        newline="\n",
    )

    methods = {
        "nearest_player": (ours, NEAREST_PLAYER),
        "rules": (ours, chosen),
        "rules_labelled_players": (labelled, chosen),
    }
    report: dict[str, Any] = {
        "tolerance_s": options.tolerance_s,
        "validation_matches": validation,
        "test_matches": test,
        "rules": chosen.model_dump(),
        "checks": checks,
    }
    for split, matches in (("validation", validation), ("test", test)):
        report[split] = {
            name: evaluate({m: data[m] for m in matches}, rules, tolerance)
            for name, (data, rules) in methods.items()
        }
        for name, result in report[split].items():
            print(split, name, result["overall"], flush=True)
    RESULTS.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"Wrote {RESULTS}")


if __name__ == "__main__":
    main()
