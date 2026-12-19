"""Ball: compare picking the best ball in each frame with following it and filling gaps.

    uv run python eval/ball.py --tune     # 1. choose settings on SoccerNet valid
    uv run python eval/ball.py            # 2. score them once on test

Uses the saved detections from scripts/cache_tracking.py. Needs no GPU or PyTorch.
"""

import argparse
import itertools
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from matchtracker.config import BallSettings, load_tracking_eval
from matchtracker.data.tracking_cache import CachedClip
from matchtracker.evaluation.ball import BallCounts, Position, count_hits
from matchtracker.tracking.ball import BallTrack

DATA = Path("data/tracking")
TUNING = Path("eval/results/ball_tuning.json")
RESULTS = Path("eval/results/ball.json")
METHODS = ("best_per_frame", "track", "track_and_fill")


def report_balls(clip: CachedClip, stride: int, method: str, settings: BallSettings) -> list[Any]:
    """The ball position we would report for each processed frame."""
    frames = range(0, clip.frames, stride)
    if method == "best_per_frame":  # the M1/M2 demo: the most confident ball, every frame
        out: list[Position | None] = []
        for t in frames:
            balls = clip.found_at(t).balls()
            if len(balls.scores) == 0:
                out.append(None)
                continue
            box = balls.xyxy[int(np.argmax(balls.scores))]
            out.append((float(box[0] + box[2]) / 2, float(box[1] + box[3]) / 2))
        return out
    track = BallTrack(settings, fill_gaps=method == "track_and_fill")
    released = [f for t in frames for f in track.push(clip.found_at(t).balls())]
    return [f.position for f in released + track.flush()]


def score(
    clips: list[CachedClip], stride: int, method: str, settings: BallSettings, radius: float
) -> dict[str, Any]:
    total = BallCounts(0, 0, 0, 0)
    by_match: defaultdict[str, BallCounts] = defaultdict(lambda: BallCounts(0, 0, 0, 0))
    for clip in clips:
        labelled = [clip.balls_at(t) for t in range(0, clip.frames, stride)]
        counts = count_hits(report_balls(clip, stride, method, settings), labelled, radius)
        total += counts
        by_match[clip.game_id] += counts
    return {
        "overall": total.summary(),
        "by_match": {game: c.summary() for game, c in sorted(by_match.items())},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tune", action="store_true", help="try settings on the valid split")
    parser.add_argument("--data", type=Path, default=DATA)
    args = parser.parse_args()

    options = load_tracking_eval()
    split = "valid" if args.tune else "test"
    paths = sorted((args.data / split).glob("*.npz"))
    if not paths:
        raise SystemExit(f"No saved clips in {args.data / split}. Run scripts/cache_tracking.py.")
    clips = [CachedClip.load(p) for p in paths]
    radius = options.ball.hit_radius_widths

    report: dict[str, Any] = {"split": split, "clips": len(clips)}
    if args.tune:
        grid = options.ball.tune
        tried = []
        for start, gate, gap in itertools.product(grid.start_score, grid.gate_widths, grid.max_gap):
            settings = BallSettings(start_score=start, gate_widths=gate, max_gap=gap)
            result = score(clips, grid.stride, "track_and_fill", settings, radius)
            tried.append({"settings": settings.model_dump(), **result})
            print(settings.model_dump(), result["overall"])

        def delay_s(settings: dict[str, Any]) -> float:
            return float((settings["max_gap"] + 1) * grid.stride / grid.fps)

        allowed = [r for r in tried if delay_s(r["settings"]) <= grid.max_delay_s]
        best = max(allowed, key=lambda r: r["overall"]["f1"])
        report |= {
            "stride": grid.stride,
            "chosen_by": f"highest F1, ball delay at most {grid.max_delay_s} s",
            "best": best["settings"],
            "tried": tried,
        }
        output = TUNING
    else:
        if not TUNING.exists():
            raise SystemExit("Run with --tune first: settings are chosen on the valid split.")
        chosen = BallSettings.model_validate(json.loads(TUNING.read_text(encoding="utf-8"))["best"])
        runs = {}
        for method in METHODS:
            for stride in options.strides:
                key = f"{method}/stride_{stride}"
                runs[key] = score(clips, stride, method, chosen, radius)
                print(key, runs[key]["overall"])
        report |= {
            "settings": chosen.model_dump(),
            "hit_radius_widths": options.ball.hit_radius_widths,
            "runs": runs,
        }
        output = RESULTS
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
