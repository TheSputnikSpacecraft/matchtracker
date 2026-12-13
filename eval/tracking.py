"""Compare trackers on SoccerNet from saved detections (scripts/cache_tracking.py).

    uv run --extra vision python eval/tracking.py --tune     # 1. choose settings on valid
    uv run --extra vision python eval/tracking.py            # 2. score them once on test

Each tracker runs on our detector's boxes, and again on the labelled boxes. With labelled
boxes nothing is missed or invented, so what is left is the tracker's own error.
"""

import argparse
import json
import os
from collections import defaultdict
from collections.abc import Iterator
from multiprocessing import Pool
from multiprocessing.pool import Pool as WorkerPool
from pathlib import Path
from typing import Any

import numpy as np

from matchtracker.config import TrackingSettings, load_settings, load_tracking_eval
from matchtracker.data.tracking_cache import CachedClip
from matchtracker.detection.detector import Detections
from matchtracker.evaluation.tracking import IdBoxes, Raw, combine, score_sequence, summary
from matchtracker.tracking.tracker import PlayerTracker

DATA = Path("data/tracking")
TUNING = Path("eval/results/tracking_tuning.json")
RESULTS = Path("eval/results/tracking.json")
# name -> (method, camera motion). The middle one shows how much camera motion alone adds.
VARIANTS = {
    "bytetrack": ("bytetrack", "none"),
    "botsort_no_motion": ("botsort", "none"),
    "botsort": ("botsort", "sparseOptFlow"),
}
Job = tuple[Path, dict[str, Any], int, str]  # clip file, tracker settings, stride, boxes


def run_clip(job: Job) -> tuple[str, Raw]:
    """Track one clip and score it. Returns the clip's match and its raw counts."""
    path, options, stride, boxes = job
    clip = CachedClip.load(path)
    settings = TrackingSettings.model_validate(options)
    tracker = PlayerTracker(settings)
    use_motion = settings.method == "botsort" and settings.camera_motion != "none"
    truth, found = [], []
    for t in range(0, clip.frames, stride):
        people = clip.people_at(t)
        if boxes == "labels":
            ones = np.ones(len(people.cls))
            given = Detections(people.xyxy.astype(np.float64), ones, people.cls.astype(np.float64))
        else:
            given = clip.found_at(t).people()
        motion = clip.motion[stride][t] if use_motion else None
        tracks = tracker.update(given, (clip.height, clip.width), motion)
        truth.append(IdBoxes(people.track_id.astype(np.int64), people.xyxy.astype(np.float64)))
        found.append(
            IdBoxes(
                np.array([k.id for k in tracks], np.int64),
                np.array([k.xyxy for k in tracks], np.float64).reshape(-1, 4),
            )
        )
    return clip.game_id, score_sequence(truth, found)


def score(
    pool: WorkerPool, clips: list[Path], options: dict[str, Any], stride: int, boxes: str
) -> dict[str, Any]:
    """Overall and per-match scores for one tracker configuration."""
    jobs: list[Job] = [(path, options, stride, boxes) for path in clips]
    by_match: defaultdict[str, dict[str, Raw]] = defaultdict(dict)
    every: dict[str, Raw] = {}
    for path, (game, raw) in zip(clips, pool.map(run_clip, jobs), strict=True):
        by_match[game][path.stem] = raw
        every[path.stem] = raw
    return {
        "overall": summary(combine(every)),
        "by_match": {game: summary(combine(raws)) for game, raws in sorted(by_match.items())},
    }


def tuning_grid(base: dict[str, Any]) -> Iterator[tuple[str, dict[str, Any]]]:
    grid = load_tracking_eval().tune
    for name in ("bytetrack", "botsort"):
        method, motion = VARIANTS[name]
        for lost in grid.lost_frames:
            for match in grid.match_threshold:
                options = base | {
                    "method": method,
                    "camera_motion": motion,
                    "lost_frames": lost,
                    "match_threshold": match,
                }
                yield name, options


def tune(pool: WorkerPool, clips: list[Path]) -> dict[str, Any]:
    """Try every setting in the grid on the valid split; keep the best HOTA per tracker."""
    stride = load_tracking_eval().tune.stride
    tried: list[dict[str, Any]] = []
    for name, settings in tuning_grid(load_settings().tracking.model_dump()):
        result = score(pool, clips, settings, stride, "detections")
        tried.append({"tracker": name, "settings": settings, **result})
        print(name, settings["lost_frames"], settings["match_threshold"], result["overall"])
    best = {}
    for name in ("bytetrack", "botsort"):
        mine = [r for r in tried if r["tracker"] == name]
        best[name] = max(mine, key=lambda r: r["overall"]["hota"])["settings"]
    return {"stride": stride, "chosen_by": "highest HOTA", "best": best, "tried": tried}


def test(pool: WorkerPool, clips: list[Path]) -> dict[str, Any]:
    """Score each tracker once, with the settings chosen on valid."""
    if not TUNING.exists():
        raise SystemExit("Run with --tune first: settings are chosen on the valid split.")
    chosen = json.loads(TUNING.read_text(encoding="utf-8"))["best"]
    chosen["botsort_no_motion"] = chosen["botsort"] | {"camera_motion": "none"}
    runs: dict[str, Any] = {}
    for name in VARIANTS:
        for boxes in ("detections", "labels"):
            for stride in load_tracking_eval().strides:
                key = f"{name}/{boxes}/stride_{stride}"
                runs[key] = {"settings": chosen[name]} | score(
                    pool, clips, chosen[name], stride, boxes
                )
                print(key, runs[key]["overall"])
    return {"runs": runs}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tune", action="store_true", help="try settings on the valid split")
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    args = parser.parse_args()

    split = "valid" if args.tune else "test"
    clips = sorted((args.data / split).glob("*.npz"))
    if not clips:
        raise SystemExit(f"No saved clips in {args.data / split}. Run scripts/cache_tracking.py.")
    with Pool(args.workers) as pool:
        report = {"split": split, "clips": len(clips)} | (
            tune(pool, clips) if args.tune else test(pool, clips)
        )
    output = TUNING if args.tune else RESULTS
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
