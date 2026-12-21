"""Pitch mapping on SoccerNet's moving TV camera, and camera-cut detection (M4).

    uv run python eval/pitch_tv.py          # needs data/pitch/ from scripts/cache_pitch.py

Error: each labelled person's feet are mapped through the homography and compared with
their labelled position, in metres. Compared on test:
- labels: fitted to the frame's own line labels; the floor any method can reach here
- baseline: from the model's keypoints with the first, hand-picked settings
- tuned: the settings chosen on valid (configs/keypoints.yaml, ``tuning``), including how long
  a frame without a fit keeps the last one

Cuts: SoccerNet's clips are single shots, so each split's clips are joined end to end and
every join is a true cut. The colour-change threshold is chosen on valid, reported on test.
"""

import argparse
import json
from collections import defaultdict
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from matchtracker.config import KeypointChoice, KeypointUseSettings, load_keypoints, load_settings
from matchtracker.pitch.calibrate import apply
from matchtracker.pitch.cuts import change
from matchtracker.pitch.geometry import landmarks
from matchtracker.pitch.keypoints import HomographyHold, homography_from_keypoints

DATA = Path("data/pitch")
RESULTS = Path("eval/results/pitch_tv.json")
Clip = dict[str, NDArray[Any]]


def load(path: Path) -> Clip:
    with np.load(path, allow_pickle=False) as raw:
        return {key: raw[key] for key in raw.files}


def found_cuts(histograms: NDArray[Any], threshold: float) -> set[int]:
    return {
        t for t in range(1, len(histograms)) if change(histograms[t - 1], histograms[t]) > threshold
    }


def match_cuts(truth: set[int], found: set[int], tolerance: int) -> tuple[int, int, int]:
    """Correct, missed and false cuts; each true cut matches at most one detection."""
    unused, correct = set(found), 0
    for t in sorted(truth):
        near = [f for f in sorted(unused) if abs(f - t) <= tolerance]
        if near:
            unused.remove(near[0])
            correct += 1
    return correct, len(truth) - correct, len(unused)


def cut_scores(clips: list[Clip], threshold: float, tolerance: int) -> dict[str, float | int]:
    """All clips joined end to end: a true cut at every join, none anywhere else."""
    histograms = np.concatenate([c["histogram"] for c in clips])
    joins = set(np.cumsum([len(c["histogram"]) for c in clips])[:-1].tolist())
    correct, missed, false = match_cuts(joins, found_cuts(histograms, threshold), tolerance)
    precision = correct / (correct + false) if correct + false else 0.0
    recall = correct / (correct + missed) if correct + missed else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "threshold": threshold,
        "cuts": len(joins),
        "frames": len(histograms),
        "correct": correct,
        "missed": missed,
        "false": false,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
    }


def raw_homographies(clip: Clip, use: KeypointUseSettings) -> list[Any]:
    """The model's homography for each frame, or None."""
    pitch = load_settings().pitch
    points = landmarks(pitch.length_m, pitch.width_m)
    return [
        homography_from_keypoints(
            k.astype(np.float64), points, use, pitch_size=(pitch.length_m, pitch.width_m)
        )
        for k in clip["keypoints"]
    ]


def held(hs: list[Any], max_frames: int, cuts: set[int]) -> list[Any]:
    hold = HomographyHold(max_frames)
    return [hold.update(h, t in cuts) for t, h in enumerate(hs)]


def errors(clip: Clip, hs: list[Any]) -> tuple[list[float], int]:
    """Per-person errors in solved frames, and how many frames had no homography."""
    out, unsolved = [], 0
    for t, h in enumerate(hs):
        rows = clip["people_frame"] == t
        if h is None:
            unsolved += 1
            continue
        if rows.any():
            mapped = apply(h, clip["people_feet"][rows].astype(np.float64))
            out += np.linalg.norm(mapped - clip["people_pitch"][rows], axis=1).tolist()
    return out, unsolved


def summary(errs: list[float], unsolved: int, frames: int) -> dict[str, float | int]:
    e = np.array(errs)
    return {
        "median_m": round(float(np.median(e)), 3) if len(e) else float("nan"),
        "p95_m": round(float(np.percentile(e, 95)), 3) if len(e) else float("nan"),
        "people_scored": len(e),
        "frames": frames,
        "frames_without_homography": unsolved,
        "share_without_homography": round(unsolved / frames, 4) if frames else 0.0,
    }


def score(clips: list[Clip], hs_per_clip: list[list[Any]]) -> dict[str, Any]:
    all_errs: list[float] = []
    unsolved = frames = 0
    by_match: defaultdict[str, list[Any]] = defaultdict(lambda: [[], 0, 0])
    for clip, hs in zip(clips, hs_per_clip, strict=True):
        errs, missing = errors(clip, hs)
        all_errs += errs
        unsolved += missing
        frames += len(hs)
        entry = by_match[str(clip["game_id"])]
        entry[0] += errs
        entry[1] += missing
        entry[2] += len(hs)
    return {
        "overall": summary(all_errs, unsolved, frames),
        "by_match": {g: summary(*v) for g, v in sorted(by_match.items())},
    }


def with_choice(use: KeypointUseSettings, choice: KeypointChoice) -> KeypointUseSettings:
    return use.model_copy(update=choice.model_dump())


def keypoint_runs(
    clips: list[Clip], use: KeypointUseSettings, choices: list[KeypointChoice], threshold: float
) -> dict[KeypointChoice, dict[str, Any]]:
    """Score each choice. Fits depend only on confidence and count, so each is made once."""
    cuts = [found_cuts(c["histogram"], threshold) for c in clips]
    fits: dict[tuple[float, int], list[list[Any]]] = {}
    out = {}
    for choice in choices:
        key = (choice.min_confidence, choice.min_keypoints)
        if key not in fits:
            fits[key] = [raw_homographies(c, with_choice(use, choice)) for c in clips]
        hs = [held(h, choice.max_hold_frames, k) for h, k in zip(fits[key], cuts, strict=True)]
        out[choice] = score(clips, hs)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    args = parser.parse_args()

    options = load_keypoints()
    clips = {s: [load(p) for p in sorted((args.data / s).glob("*.npz"))] for s in ("valid", "test")}
    if not clips["valid"] or not clips["test"]:
        raise SystemExit(f"Saved clips missing in {args.data}. Run scripts/cache_pitch.py.")

    # Cuts first: holding a homography stops at a detected cut.
    tolerance = options.cuts.tolerance_frames
    tried_cuts = [cut_scores(clips["valid"], t, tolerance) for t in options.cuts.thresholds]
    threshold = max(tried_cuts, key=lambda r: (r["f1"], -r["threshold"]))["threshold"]
    print("cuts, valid:", [(r["threshold"], r["f1"]) for r in tried_cuts], flush=True)

    # Keypoint settings: tuned on valid only.
    tuning = options.tuning
    grid = [
        KeypointChoice(min_confidence=c, min_keypoints=k, max_hold_frames=h)
        for c, k, h in product(tuning.min_confidence, tuning.min_keypoints, tuning.max_hold_frames)
    ]
    valid_runs = keypoint_runs(clips["valid"], options.use, grid, threshold)
    allowed = [
        c
        for c, r in valid_runs.items()
        if r["overall"]["share_without_homography"] <= tuning.max_unsolved_share
    ]
    chosen = min(allowed, key=lambda c: valid_runs[c]["overall"]["p95_m"])
    configured = KeypointChoice(**options.use.model_dump(include=set(KeypointChoice.model_fields)))
    if chosen != configured:
        print(f"Note: configs/keypoints.yaml uses {configured}, but valid chose {chosen}.")

    test_runs = keypoint_runs(clips["test"], options.use, [tuning.baseline, chosen], threshold)
    report: dict[str, Any] = {
        "cuts": {
            "tuned_on": "valid",
            "tried": tried_cuts,
            "chosen_threshold": threshold,
            "test": cut_scores(clips["test"], threshold, tolerance),
        },
        "tuning": {
            "rule": "lowest valid p95 with at most max_unsolved_share of frames unsolved",
            "max_unsolved_share": tuning.max_unsolved_share,
            "chosen": chosen.model_dump(),
            "baseline": tuning.baseline.model_dump(),
            "valid": [
                c.model_dump()
                | {k: r["overall"][k] for k in ("median_m", "p95_m")}
                | {"unsolved": r["overall"]["share_without_homography"]}
                for c, r in valid_runs.items()
            ],
        },
        "labels": score(
            clips["test"],
            [[h if np.isfinite(h[0, 0]) else None for h in c["truth_h"]] for c in clips["test"]],
        ),
        "baseline": test_runs[tuning.baseline],
        "tuned": test_runs[chosen],
    }
    for method in ("labels", "baseline", "tuned"):
        print(method, report[method]["overall"], flush=True)
    print("cuts, test:", report["cuts"]["test"])
    RESULTS.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"Wrote {RESULTS}")


if __name__ == "__main__":
    main()
