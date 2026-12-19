"""Pitch mapping on SoccerNet's moving TV camera, and camera-cut detection (M4).

    uv run python eval/pitch_tv.py          # needs data/pitch/ from scripts/cache_pitch.py

Error: each labelled person's feet are mapped through the homography and compared with
their labelled position, in metres. Three homographies are compared:
- labels: fitted to the frame's own line labels; the floor any method can reach here
- keypoints: from the model's keypoints, frame by frame; some frames get none
- keypoints, hold: when a frame gets none, keep the last one, unless the camera cut since

Cut threshold: chosen on valid, reported on test.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from matchtracker.config import load_keypoints, load_settings
from matchtracker.pitch.calibrate import apply
from matchtracker.pitch.cuts import change
from matchtracker.pitch.geometry import landmarks
from matchtracker.pitch.keypoints import homography_from_keypoints

DATA = Path("data/pitch")
RESULTS = Path("eval/results/pitch_tv.json")
METHODS = ("labels", "keypoints", "keypoints_hold")


def load(path: Path) -> dict[str, NDArray[Any]]:
    with np.load(path, allow_pickle=False) as raw:
        return {key: raw[key] for key in raw.files}


def true_cuts(clip: dict[str, NDArray[Any]], jump_m: float) -> set[int]:
    """Frames starting a new shot, judged by the label-fitted homographies."""
    h = clip["truth_h"]
    centre = np.array([[960.0, 540.0]])
    cuts = set()
    for t in range(1, len(h)):
        if np.isfinite(h[t - 1, 0, 0]) and np.isfinite(h[t, 0, 0]):
            jump = np.linalg.norm(apply(h[t], centre) - apply(h[t - 1], centre))
            if jump > jump_m:
                cuts.add(t)
    return cuts


def found_cuts(clip: dict[str, NDArray[Any]], threshold: float) -> set[int]:
    hist = clip["histogram"]
    return {t for t in range(1, len(hist)) if change(hist[t - 1], hist[t]) > threshold}


def match_cuts(truth: set[int], found: set[int], tolerance: int) -> tuple[int, int, int]:
    """Correct, missed and false cuts; each true cut matches at most one detection."""
    unused, correct = set(found), 0
    for t in sorted(truth):
        near = [f for f in sorted(unused) if abs(f - t) <= tolerance]
        if near:
            unused.remove(near[0])
            correct += 1
    return correct, len(truth) - correct, len(unused)


def homographies(clip: dict[str, NDArray[Any]], method: str, cuts: set[int]) -> list[Any]:
    if method == "labels":
        return [h if np.isfinite(h[0, 0]) else None for h in clip["truth_h"]]
    settings = load_settings().pitch
    points, use = landmarks(settings.length_m, settings.width_m), load_keypoints().use
    out, last = [], None
    for t, keypoints in enumerate(clip["keypoints"]):
        if t in cuts:
            last = None  # a new shot: the old homography means nothing here
        h = homography_from_keypoints(
            keypoints.astype(np.float64),
            points,
            use,
            pitch_size=(settings.length_m, settings.width_m),
        )
        if h is not None:
            last = h
        out.append(h if method == "keypoints" else last)
    return out


def errors(clip: dict[str, NDArray[Any]], hs: list[Any]) -> tuple[list[float], int]:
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    args = parser.parse_args()

    cut_options = load_keypoints().cuts
    clips = {s: [load(p) for p in sorted((args.data / s).glob("*.npz"))] for s in ("valid", "test")}
    if not clips["test"]:
        raise SystemExit(f"No saved clips in {args.data / 'test'}. Run scripts/cache_pitch.py.")

    # Cuts: choose the threshold on valid by F1, then report test.
    def cut_scores(split: str, threshold: float) -> dict[str, float | int]:
        correct = missed = false = 0
        for clip in clips[split]:
            truth = true_cuts(clip, cut_options.truth_jump_m)
            c, m, f = match_cuts(truth, found_cuts(clip, threshold), cut_options.tolerance_frames)
            correct, missed, false = correct + c, missed + m, false + f
        precision = correct / (correct + false) if correct + false else 0.0
        recall = correct / (correct + missed) if correct + missed else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        return {
            "threshold": threshold,
            "correct": correct,
            "missed": missed,
            "false": false,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
        }

    tuning_split = "valid" if clips["valid"] else "test"
    tried = [cut_scores(tuning_split, t) for t in cut_options.thresholds]
    chosen = max(tried, key=lambda r: (r["f1"], -r["threshold"]))["threshold"]
    report: dict[str, Any] = {
        "cuts": {
            "tuned_on": tuning_split,
            "tried": tried,
            "chosen_threshold": chosen,
            "test": cut_scores("test", chosen),
        },
    }

    for method in METHODS:
        all_errs: list[float] = []
        unsolved = frames = 0
        by_match: defaultdict[str, list[Any]] = defaultdict(lambda: [[], 0, 0])
        for clip in clips["test"]:
            hs = homographies(clip, method, found_cuts(clip, chosen))
            errs, missing = errors(clip, hs)
            all_errs += errs
            unsolved += missing
            frames += len(hs)
            entry = by_match[str(clip["game_id"])]
            entry[0] += errs
            entry[1] += missing
            entry[2] += len(hs)
        report[method] = {
            "overall": summary(all_errs, unsolved, frames),
            "by_match": {g: summary(*v) for g, v in sorted(by_match.items())},
        }
        print(method, report[method]["overall"], flush=True)
    print("cuts", report["cuts"]["test"])
    RESULTS.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"Wrote {RESULTS}")


if __name__ == "__main__":
    main()
