"""Build the pitch keypoint dataset from SoccerNet (M4).

    python scripts/prepare_keypoints.py                          # train and valid (21 GB download)
    python scripts/prepare_keypoints.py --stream --clips 1 --data data/trial   # quick trial

For each kept frame, its homography is fitted to the labelled lines and people
(matchtracker.pitch.calibrate), and the pitch landmarks are projected into the picture.
Frames whose fit misses their own line labels are left out. The test split is not touched:
eval/pitch_tv.py scores on it.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from matchtracker.config import load_keypoints, load_settings
from matchtracker.data.remote import clip_of, download_split, open_split
from matchtracker.data.soccernet import parse_clip
from matchtracker.pitch.calibrate import calibrate
from matchtracker.pitch.geometry import flip_index, landmarks, marks
from matchtracker.pitch.keypoints import keypoint_label


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stream", action="store_true", help="fetch only what is needed (slow)")
    parser.add_argument("--clips", type=int, help="use only the first N clips of each split")
    parser.add_argument("--data", type=Path, default=Path("data/keypoints"))
    args = parser.parse_args()

    settings, options = load_settings(), load_keypoints()
    length, width = settings.pitch.length_m, settings.pitch.width_m
    pitch_marks, points = marks(length, width), landmarks(length, width)
    labels = options.labels
    repo, root = settings.data.soccernet_repo, args.data.resolve()
    report = {}

    for split, every in options.keep_one_frame_in.items():
        done = root / f"done_{split}"
        if done.exists():
            print(f"{split}: already prepared")
            continue
        images, label_dir = root / "images" / split, root / "labels" / split
        images.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)
        source = (
            open_split(repo, split)
            if args.stream
            else download_split(repo, split, root / "download")
        )
        kept = dropped = 0
        errors = []
        with source as archive:
            names = sorted({c for m in archive.namelist() if (c := clip_of(m))})[: args.clips]
            for name in names:
                clip = parse_clip(json.loads(archive.read(f"{name}/Labels-GameState.json")))
                previous = None
                for frame in clip.frames[::every]:
                    fit = calibrate(
                        frame, pitch_marks, labels.person_weight, labels.robust_scale_m, previous
                    )
                    good = (
                        fit is not None
                        and fit.line_points >= labels.min_line_points
                        and fit.line_error_m <= labels.max_line_error_m
                    )
                    if fit is None or not good:
                        dropped += 1
                        continue
                    previous = fit.homography
                    errors.append(fit.line_error_m)
                    stem = f"{name}_{frame.file_name.removesuffix('.jpg')}"
                    (images / f"{stem}.jpg").write_bytes(
                        archive.read(f"{name}/img1/{frame.file_name}")
                    )
                    marks_ = keypoint_label(fit.homography, points, frame.width, frame.height)
                    values = " ".join(f"{x:.6f} {y:.6f} {v}" for x, y, v in marks_)
                    # One object per picture: "the pitch", its box the whole frame.
                    (label_dir / f"{stem}.txt").write_text(f"0 0.5 0.5 1 1 {values}\n")
                    kept += 1
        report[split] = {
            "kept": kept,
            "dropped": dropped,
            "median_line_error_m": round(float(np.median(errors)), 4) if errors else None,
        }
        print(split, report[split], flush=True)
        done.touch()  # written last, so its existence means the split is complete

    dataset = {
        "path": root.as_posix(),
        "train": "images/train",
        "val": "images/valid",
        "names": {0: "pitch"},
        "kpt_shape": [len(points), 3],
        "flip_idx": flip_index(points),
    }
    (root / "data.yaml").write_text(yaml.safe_dump(dataset, sort_keys=False), encoding="utf-8")
    if report:
        (root / "label_quality.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
