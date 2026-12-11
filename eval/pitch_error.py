"""Pitch-mapping error on SoccerTrack's hand-marked points.

    uv run python eval/pitch_error.py --match 117093

Leave-one-out: hide one point, fit to the rest, then measure how far the hidden point lands
from its true position. Repeat for every point. This stops a model scoring well by
memorising the points it is tested on.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

from matchtracker.config import load_settings
from matchtracker.data.soccertrack import parse_keypoints
from matchtracker.pitch.panorama import PanoramaMapper

Array = NDArray[np.float64]
IMAGE_SIZE = (4096, 1080)  # every released clip, per the dataset's mot/README.md


def plain_homography(pixels: Array, metres: Array, point: Array) -> Array:
    matrix, _ = cv2.findHomography(pixels, metres)
    return np.asarray(cv2.perspectiveTransform(point.reshape(1, 1, 2), matrix)[0, 0], np.float64)


def spherical(pixels: Array, metres: Array, point: Array) -> Array:
    return np.asarray(PanoramaMapper.fit(pixels, metres, IMAGE_SIZE).to_pitch(point)[0])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--match", default="117093")
    match = parser.parse_args().match
    settings = load_settings()
    path = settings.data.root / "soccertrack" / "raw" / match / f"{match}_keypoints.json"
    pairs = parse_keypoints(
        json.loads(path.read_text(encoding="utf-8")),
        settings.pitch.length_m,
        settings.pitch.width_m,
    )
    pixels = np.array([p for p, _ in pairs])
    metres = np.array([m for _, m in pairs])

    report: dict[str, object] = {"match": match, "points": len(pairs), "method": "leave-one-out"}
    for name, predict in (("homography", plain_homography), ("spherical_lens", spherical)):
        errors = []
        for i in range(len(pairs)):
            rest = np.arange(len(pairs)) != i
            guess = predict(pixels[rest], metres[rest], pixels[i])
            errors.append(float(np.linalg.norm(guess - metres[i])))
        report[name] = {
            "median_m": round(float(np.median(errors)), 2),
            "p95_m": round(float(np.percentile(errors, 95)), 2),
            "max_m": round(max(errors), 2),
        }
    output = Path("eval/results/pitch_error.json")
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
