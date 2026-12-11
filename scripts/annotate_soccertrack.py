"""Draw SoccerTrack boxes and pitch keypoints on one frame, as a visual check.

uv run python scripts/annotate_soccertrack.py --match 117093 --frame 0
"""

import argparse
import json

import cv2
import numpy as np

from matchtracker.config import load_settings
from matchtracker.data.draw import draw_labels
from matchtracker.data.soccernet import LabelledFrame
from matchtracker.data.soccertrack import parse_boxes, parse_keypoints


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--match", required=True)
    parser.add_argument("--frame", type=int, default=0)
    args = parser.parse_args()

    settings = load_settings()
    root = settings.data.root / "soccertrack"
    video = cv2.VideoCapture(str(root / "mot" / "clips" / f"{args.match}.mp4"))
    video.set(cv2.CAP_PROP_POS_FRAMES, args.frame)
    ok, image = video.read()
    video.release()
    if not ok:
        parser.error(f"cannot read frame {args.frame}")

    with (root / "mot" / f"{args.match}.txt").open(encoding="utf-8") as rows:
        objects = parse_boxes(rows)[args.frame]
    height, width = image.shape[:2]
    frame = LabelledFrame(str(args.frame), width, height, objects, {})
    out = draw_labels(np.asarray(image, np.uint8), frame)

    raw = json.loads((root / "raw" / args.match / f"{args.match}_keypoints.json").read_text())
    for (px, py), _ in parse_keypoints(raw, settings.pitch.length_m, settings.pitch.width_m):
        cv2.circle(out, (round(px), round(py)), 6, (255, 0, 255), -1)

    output = settings.data.root / "samples" / f"{args.match}_{args.frame:06d}.jpg"
    output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output), out):
        parser.error(f"could not write {output}")
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
