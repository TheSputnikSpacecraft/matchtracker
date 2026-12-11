"""Draw labels on one downloaded SoccerNet frame, as a visual check.

    uv run python scripts/annotate_sample.py --split test --clip SNGS-147 --frame 1

The image goes under data/ (git-ignored): SoccerNet frames must not be published.
"""

import argparse
import json

import cv2
import numpy as np

from matchtracker.config import load_settings
from matchtracker.data.draw import draw_labels
from matchtracker.data.soccernet import parse_clip


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", required=True)
    parser.add_argument("--clip", required=True)
    parser.add_argument("--frame", type=int, default=1)
    args = parser.parse_args()

    root = load_settings().data.root
    folder = root / "soccernet" / args.split / args.clip
    clip = parse_clip(json.loads((folder / "Labels-GameState.json").read_text(encoding="utf-8")))
    file_name = f"{args.frame:06d}.jpg"
    frame = next(f for f in clip.frames if f.file_name == file_name)
    image = cv2.imread(str(folder / "img1" / file_name))
    if image is None:
        parser.error(f"frame {args.frame} is not downloaded")

    output = root / "samples" / f"{args.clip}_{file_name}"
    output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output), draw_labels(np.asarray(image, np.uint8), frame)):
        parser.error(f"could not write {output}")
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
