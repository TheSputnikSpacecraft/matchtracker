"""Cut out labelled players from SoccerNet frames, for scoring team assignment.

    uv run python scripts/cache_team_crops.py                 # valid and test, streamed
    uv run python scripts/cache_team_crops.py --clips 1       # a quick trial

Only a few frames per clip are needed (configs/team_eval.yaml), so they are streamed from
the remote zips instead of downloading 20 GB. Labelled boxes are used, not detections, so a
team mistake is never really a detector mistake. Crops stay in data/teams/: SoccerNet images
are not to be shared.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from matchtracker.config import load_settings, load_team_eval
from matchtracker.data.remote import clip_of, decode_jpeg, open_split
from matchtracker.data.soccernet import parse_clip
from matchtracker.data.tracking_cache import TEAMS
from matchtracker.detection.classes import CLASS_NAMES

PEOPLE_WITH_TEAMS = ("player", "goalkeeper")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits", nargs="+", default=["valid", "test"])
    parser.add_argument("--clips", type=int, help="only the first N clips of each split")
    parser.add_argument("--output", type=Path, default=Path("data/teams"))
    args = parser.parse_args()

    options, repo = load_team_eval(), load_settings().data.soccernet_repo
    size = (options.crop_width, options.crop_height)
    for split in args.splits:
        folder = args.output / split
        folder.mkdir(parents=True, exist_ok=True)
        with open_split(repo, split) as archive:
            names = sorted({c for m in archive.namelist() if (c := clip_of(m))})[: args.clips]
            for name in names:
                path = folder / f"{name}.npz"
                if path.exists():
                    continue
                clip = parse_clip(json.loads(archive.read(f"{name}/Labels-GameState.json")))
                rows: list[tuple[int, int, int, int, float]] = []
                crops = []
                for t in range(0, len(clip.frames), options.every_n_frames):
                    frame = clip.frames[t]
                    jpeg = archive.read(f"{name}/img1/{frame.file_name}")
                    image = decode_jpeg(jpeg)
                    for o in frame.objects:
                        if o.cls not in PEOPLE_WITH_TEAMS or o.team not in TEAMS:
                            continue
                        x, y, w, h = (round(v) for v in o.xywh)
                        x, y = max(x, 0), max(y, 0)
                        part = image[y : y + h, x : x + w]
                        if part.shape[0] < 4 or part.shape[1] < 4:
                            continue  # a sliver at the image edge
                        crops.append(cv2.resize(part, size, interpolation=cv2.INTER_AREA))
                        pitch_x = o.pitch_xy[0] if o.pitch_xy else float("nan")
                        rows.append(
                            (t, o.track_id, CLASS_NAMES.index(o.cls), TEAMS.index(o.team), pitch_x)
                        )
                table = np.array(rows, np.float64).reshape(-1, 5)
                partial = path.with_suffix(".partial")
                with partial.open("wb") as file:
                    np.savez_compressed(
                        file,
                        game_id=np.array(clip.game_id),
                        crops=np.array(crops, np.uint8).reshape(-1, size[1], size[0], 3),
                        frame=table[:, 0].astype(np.int32),
                        track_id=table[:, 1].astype(np.int32),
                        cls=table[:, 2].astype(np.int32),
                        team=table[:, 3].astype(np.int32),
                        pitch_x=table[:, 4],
                    )
                partial.replace(path)
                print(f"{split} {name}: {len(crops)} crops", flush=True)


if __name__ == "__main__":
    main()
