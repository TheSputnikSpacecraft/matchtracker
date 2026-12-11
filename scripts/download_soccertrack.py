"""Download one SoccerTrack v2 match: short clip, boxes, calibration and pass events.

The dataset is gated. See .env.example for the one-off access steps. Example:

    uv run python scripts/download_soccertrack.py --match 117093
"""

import argparse
import sys

from huggingface_hub import snapshot_download
from huggingface_hub.errors import GatedRepoError, LocalTokenNotFoundError, RepositoryNotFoundError

from matchtracker.config import load_settings


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--match", required=True, help="match id, e.g. 117093")
    match = parser.parse_args().match
    if not match.isdigit():
        parser.error("--match must be a numeric id")

    data = load_settings().data
    target = data.root / "soccertrack"
    try:
        snapshot_download(
            data.soccertrack_repo,
            repo_type="dataset",
            local_dir=target,
            allow_patterns=[
                "README.md",
                "CHANGES*.md",
                "mot/README.md",
                f"mot/{match}.txt",
                f"mot/clips/{match}.mp4",
                f"bas/{match}/*",
                f"raw/{match}/*homography.npy",
                f"raw/{match}/*camera_intrinsics.npz",
                f"raw/{match}/*keypoints.json",
                f"raw/{match}/*padding_info.csv",
            ],
        )
    except (GatedRepoError, LocalTokenNotFoundError, RepositoryNotFoundError):
        sys.exit("No access to SoccerTrack v2. Follow the steps in .env.example, then retry.")
    if not (target / "mot" / "clips" / f"{match}.mp4").exists():
        sys.exit(f"Match {match} has no clip in the dataset.")
    print(f"Saved match {match} to {target}")


if __name__ == "__main__":
    main()
