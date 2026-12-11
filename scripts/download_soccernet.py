"""Download chosen SoccerNet clips. Example:

uv run python scripts/download_soccernet.py --split test --clips SNGS-147 --every 25
"""

import argparse
from pathlib import Path

from matchtracker.config import load_settings
from matchtracker.data.remote import clip_of, open_split


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["train", "valid", "test"], required=True)
    parser.add_argument("--clips", nargs="+", required=True, help="e.g. SNGS-147")
    parser.add_argument("--every", type=int, default=1, help="keep 1 frame in N")
    args = parser.parse_args()
    if args.every < 1:
        parser.error("--every must be at least 1")

    settings = load_settings()
    target: Path = settings.data.root / "soccernet" / args.split
    with open_split(settings.data.soccernet_repo, args.split) as archive:
        members = [m for m in archive.namelist() if clip_of(m) in args.clips]
        missing = set(args.clips) - {clip_of(m) for m in members}
        if missing:
            parser.error(f"not in {args.split}: {sorted(missing)}")
        for member in sorted(members):
            path = target / member
            is_image = path.suffix == ".jpg"
            # Frames are numbered from 1, so this keeps 1, 1+N, 1+2N, ...
            if path.exists() or (is_image and (int(path.stem) - 1) % args.every):
                continue
            data = archive.read(member)
            path.parent.mkdir(parents=True, exist_ok=True)
            # Write then rename, so an interrupted download never looks complete.
            part = path.with_name(path.name + ".part")
            part.write_bytes(data)
            part.replace(path)
    print(f"Saved {len(args.clips)} clip(s) to {target}")


if __name__ == "__main__":
    main()
