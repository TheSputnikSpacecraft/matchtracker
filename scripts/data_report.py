"""Summarise every SoccerNet label file and check the splits for leakage.

    uv run python scripts/data_report.py

Reads labels remotely (no images) and writes eval/results/data_report.json.
"""

import json
from collections import Counter
from pathlib import Path

from matchtracker.config import load_settings
from matchtracker.data.remote import open_split
from matchtracker.data.soccernet import parse_clip, shared_games

OUTPUT = Path("eval/results/data_report.json")


def main() -> None:
    settings = load_settings()
    report: dict[str, object] = {"dataset": settings.data.soccernet_repo}
    games: dict[str, list[str]] = {}
    for split in ("train", "valid", "test"):
        counts: Counter[str] = Counter()
        clips = frames = frames_with_ball = frames_with_lines = 0
        games[split] = []
        with open_split(settings.data.soccernet_repo, split) as archive:
            for member in sorted(archive.namelist()):
                if not member.endswith("Labels-GameState.json"):
                    continue
                clip = parse_clip(json.loads(archive.read(member)))
                clips += 1
                frames += len(clip.frames)
                frames_with_ball += sum(
                    any(o.cls == "ball" for o in f.objects) for f in clip.frames
                )
                frames_with_lines += sum(bool(f.lines) for f in clip.frames)
                counts += clip.class_counts()
                games[split].append(clip.game_id)
        report[split] = {
            "clips": clips,
            "frames": frames,
            "frames_with_ball": frames_with_ball,
            "frames_with_pitch_lines": frames_with_lines,
            "boxes": dict(sorted(counts.items())),
            "clips_per_game": dict(sorted(Counter(games[split]).items())),
        }
        print(split, json.dumps(report[split]))
    report["games_in_more_than_one_split"] = shared_games(games)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    print("Games in more than one split:", report["games_in_more_than_one_split"])


if __name__ == "__main__":
    main()
