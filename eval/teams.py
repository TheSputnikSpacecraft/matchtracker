"""Team assignment: shirt colour vs SigLIP embeddings, on SoccerNet's labelled players.

    uv run python scripts/cache_team_crops.py                 # cut the crops first
    uv run --extra vision python eval/teams.py

For each clip, the two teams are learnt from the players in its first frames, then every
later player is put in a team and compared with the label. Which group is called "0" is
arbitrary, so each clip is scored with whichever naming fits better. Nothing here was tuned:
the settings in configs/default.yaml were fixed before scoring.
"""

import argparse
import json
from collections import Counter, defaultdict
from collections.abc import Callable
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
from numpy.typing import NDArray

from matchtracker.config import load_settings, load_team_eval
from matchtracker.detection.classes import GOALKEEPER, PLAYER
from matchtracker.teams.assign import TeamModel, TeamSides
from matchtracker.teams.colour import shirt_colours

DATA = Path("data/teams")
RESULTS = Path("eval/results/teams.json")
TIMING_CROPS = 256
Describe = Callable[[list[NDArray[np.uint8]]], NDArray[np.float64]]


def score_clip(
    clip: dict[str, NDArray[Any]], features: NDArray[np.float64], learn_frames: int, seed: int
) -> Counter[str]:
    frames = sorted(set(clip["frame"].tolist()))
    learning = np.isin(clip["frame"], frames[:learn_frames])
    players = clip["cls"] == PLAYER
    model = TeamModel.fit(features[learning & players], seed)
    predicted = model.predict(features)
    truth = clip["team"]

    scored = ~learning & players
    flip = (predicted[scored] == truth[scored]).mean() < 0.5  # name the groups to fit best
    named = 1 - predicted if flip else predicted
    counts: Counter[str] = Counter()
    counts["players"] += int(scored.sum())
    counts["players_correct"] += int((named[scored] == truth[scored]).sum())

    # Per player: the majority of their frames, as the live demo votes per track.
    for track in np.unique(clip["track_id"][scored]):
        mine = scored & (clip["track_id"] == track)
        vote = Counter(named[mine].tolist()).most_common(1)[0][0]
        counts["tracks"] += 1
        counts["tracks_correct"] += int(vote == truth[mine][0])

    # Goalkeepers: by which goal they stand at, with each team's side learnt from where its
    # players have been in the frames so far (as the live demo learns it).
    sides = TeamSides()
    for frame in frames:
        now = clip["frame"] == frame
        sides.add(clip["pitch_x"][now & players].tolist(), named[now & players].tolist())
        if frame not in frames[:learn_frames]:
            for i in np.flatnonzero(now & (clip["cls"] == GOALKEEPER)):
                counts["keepers"] += 1
                counts["keepers_correct"] += int(sides.keeper_team(clip["pitch_x"][i]) == truth[i])
    return counts


def ms_per_crop(describe: Describe, crops: list[NDArray[np.uint8]], repeats: int = 3) -> float:
    """Median time over a few passes, after one warm-up pass. Timed apart from the scoring run
    so a long run cannot be skewed by the laptop sleeping or other work."""
    describe(crops)
    times = []
    for _ in range(repeats):
        start = perf_counter()
        describe(crops)
        times.append(perf_counter() - start)
    return round(1000 * float(np.median(times)) / len(crops), 2)


def rates(counts: Counter[str]) -> dict[str, float | int]:
    def rate(kind: str) -> float:
        return round(counts[f"{kind}_correct"] / counts[kind], 4) if counts[kind] else 0.0

    return {
        "player_accuracy": rate("players"),
        "per_player_vote_accuracy": rate("tracks"),
        "goalkeeper_accuracy": rate("keepers"),
        **{k: v for k, v in sorted(counts.items())},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits", nargs="+", default=["valid", "test"])
    parser.add_argument("--methods", nargs="+", default=["colour", "embedding"])
    args = parser.parse_args()

    settings, options = load_settings().teams, load_team_eval()
    describers: dict[str, Describe] = {"colour": lambda crops: shirt_colours(crops, settings)}
    if "embedding" in args.methods:
        from matchtracker.teams.embedding import SiglipEmbedder

        describers["embedding"] = SiglipEmbedder(settings)

    report: dict[str, Any] = {
        "learn_frames": options.learn_frames,
        "every_n_frames": options.every_n_frames,
    }
    for split in args.splits:
        paths = sorted((DATA / split).glob("*.npz"))
        if not paths:
            raise SystemExit(f"No crops in {DATA / split}. Run scripts/cache_team_crops.py.")
        for method in args.methods:
            total: Counter[str] = Counter()
            by_match: defaultdict[str, Counter[str]] = defaultdict(Counter)
            timing_crops: list[NDArray[np.uint8]] = []
            for path in paths:
                with np.load(path, allow_pickle=False) as raw:
                    clip = {key: raw[key] for key in raw.files}
                crops = list(clip["crops"])
                features = describers[method](crops)
                timing_crops += crops[: TIMING_CROPS - len(timing_crops)]
                counts = score_clip(clip, features, options.learn_frames, settings.seed)
                total += counts
                by_match[str(clip["game_id"])] += counts
            report[f"{split}/{method}"] = {
                "clips": len(paths),
                "ms_per_crop": ms_per_crop(describers[method], timing_crops),
                "overall": rates(total),
                "by_match": {game: rates(c) for game, c in sorted(by_match.items())},
            }
            print(split, method, report[f"{split}/{method}"]["overall"], flush=True)
    RESULTS.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"Wrote {RESULTS}")


if __name__ == "__main__":
    main()
