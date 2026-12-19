"""Line up SoccerTrack clips with their full-match tracking, and convert the event labels.

    uv run python scripts/align_soccertrack.py --match 117093

Writes data/events/{match}.json: which half and frame offset the clip sits at, how well it
lines up, each clip box's player and team, and the event labels in clip frames.
See matchtracker.data.soccertrack_full for how and why.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from matchtracker.config import load_settings, load_team_eval
from matchtracker.data.soccertrack import parse_boxes, parse_keypoints
from matchtracker.data.soccertrack_full import align, label_shift, read_halves, read_players
from matchtracker.engine.pipeline import clip_paths
from matchtracker.pitch.panorama import PanoramaMapper

OUTPUT = Path("data/events")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--match", nargs="+", required=True)
    args = parser.parse_args()

    settings, options = load_settings(), load_team_eval().align
    length, width = settings.pitch.length_m, settings.pitch.width_m
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for match in args.match:
        root = settings.data.root / "soccertrack"
        video, keypoint_path = clip_paths(settings, match)
        capture = cv2.VideoCapture(str(video))
        size = (
            int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        )
        capture.release()
        pairs = parse_keypoints(
            json.loads(keypoint_path.read_text(encoding="utf-8")), length, width
        )
        mapper = PanoramaMapper.fit([p for p, _ in pairs], [m for _, m in pairs], size)

        with (root / "mot" / f"{match}.txt").open(encoding="utf-8") as rows:
            boxes = parse_boxes(rows)
        samples = list(range(0, max(boxes) + 1, options.sample_every))
        metres, ids = {}, {}
        for t in samples:
            objects = boxes[t]
            feet = [(o.xywh[0] + o.xywh[2] / 2, o.xywh[1] + o.xywh[3]) for o in objects]
            metres[t] = np.asarray(mapper.to_pitch(feet), np.float64)
            ids[t] = np.array([o.track_id for o in objects])

        raw = root / "raw" / match
        players, sides = read_players(raw / f"{match}_tracker_box_metadata.xml")
        halves = read_halves(raw / f"{match}_tracker_box_data.xml")
        found = align(
            metres, ids, halves, length, width, samples, options.coarse_step, options.cap_m
        )

        events_file = next((root / "bas" / match).glob("*_events.json"))
        actions = json.loads(events_file.read_text(encoding="utf-8"))["actions"]
        half_number = "1" if found.period == "FIRST_HALF" else "2"
        clip_frames = max(boxes) + 1
        # Every labelled touch of the clip's half, in the labels' own frame numbering.
        half_events = [
            {
                "label": a["label"],
                "label_frame": int(a["frame"]),
                "team": a["team"],
                "player_id": a.get("player_id"),
            }
            for a in actions
            if a["gameTime"].split(" - ")[0] == half_number
        ]
        # Which numbering the labels use. Where the file's ball was rebuilt from the labels,
        # it sits on the labelled player at the right shift, which fixes it exactly.
        half = halves[found.period]
        column = {pid: i for i, pid in enumerate(half.player_ids)}
        touches = [e for e in half_events if e["player_id"] in column]
        shift, spread = label_shift(
            half,
            np.array([e["label_frame"] for e in touches]),
            np.array([column[e["player_id"]] for e in touches]),
            options.coarse_step // 5 or 1,
        )
        spread_m = spread * length
        verified = spread_m <= options.max_timing_spread_m
        timing = {
            "label_to_clip": shift - found.offset if verified else None,
            "source": "label-derived ball" if verified else "not fixed by the file",
            "median_ball_to_player_m": round(spread_m, 2) if np.isfinite(spread_m) else None,
        }
        player_of = {
            str(box): {
                "player_id": pid,
                "team_side": sides.get(players[pid].team_id) if pid in players else None,
                "goalkeeper": players[pid].goalkeeper if pid in players else None,
            }
            for box, pid in found.identity.items()
        }
        report = {
            "match": match,
            "half": found.period,
            "offset_frames": found.offset,
            "axis_flip": list(found.flip),
            "aligned_median_error_m": round(found.median_error_m, 3),
            "clip_frames": clip_frames,
            "boxes": player_of,
            "timing": timing,
            "half_events": half_events,
        }
        (OUTPUT / f"{match}.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
        print(
            match,
            found.period,
            "offset",
            found.offset,
            "flip",
            found.flip,
            f"median error {found.median_error_m:.2f} m",
            "timing",
            timing,
            flush=True,
        )


if __name__ == "__main__":
    main()
