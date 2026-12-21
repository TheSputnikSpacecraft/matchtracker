"""Make the public replay: the demo's output for one match, playable without a server.

    uv run python eval/events.py --record          # records data/replays/<match>.jsonl
    uv run python scripts/build_replay.py --match 117093
    cd frontend; npm run build:replay               # a static site in frontend/dist

Writes frontend/public/replay/<match>.json (the frame messages) and <match>.mp4 (the clip at
the processed frame rate, with our boxes drawn on). The video is H.264, which every browser
plays, at a fixed bitrate so the file stays small enough for free static hosts. ffmpeg comes from
the imageio-ffmpeg package: uv sync --extra vision --extra replay. Possession and
passes are worked out again here with the current rules (configs/default.yaml), so tuning them
does not need a new recording.

The video is SoccerTrack v2 (CC BY 4.0): the site credits it.
"""

import argparse
import json
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np

from matchtracker.config import load_settings
from matchtracker.engine.frames import read_frames, video_shape
from matchtracker.engine.messages import FrameMessage, HelloMessage
from matchtracker.engine.pipeline import clip_paths
from matchtracker.events.possession import PossessionTracker

REPLAYS = Path("data/replays")
OUTPUT = Path("frontend/public/replay")
# BGR, matching the site's team colours (frontend/src/styles.css).
COLOURS = {0: (255, 169, 90), 1: (216, 208, 255), None: (165, 168, 154)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--match", default="117093")
    parser.add_argument("--width", type=int, default=1280, help="video width in pixels")
    parser.add_argument("--bitrate", default="800k", help="video bitrate, as ffmpeg takes it")
    args = parser.parse_args()

    settings = load_settings()
    rows = [json.loads(line) for line in (REPLAYS / f"{args.match}.jsonl").open(encoding="utf-8")]
    _, _, fps, _ = video_shape(clip_paths(settings, args.match)[0])
    possession = PossessionTracker(settings.events, fps)
    messages = []
    for row in rows:
        message = FrameMessage.model_validate(row["message"])
        events = possession.update(message)
        messages.append(
            message.model_copy(update={"events": events, "possession": possession.team})
        )

    OUTPUT.mkdir(parents=True, exist_ok=True)
    hello = HelloMessage(
        pitch_length_m=settings.pitch.length_m, pitch_width_m=settings.pitch.width_m
    )
    replay = {
        "match": args.match,
        "hello": hello.model_dump(),
        "frames": [
            m.model_dump(exclude={"times_ms", "latency_ms", "dropped_frames"}) for m in messages
        ],
    }
    path = OUTPUT / f"{args.match}.json"
    path.write_text(json.dumps(replay, separators=(",", ":")), encoding="utf-8")
    print(f"Wrote {path} ({path.stat().st_size / 1e6:.1f} MB, {len(messages)} frames)")

    stride = settings.pipeline.frame_stride
    by_frame = {m.frame: (m, row["boxes"]) for m, row in zip(messages, rows, strict=True)}
    video_path = OUTPUT / f"{args.match}.mp4"
    writer = None
    for frame in read_frames(clip_paths(settings, args.match)[0], stride):
        scale = args.width / frame.image.shape[1]
        # H.264 in yuv420p needs even sides.
        size = (args.width // 2 * 2, round(frame.image.shape[0] * scale) // 2 * 2)
        small = cv2.resize(frame.image, size, interpolation=cv2.INTER_AREA)
        if writer is None:
            writer = imageio_ffmpeg.write_frames(
                str(video_path),
                size,
                fps=fps / stride,
                codec="libx264",
                bitrate=args.bitrate,
                pix_fmt_in="bgr24",
                pix_fmt_out="yuv420p",
                macro_block_size=2,
                output_params=["-movflags", "+faststart"],  # can start playing before it loads
            )
            writer.send(None)  # start ffmpeg
        if frame.index in by_frame:
            message, boxes = by_frame[frame.index]
            team = {p.id: p.team for p in message.people}
            for track_id, xyxy in boxes.items():
                x1, y1, x2, y2 = (round(v * scale) for v in xyxy)
                cv2.rectangle(small, (x1, y1), (x2, y2), COLOURS[team.get(int(track_id))], 1)
        writer.send(np.ascontiguousarray(small).tobytes())
    if writer is not None:
        writer.close()
    print(f"Wrote {video_path} ({video_path.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
