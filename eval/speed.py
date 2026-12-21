"""Per-stage speed of the pipeline on this computer.

    uv run --extra vision python eval/speed.py --weights weights/football_n.pt

The first frames are skipped: they include one-off model start-up work.

By default live mode is off, so no frame is dropped and every configuration does the same work:
this measures throughput. Latency is not reported then, because frames read ahead wait in a
queue, and the wait would be counted. With --live, the video plays at its own pace, stale
frames are dropped, and latency (frame read to message ready) is what a viewer would get.
"""

import argparse
import json
import platform
from itertools import islice
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil

from matchtracker.config import load_settings, offline
from matchtracker.engine.pipeline import run_clip


def plugged_in() -> bool:
    """On battery, Windows slows the processor down, so timings would not compare. A computer
    without a battery counts as plugged in."""
    battery = psutil.sensors_battery()
    return battery is None or bool(battery.power_plugged)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--match", default="117093")
    parser.add_argument("--frames", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--weights", type=Path, help="detector to time (default: the config's)")
    parser.add_argument("--device", choices=["cpu", "xpu", "npu"], help="default: the config's")
    parser.add_argument("--reader", choices=["inline", "process"], help="default: the config's")
    parser.add_argument("--no-ahead", action="store_true", help="detect on the main thread")
    parser.add_argument("--live", action="store_true", help="play at the video's pace")
    parser.add_argument("--output", type=Path, help="default: eval/results/speed_<weights>.json")
    args = parser.parse_args()

    settings = load_settings()
    if not args.live:
        settings = offline(settings)
    elif (args.reader or settings.pipeline.reader) != "process":
        parser.error("--live needs the process reader: only it keeps the video's pace")
    detection = settings.detection.model_copy(
        update={"weights": args.weights or settings.detection.weights}
        | ({"device": args.device} if args.device else {})
    )
    pipeline = settings.pipeline.model_copy(
        update={"detect_ahead": settings.pipeline.detect_ahead and not args.no_ahead}
        | ({"reader": args.reader} if args.reader else {})
        | {"live": args.live}
    )
    settings = settings.model_copy(update={"detection": detection, "pipeline": pipeline})
    power_at_start = plugged_in()
    measured, finished = [], []
    for update in islice(run_clip(settings, args.match), args.warmup + args.frames):
        measured.append(update.message)
        finished.append(perf_counter())
    measured, finished = measured[args.warmup :], finished[args.warmup :]
    times = [m.times_ms.model_dump() for m in measured]

    def spread(values: list[float]) -> dict[str, float]:
        return {
            "p50_ms": round(float(np.percentile(values, 50)), 1),
            "p95_ms": round(float(np.percentile(values, 95)), 1),
        }

    report = {
        "processor": platform.processor(),
        "plugged_in": power_at_start and plugged_in(),  # for the whole run
        "weights": settings.detection.weights.as_posix(),
        "device": settings.detection.device,
        "reader": settings.pipeline.reader,
        "detect_ahead": settings.pipeline.detect_ahead,
        "live": args.live,
        "match": args.match,
        "frames_measured": len(times),
        "frame_stride": settings.pipeline.frame_stride,
        # Wall-clock time between finished frames: with stages overlapping, adding up stage
        # times would understate the speed.
        "processed_fps": round((len(finished) - 1) / (finished[-1] - finished[0]), 2),
        "latency": spread([m.latency_ms for m in measured]) if args.live else None,
        # Share of the frames offered in the measured stretch that were never processed.
        "dropped_share": round(
            (measured[-1].dropped_frames - measured[0].dropped_frames)
            / max(1, measured[-1].dropped_frames - measured[0].dropped_frames + len(measured) - 1),
            4,
        ),
        "stages": {stage: spread([t[stage] for t in times]) for stage in times[0]},
    }
    output = args.output or Path(f"eval/results/speed_{settings.detection.weights.stem}.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
