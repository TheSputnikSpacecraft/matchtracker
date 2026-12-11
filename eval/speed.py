"""Per-stage speed of the pipeline on this computer.

    uv run --extra vision python eval/speed.py --match 117093

The first frames are skipped: they include one-off model start-up work.
"""

import argparse
import json
import platform
from itertools import islice
from pathlib import Path

import numpy as np

from matchtracker.config import load_settings
from matchtracker.engine.pipeline import run_clip


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--match", default="117093")
    parser.add_argument("--frames", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=5)
    args = parser.parse_args()

    settings = load_settings()
    measured = islice(run_clip(settings, args.match), args.warmup, args.warmup + args.frames)
    times = [update.message.times_ms.model_dump() for update in measured]
    stages = {
        stage: {
            "p50_ms": round(float(np.percentile([t[stage] for t in times], 50)), 1),
            "p95_ms": round(float(np.percentile([t[stage] for t in times], 95)), 1),
        }
        for stage in times[0]
    }
    report = {
        "processor": platform.processor(),
        "match": args.match,
        "frames_measured": len(times),
        "frame_stride": settings.pipeline.frame_stride,
        "processed_fps": round(1000 / float(np.mean([t["total"] for t in times])), 2),
        "stages": stages,
    }
    output = Path("eval/results/speed.json")
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
