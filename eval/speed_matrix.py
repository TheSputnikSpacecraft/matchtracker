"""Compare the engine's configurations on speed, fairly (M6).

    uv run --extra vision python eval/speed_matrix.py

Runs eval/speed.py for every configuration in configs/speed_eval.yaml, as a fresh process each
time, in interleaved rounds: round 1 runs every configuration, then round 2, and so on. A laptop
slows down as it heats up, so running one configuration's repeats back to back would favour
whichever came first. The report keeps every run and the median over rounds.

Writes eval/results/speed_matrix.json. Plug the laptop in and close other programs first.
"""

import argparse
import json
import platform
import subprocess
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path
from statistics import median
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict

CONFIG = Path("configs/speed_eval.yaml")
OUTPUT = Path("eval/results/speed_matrix.json")


class Run(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str
    weights: Path
    device: str
    pipelined: bool
    live: bool = False


class Matrix(BaseModel):
    model_config = ConfigDict(extra="forbid")
    rounds: int
    match: str
    frames: int
    warmup: int
    configs: list[Run]


def command(matrix: Matrix, run: Run, output: Path) -> list[str]:
    args = [sys.executable, "eval/speed.py", "--match", matrix.match]
    args += ["--frames", str(matrix.frames), "--warmup", str(matrix.warmup)]
    args += ["--weights", run.weights.as_posix(), "--device", run.device, "--output", str(output)]
    args += ["--reader", "process" if run.pipelined or run.live else "inline"]
    if not run.pipelined:
        args.append("--no-ahead")
    if run.live:
        args.append("--live")
    return args


def summary(reports: list[dict[str, Any]]) -> dict[str, Any]:
    """Medians over rounds of the figures the README shows."""

    def mid(get: Callable[[dict[str, Any]], float]) -> float:
        return round(median(get(r) for r in reports), 2)

    out: dict[str, Any] = {
        "processed_fps": mid(lambda r: r["processed_fps"]),
        "detect_p50_ms": mid(lambda r: r["stages"]["detect"]["p50_ms"]),
        "dropped_share": mid(lambda r: r["dropped_share"]),
    }
    if reports[0]["latency"] is not None:
        out["latency_p50_ms"] = mid(lambda r: r["latency"]["p50_ms"])
        out["latency_p95_ms"] = mid(lambda r: r["latency"]["p95_ms"])
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    matrix = Matrix.model_validate(yaml.safe_load(args.config.read_text(encoding="utf-8")))

    runs: dict[str, list[dict[str, Any]]] = {run.name: [] for run in matrix.configs}
    with tempfile.TemporaryDirectory() as scratch:
        for round_ in range(1, matrix.rounds + 1):
            for run in matrix.configs:
                output = Path(scratch) / f"{run.name}_{round_}.json"
                print(f"round {round_}: {run.name}", flush=True)
                subprocess.run(command(matrix, run, output), check=True, capture_output=True)
                result = json.loads(output.read_text(encoding="utf-8"))
                if not result["plugged_in"]:
                    sys.exit(
                        f"{run.name} ran on battery, which slows the processor: plug in "
                        "and start again"
                    )
                runs[run.name].append(result)

    configs = {
        run.name: run.model_dump(mode="json") | {"median": summary(runs[run.name])}
        for run in matrix.configs
    }
    report = {
        "processor": platform.processor(),
        "match": matrix.match,
        "frames_per_run": matrix.frames,
        "rounds": matrix.rounds,
        "configs": configs,
        "runs": runs,
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    for name, config in configs.items():
        print(name, config["median"])


if __name__ == "__main__":
    main()
