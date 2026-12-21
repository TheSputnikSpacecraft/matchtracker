"""Print the README's result tables from eval/results/*.json, so no number is copied by hand.

    uv run python scripts/results_tables.py > tables.md

Sections whose result file is missing are skipped.
"""

import json
from pathlib import Path
from typing import Any

RESULTS = Path("eval/results")


def load(name: str) -> dict[str, Any] | None:
    path = RESULTS / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def table(header: list[str], rows: list[list[Any]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in rows]
    return "\n".join(lines)


def panorama_tracking() -> str | None:
    r = load("panorama_tracking.json")
    if r is None:
        return None
    names = {
        "bytetrack_default": "ByteTrack, previous defaults",
        "botsort_default": "BoT-SORT, previous defaults",
        "bytetrack_soccernet_tuned": "ByteTrack, tuned on SoccerNet",
        "botsort_soccernet_tuned": "BoT-SORT, tuned on SoccerNet",
    }
    rows = []
    for key, name in names.items():
        v, t = r["validation"][key]["overall"], r["test"][key]["overall"]
        chosen = " (chosen)" if key == r["chosen"] else ""
        rows.append([name + chosen, v["hota"], t["hota"], t["mota"], t["idf1"], t["id_switches"]])
    per_match = ", ".join(
        f"{m}: {s['hota']}" for m, s in r["test"][r["chosen"]]["by_match"].items()
    )
    return (
        table(
            [
                "Tracker",
                "Validation HOTA",
                "Test HOTA",
                "Test MOTA",
                "Test IDF1",
                "Test ID switches",
            ],
            rows,
        )
        + f"\n\nChosen tracker's test HOTA per match: {per_match}."
    )


def ball() -> str | None:
    r = load("ball.json")
    if r is None:
        return None
    names = {
        "best_per_frame": "Most confident candidate (baseline)",
        "track": "Track",
        "track_and_fill": "Track and fill gaps",
    }
    rows = []
    for key, name in names.items():
        o = r["runs"][f"{key}/stride_2"]["overall"]
        rows.append([name, o["precision"], o["recall"], o["f1"]])
    return table(["Method (1 frame in 2)", "Precision", "Recall", "F1"], rows)


def teams() -> str | None:
    r = load("teams.json")
    if r is None:
        return None
    rows = []
    for method, name in (("colour", "Shirt colour (baseline)"), ("embedding", "SigLIP embeddings")):
        v, t = r.get(f"valid/{method}"), r.get(f"test/{method}")
        if v is None or t is None:
            continue
        rows.append(
            [
                name,
                v["overall"]["player_accuracy"],
                t["overall"]["player_accuracy"],
                t["overall"]["per_player_vote_accuracy"],
                t["overall"]["goalkeeper_accuracy"],
                f"{t['ms_per_crop']} ms",
            ]
        )
    return table(
        [
            "Method",
            "Valid players",
            "Test players",
            "Test, vote per player",
            "Test goalkeepers",
            "Time per crop",
        ],
        rows,
    )


def events() -> str | None:
    r = load("events.json")
    if r is None:
        return None
    names = {
        "nearest_player": "Nearest player (baseline)",
        "rules": "Possession rules",
        "rules_labelled_players": "Possession rules on labelled players",
    }
    rows = []
    for key, name in names.items():
        for split in ("validation", "test"):
            o = r[split][key]["overall"]
            rows.append(
                [
                    name,
                    split,
                    o["pass"]["precision"],
                    o["pass"]["recall"],
                    o["pass"]["f1"],
                    o["interception"]["precision"],
                    o["interception"]["recall"],
                    o["interception"]["f1"],
                ]
            )
    header = ["Method", "Matches", "Pass P", "Pass R", "Pass F1", "Int. P", "Int. R", "Int. F1"]
    checks = r["checks"]
    team_rows = [
        [
            m,
            "validation" if m in r["validation_matches"] else "test",
            c["team_accuracy"]["accuracy"],
            c["labelled_events"]["pass"],
            c["labelled_events"]["interception"],
            c["label_clock"]["source"],
        ]
        for m, c in checks.items()
    ]
    return (
        table(header, rows)
        + "\n\n"
        + table(
            [
                "Match",
                "Split",
                "Team accuracy",
                "Labelled passes",
                "Labelled interceptions",
                "Label clock from",
            ],
            team_rows,
        )
    )


def speed() -> str | None:
    r = load("speed_matrix.json")
    if r is None:
        return None
    throughput, live = [], []
    for c in r["configs"].values():
        m = c["median"]
        runtime = "PyTorch" if Path(c["weights"]).suffix == ".pt" else "OpenVINO"
        precision = "INT8" if "int8" in c["weights"] else "FP32"
        device = {"cpu": "CPU", "xpu": "GPU"}.get(c["device"], c["device"])
        engine = "pipelined" if c["pipelined"] else "serial"
        row = [f"{runtime} {precision}", device, engine, m["processed_fps"]]
        if c["live"]:
            live.append(
                row
                + [
                    f"{m['latency_p50_ms']} ms",
                    f"{m['latency_p95_ms']} ms",
                    f"{m['dropped_share']:.0%}",
                ]
            )
        else:
            throughput.append(row + [f"{m['detect_p50_ms']} ms"])
    head = ["Detector", "Device", "Engine", "Frames per second"]
    return (
        table(head + ["Median detection"], throughput)
        + "\n\nLive, at the video's pace:\n\n"
        + table(head + ["Median latency", "95th pct latency", "Frames dropped"], live)
    )


def main() -> None:
    for title, make in (
        ("Tracking on the SoccerTrack panorama", panorama_tracking),
        ("Ball on SoccerNet test", ball),
        ("Teams on SoccerNet", teams),
        ("Passes and interceptions on SoccerTrack", events),
        ("Speed", speed),
    ):
        section = make()
        if section is not None:
            print(f"### {title}\n\n{section}\n")


if __name__ == "__main__":
    main()
