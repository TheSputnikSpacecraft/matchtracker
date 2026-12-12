"""Score detectors on SoccerNet's test split.

    python eval/detection.py pretrained=yolo26n.pt@1280 tuned=runs/yolo26n/weights/best.pt@1280

Each argument is NAME=WEIGHTS@IMAGE_SIZE. The pretrained model cannot tell players from
referees, so "people" scores all roles together: the one fair comparison between the two.
"""

import argparse
import json
from pathlib import Path
from typing import Any

from matchtracker.detection.classes import BALL, CLASS_NAMES, GOALKEEPER, PLAYER, REFEREE, class_map
from matchtracker.evaluation.detection import average_precision

PEOPLE = (PLAYER, GOALKEEPER, REFEREE)
MIN_CONFIDENCE = 0.001  # AP needs weak detections too, to trace the whole curve
OUTPUT = Path("eval/results/detection.json")


def predict(
    weights: str, imgsz: int, truth: dict[str, Any], folder: Path, device: str | None
) -> tuple[list[dict[str, Any]], set[int]]:
    """Run a model over the test images. Also returns which of our classes it knows."""
    from ultralytics import YOLO

    model = YOLO(weights)
    mapping = class_map(model.names)
    found: list[dict[str, Any]] = []
    for image in truth["images"]:
        result = model.predict(
            str(folder / image["file_name"]),
            imgsz=imgsz,
            conf=MIN_CONFIDENCE,
            classes=list(mapping),
            agnostic_nms=True,  # one class per object, as in the live pipeline
            device=device,
            verbose=False,
        )[0].boxes.cpu()
        for (x1, y1, x2, y2), score, cls in zip(
            result.xyxy.tolist(), result.conf.tolist(), result.cls.tolist(), strict=True
        ):
            found.append(
                {
                    "image_id": image["id"],
                    "category_id": mapping[int(cls)],
                    "bbox": [x1, y1, x2 - x1, y2 - y1],
                    "score": score,
                }
            )
    return found, set(mapping.values())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="+", metavar="NAME=WEIGHTS@SIZE")
    parser.add_argument("--data", type=Path, default=Path("data/detection"))
    parser.add_argument("--device", default=None)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()

    root = args.data
    truth = json.loads((root / "truth_test.json").read_text(encoding="utf-8"))
    games: dict[str, list[int]] = {}
    for image in truth["images"]:
        games.setdefault(image["game_id"], []).append(image["id"])

    report: dict[str, Any] = {
        "dataset": "SoccerNet SN-GSR-2025 test",
        "images": len(truth["images"]),
        "matches": len(games),
        "models": {},
    }
    for spec in args.models:
        name, _, rest = spec.partition("=")
        weights, _, size = rest.rpartition("@")
        if not (name and weights and size.isdigit()):
            parser.error(f"expected NAME=WEIGHTS@SIZE, got {spec!r}")
        found, known = predict(weights, int(size), truth, root / "images" / "test", args.device)
        groups = {"people": PEOPLE, "ball": (BALL,)}
        if known == set(range(len(CLASS_NAMES))):
            groups |= {CLASS_NAMES[c]: (c,) for c in PEOPLE}
        report["models"][name] = {
            "image_size": int(size),
            **{g: average_precision(truth, found, classes) for g, classes in groups.items()},
            "by_match": {
                game: {
                    g: average_precision(truth, found, groups[g], ids) for g in ("people", "ball")
                }
                for game, ids in sorted(games.items())
            },
        }
        summary = {g: report["models"][name][g]["ap50"] for g in groups}
        print(name, "AP50:", summary, flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
