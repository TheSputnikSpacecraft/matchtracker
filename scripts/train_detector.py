"""Fine-tune YOLO on a dataset from prepare_detection.py or prepare_keypoints.py.

    python scripts/train_detector.py --model yolo26n --output runs
    python scripts/train_detector.py --model yolo26n-pose --config configs/keypoints.yaml \
        --data data/keypoints --output runs

Safe to run again after an interruption: it continues from the last finished epoch, or does
nothing if training already completed.
"""

import argparse
import os
from pathlib import Path

import yaml

TRAINING_CONFIG = Path("configs/detector_training.yaml")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="pretrained model, e.g. yolo26n")
    parser.add_argument("--output", type=Path, default=Path("runs"))
    parser.add_argument("--data", type=Path, default=Path("data/detection"))
    parser.add_argument("--config", type=Path, default=TRAINING_CONFIG)
    parser.add_argument("--device", default=None, help="e.g. 0 for the first GPU, or cpu")
    parser.add_argument("--epochs", type=int, help="override the config, for quick trials")
    parser.add_argument("--imgsz", type=int, help="override the config, for quick trials")
    args = parser.parse_args()

    os.environ.setdefault("WANDB_MODE", "disabled")  # never upload to Weights & Biases
    from ultralytics import YOLO, settings

    settings.update({"sync": False})
    run = args.output.resolve() / args.model
    # Ultralytics strips what it needs to resume once training ends, so mark the end ourselves.
    finished = run / "finished"
    last = run / "weights" / "last.pt"
    if finished.exists():
        print(f"{args.model}: already trained")
        return
    if last.exists():
        print(f"{args.model}: resuming from {last}")
        YOLO(str(last)).train(resume=True, device=args.device)
    else:
        options = yaml.safe_load(args.config.read_text(encoding="utf-8"))["train"]
        overrides = {"epochs": args.epochs, "imgsz": args.imgsz}
        options |= {k: v for k, v in overrides.items() if v is not None}
        YOLO(f"{args.model}.pt").train(
            data=str((args.data / "data.yaml").resolve()),
            project=str(run.parent),
            name=run.name,
            exist_ok=True,
            device=args.device,
            **options,
        )
    finished.touch()


if __name__ == "__main__":
    main()
