"""Build the detection dataset from SoccerNet.

    python scripts/prepare_detection.py                          # everything (30 GB download)
    python scripts/prepare_detection.py --stream --clips 1 --data data/trial   # quick trial

Neighbouring video frames are nearly identical, so we keep only some of them. SoccerNet's
own split is kept: no match appears in two splits (see eval/results/data_report.json).
"""

import argparse
import json
import zipfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import yaml
from huggingface_hub import hf_hub_download

from matchtracker.config import load_settings
from matchtracker.data.remote import clip_of, open_split
from matchtracker.data.soccernet import parse_clip
from matchtracker.data.yolo_format import coco_ground_truth, image_name, yolo_label
from matchtracker.detection.classes import CLASS_NAMES

TRAINING_CONFIG = Path("configs/detector_training.yaml")


@contextmanager
def _open_downloaded(repo: str, split: str, folder: Path) -> Iterator[zipfile.ZipFile]:
    """Download a split's zip, then delete it so only one is ever on disk."""
    path = Path(hf_hub_download(repo, f"{split}.zip", repo_type="dataset", local_dir=folder))
    try:
        with zipfile.ZipFile(path) as archive:
            yield archive
    finally:
        path.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stream", action="store_true", help="fetch only what is needed (slow)")
    parser.add_argument("--clips", type=int, help="use only the first N clips of each split")
    parser.add_argument("--data", type=Path, default=Path("data/detection"))
    args = parser.parse_args()

    settings = load_settings()
    config = yaml.safe_load(TRAINING_CONFIG.read_text(encoding="utf-8"))
    repo = settings.data.soccernet_repo
    root = args.data.resolve()

    for split, every in config["keep_one_frame_in"].items():
        truth_path = root / f"truth_{split}.json"
        if truth_path.exists():
            print(f"{split}: already prepared")
            continue
        images, labels = root / "images" / split, root / "labels" / split
        images.mkdir(parents=True, exist_ok=True)
        labels.mkdir(parents=True, exist_ok=True)
        source = (
            open_split(repo, split)
            if args.stream
            else _open_downloaded(repo, split, root / "download")
        )
        samples = []
        with source as archive:
            names = sorted({c for m in archive.namelist() if (c := clip_of(m))})[: args.clips]
            for name in names:
                raw = json.loads(archive.read(f"{name}/Labels-GameState.json"))
                clip = parse_clip(raw)
                for frame in clip.frames[::every]:
                    file_name = image_name(clip, frame)
                    (images / file_name).write_bytes(archive.read(f"{name}/img1/{frame.file_name}"))
                    (labels / file_name).with_suffix(".txt").write_text(yolo_label(frame))
                    samples.append((clip, frame))
        # Written last, so its existence means the split is complete.
        truth_path.write_text(json.dumps(coco_ground_truth(samples)), encoding="utf-8")
        print(f"{split}: {len(samples)} images from {len(names)} clips", flush=True)

    dataset = {
        "path": root.as_posix(),
        "train": "images/train",
        "val": "images/valid",
        "test": "images/test",
        "names": dict(enumerate(CLASS_NAMES)),
    }
    (root / "data.yaml").write_text(yaml.safe_dump(dataset, sort_keys=False), encoding="utf-8")


if __name__ == "__main__":
    main()
