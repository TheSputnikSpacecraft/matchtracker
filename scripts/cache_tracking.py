"""Detect every frame of SoccerNet clips and measure camera motion, then save the results.

    python scripts/cache_tracking.py --weights football_n.pt --device 0          # on Kaggle
    python scripts/cache_tracking.py --weights weights/football_n.pt --stream --clips 1 --frames 40

Writes one file per clip to data/tracking/{split}/ (see matchtracker.data.tracking_cache):
labels, detections and camera motion, but no pictures. eval/tracking.py then compares
trackers from these files on any computer. A clip already saved is skipped, so a run that
stopped early can continue.
"""

import argparse
import dataclasses
import json
import zipfile
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np
from numpy.typing import NDArray

from matchtracker.config import load_settings, load_tracking_eval
from matchtracker.data.remote import clip_of, download_split, open_split
from matchtracker.data.soccernet import parse_clip
from matchtracker.data.tracking_cache import CachedClip, Truth
from matchtracker.detection.classes import class_map
from matchtracker.detection.detector import Detections
from matchtracker.tracking.tracker import NO_MOTION, CameraMotion

if TYPE_CHECKING:
    from ultralytics import YOLO


def _decode(jpeg: bytes) -> NDArray[np.uint8]:
    image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("could not decode a frame")
    return np.asarray(image, np.uint8)


def cache_clip(
    archive: zipfile.ZipFile,
    name: str,
    model: "YOLO",
    max_frames: int | None,
    device: str | None,
) -> CachedClip:
    settings, options = load_settings(), load_tracking_eval()
    mapping = class_map(model.names)
    clip = parse_clip(json.loads(archive.read(f"{name}/Labels-GameState.json")))
    clip = dataclasses.replace(clip, frames=clip.frames[:max_frames])
    motion = {s: np.repeat(NO_MOTION[None], len(clip.frames), 0) for s in options.strides}
    cameras = {s: CameraMotion() for s in options.strides}
    found: list[Detections] = []
    for start in range(0, len(clip.frames), options.batch):
        batch = clip.frames[start : start + options.batch]
        images = [_decode(archive.read(f"{name}/img1/{f.file_name}")) for f in batch]
        results = model.predict(
            images,
            imgsz=options.image_size,
            conf=settings.detection.confidence,
            classes=list(mapping),
            agnostic_nms=True,  # one class per object, as in the live pipeline
            device=device,
            verbose=False,
        )
        for t, (image, result) in enumerate(zip(images, results, strict=True), start):
            boxes = result.boxes.cpu().numpy()
            classes = [mapping[int(c)] for c in boxes.cls]
            found.append(
                Detections(
                    np.asarray(boxes.xyxy, np.float64),
                    np.asarray(boxes.conf, np.float64),
                    np.array(classes, np.float64),
                )
            )
            for stride, camera in cameras.items():
                if t % stride == 0:  # each stride sees only the frames it processes
                    motion[stride][t] = camera(image)
    first = clip.frames[0]
    return CachedClip(
        name=clip.name,
        game_id=clip.game_id,
        frames=len(clip.frames),
        height=first.height,
        width=first.width,
        truth=Truth.from_clip(clip),
        detections=Detections(
            np.concatenate([d.xyxy for d in found]).reshape(-1, 4),
            np.concatenate([d.scores for d in found]),
            np.concatenate([d.classes for d in found]),
        ),
        detection_frame=np.repeat(
            np.arange(len(found), dtype=np.int32), [len(d.scores) for d in found]
        ),
        motion=motion,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--splits", nargs="+", default=["valid", "test"])
    parser.add_argument("--output", type=Path, default=Path("data/tracking"))
    parser.add_argument("--download", type=Path, help="where zips go (default: OUTPUT/download)")
    parser.add_argument("--device", help="e.g. 0 for the first GPU (default: Ultralytics picks)")
    parser.add_argument("--stream", action="store_true", help="fetch only what is needed (slow)")
    parser.add_argument("--clips", type=int, help="only the first N clips of each split")
    parser.add_argument("--frames", type=int, help="only the first N frames of each clip")
    args = parser.parse_args()

    from ultralytics import YOLO

    model = YOLO(str(args.weights))
    repo = load_settings().data.soccernet_repo
    for split in args.splits:
        folder = args.output / split
        folder.mkdir(parents=True, exist_ok=True)
        source = (
            open_split(repo, split)
            if args.stream
            else download_split(repo, split, args.download or args.output / "download")
        )
        with source as archive:
            names = sorted({c for m in archive.namelist() if (c := clip_of(m))})[: args.clips]
            for name in names:
                path = folder / f"{name}.npz"
                if path.exists():
                    print(f"{split} {name}: already saved", flush=True)
                    continue
                cached = cache_clip(archive, name, model, args.frames, args.device)
                partial = path.with_suffix(".partial")
                cached.save(partial)
                partial.replace(path)  # renamed only when complete
                print(f"{split} {name}: {cached.frames} frames", flush=True)


if __name__ == "__main__":
    main()
