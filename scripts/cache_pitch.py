"""Run the pitch keypoint model over every frame, and save what eval/pitch_tv.py needs (M4).

    python scripts/cache_pitch.py --weights pitch_n.pt --device 0              # on Kaggle
    python scripts/cache_pitch.py --weights pitch_n.pt --stream --clips 1 --frames 30

Per clip, saved to data/pitch/{split}/: the model's keypoints, each frame's homography
fitted to its labels (the reference), the labelled people's feet and positions, and a small
colour histogram per frame for finding camera cuts. No pictures are saved.
"""

import argparse
import dataclasses
import json
import zipfile
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from matchtracker.config import load_keypoints, load_settings
from matchtracker.data.remote import clip_of, decode_jpeg, download_split, open_split
from matchtracker.data.soccernet import parse_clip
from matchtracker.pitch.calibrate import calibrate
from matchtracker.pitch.cuts import colour_histogram
from matchtracker.pitch.geometry import landmarks, marks

if TYPE_CHECKING:
    from ultralytics import YOLO

BATCH = 16


def cache_clip(
    archive: zipfile.ZipFile, name: str, model: "YOLO", max_frames: int | None, device: str | None
) -> dict[str, NDArray[np.generic]]:
    settings, options = load_settings(), load_keypoints()
    length, width = settings.pitch.length_m, settings.pitch.width_m
    count = len(landmarks(length, width))
    pitch_marks = marks(length, width)
    clip = parse_clip(json.loads(archive.read(f"{name}/Labels-GameState.json")))
    clip = dataclasses.replace(clip, frames=clip.frames[:max_frames])
    frames = len(clip.frames)

    keypoints = np.zeros((frames, count, 3), np.float32)
    truth_h = np.full((frames, 3, 3), np.nan)
    line_error = np.full(frames, np.nan, np.float32)
    histograms = []
    people: list[tuple[float, ...]] = []
    previous = None
    for start in range(0, frames, BATCH):
        batch = clip.frames[start : start + BATCH]
        images = [decode_jpeg(archive.read(f"{name}/img1/{f.file_name}")) for f in batch]
        results = model.predict(images, imgsz=options.train["imgsz"], device=device, verbose=False)
        for t, (frame, image, result) in enumerate(zip(batch, images, results, strict=True), start):
            histograms.append(colour_histogram(image))
            found = result.keypoints
            if found is not None and len(found.data):
                best = int(np.argmax(result.boxes.conf.cpu().numpy()))
                keypoints[t] = found.data[best].cpu().numpy()
            labels = options.labels
            fit = calibrate(
                frame, pitch_marks, labels.person_weight, labels.robust_scale_m, previous
            )
            if fit is not None and fit.line_points >= labels.min_line_points:
                truth_h[t], line_error[t] = fit.homography, fit.line_error_m
                previous = fit.homography
            for o in frame.objects:
                if o.pitch_xy is not None and o.cls != "ball":
                    x, y, w, h = o.xywh
                    people.append((t, x + w / 2, y + h, *o.pitch_xy))
    table = np.array(people, np.float64).reshape(-1, 5)
    return {
        "name": np.array(clip.name),
        "game_id": np.array(clip.game_id),
        "keypoints": keypoints,
        "truth_h": truth_h,
        "line_error": line_error,
        "histogram": np.array(histograms, np.float32),
        "people_frame": table[:, 0].astype(np.int32),
        "people_feet": table[:, 1:3].astype(np.float32),
        "people_pitch": table[:, 3:5].astype(np.float32),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--splits", nargs="+", default=["valid", "test"])
    parser.add_argument("--output", type=Path, default=Path("data/pitch"))
    parser.add_argument("--download", type=Path, help="where zips go (default: OUTPUT/download)")
    parser.add_argument("--device")
    parser.add_argument("--stream", action="store_true", help="fetch only what is needed (slow)")
    parser.add_argument("--clips", type=int)
    parser.add_argument("--frames", type=int)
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
                    continue
                arrays = cache_clip(archive, name, model, args.frames, args.device)
                partial = path.with_suffix(".partial")
                with partial.open("wb") as file:
                    np.savez_compressed(file, **arrays)  # type: ignore[arg-type]
                partial.replace(path)
                print(f"{split} {name}: saved", flush=True)


if __name__ == "__main__":
    main()
