"""Export the detector to OpenVINO, at full precision and as INT8.

    uv run --extra vision python scripts/export_detector.py --weights weights/football_n.pt

Writes weights/<name>_openvino_model/ (FP32) and weights/<name>_int8_openvino_model/.

INT8 stores weights and activations as 8-bit integers: smaller and usually faster on Intel
hardware, at some cost in accuracy. Choosing each layer's integer range needs example inputs
("calibration"). They are tiles cut the way the demo cuts them, from SoccerTrack's validation
matches only, so the test matches the speed and accuracy table uses stay unseen.
"""

import argparse
import json
import shutil
from pathlib import Path

import cv2
import numpy as np

from matchtracker.config import load_settings
from matchtracker.data.soccertrack import parse_keypoints
from matchtracker.detection.tiles import rows_around, tile_starts
from matchtracker.engine.pipeline import clip_paths

CALIBRATION = Path("data/calibration")


def calibration_tiles(frames_per_match: int, names: dict[int, str]) -> Path:
    """Write demo-style tiles from the validation matches, and a dataset file naming them."""
    settings = load_settings()
    s = settings.detection
    images = CALIBRATION / "images" / "val"
    if images.exists():
        shutil.rmtree(images)
    images.mkdir(parents=True)
    for match in settings.data.soccertrack_validation:
        video_path, keypoints = clip_paths(settings, match)
        raw = json.loads(keypoints.read_text(encoding="utf-8"))
        pixels = [
            p for p, _ in parse_keypoints(raw, settings.pitch.length_m, settings.pitch.width_m)
        ]
        video = cv2.VideoCapture(str(video_path))
        count = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
        height = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
        top, bottom = rows_around([y for _, y in pixels], s.roi_margin, height)
        for t in np.linspace(0, count - 1, frames_per_match).astype(int):
            video.set(cv2.CAP_PROP_POS_FRAMES, int(t))
            ok, image = video.read()
            if not ok:
                continue
            for x in tile_starts(image.shape[1], s.tile_width, s.tile_overlap):
                tile = image[top:bottom, x : x + s.tile_width]
                cv2.imwrite(str(images / f"{match}_{t:05d}_{x:04d}.jpg"), tile)
        video.release()
    data = CALIBRATION / "data.yaml"
    # Calibration only needs pictures; the class names must match the model's.
    data.write_text(
        f"path: {CALIBRATION.resolve().as_posix()}\ntrain: images/val\nval: images/val\n"
        f"names: {json.dumps({str(k): v for k, v in names.items()})}\n",
        encoding="utf-8",
    )
    return data


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--frames", type=int, default=25, help="calibration frames per match")
    args = parser.parse_args()

    from ultralytics import YOLO

    size = load_settings().detection.tile_width
    model = YOLO(str(args.weights))
    fp32 = Path(model.export(format="openvino", imgsz=size, dynamic=True))
    print("FP32:", fp32)

    data = calibration_tiles(args.frames, model.names)
    # Ultralytics names this folder <name>_int8_openvino_model, so FP32 is kept.
    int8 = YOLO(str(args.weights)).export(
        format="openvino", imgsz=size, dynamic=True, quantize=8, data=str(data)
    )
    print("INT8:", int8)


if __name__ == "__main__":
    main()
