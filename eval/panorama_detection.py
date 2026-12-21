"""How many labelled players does a detector find in the SoccerTrack panorama?

    python eval/panorama_detection.py pretrained=weights/yolo26n.pt
    python eval/panorama_detection.py --match 128057 --output eval/results/export_accuracy.json \
        pytorch=weights/football_n.pt int8=weights/football_n_int8_openvino_model

The detector trains on SoccerNet's TV-style footage, but the demo runs on a panorama. This
checks it still works there. Only players are labelled, so false alarms cannot be scored.
"""

import argparse
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray
from scipy.optimize import linear_sum_assignment

from matchtracker.config import load_settings
from matchtracker.data.soccertrack import parse_boxes, parse_keypoints
from matchtracker.detection.detector import TiledDetector
from matchtracker.detection.tiles import rows_around
from matchtracker.engine.pipeline import clip_paths

OUTPUT = Path("eval/results/panorama_detection.json")
MIN_IOU = 0.5


def iou(a: NDArray[np.float64], b: NDArray[np.float64]) -> NDArray[np.float64]:
    """Overlap of every box in ``a`` with every box in ``b`` (left, top, right, bottom)."""
    size = np.minimum(a[:, None, 2:], b[None, :, 2:]) - np.maximum(a[:, None, :2], b[None, :, :2])
    shared = np.clip(size, 0, None).prod(axis=2)
    area_a = (a[:, 2:] - a[:, :2]).prod(axis=1)
    area_b = (b[:, 2:] - b[:, :2]).prod(axis=1)
    return np.asarray(shared / (area_a[:, None] + area_b[None] - shared))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="+", metavar="NAME=WEIGHTS")
    parser.add_argument("--match", default="117093")
    parser.add_argument("--every", type=int, default=100, help="use 1 frame in N")
    parser.add_argument("--device", choices=["cpu", "xpu", "npu"], default=None)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()

    settings = load_settings()
    video_path, keypoint_path = clip_paths(settings, args.match)
    raw = json.loads(keypoint_path.read_text(encoding="utf-8"))
    pitch_ys = [
        pixel[1]
        for pixel, _ in parse_keypoints(raw, settings.pitch.length_m, settings.pitch.width_m)
    ]
    label_path = settings.data.root / "soccertrack" / "mot" / f"{args.match}.txt"
    with label_path.open(encoding="utf-8") as rows:
        labels = parse_boxes(rows)
    threshold = settings.tracking.new_track_threshold  # what it takes to appear on the map

    report: dict[str, Any] = {
        "match": args.match,
        "min_iou": MIN_IOU,
        "min_confidence": threshold,
        "models": {},
    }
    for spec in args.models:
        name, _, weights = spec.partition("=")
        update: dict[str, Any] = {"weights": Path(weights)}
        if args.device:
            update["device"] = args.device
        options = settings.detection.model_copy(update=update)
        detector = TiledDetector(options)
        matched = total = frames = balls = 0
        video = cv2.VideoCapture(str(video_path))
        for index in range(0, max(labels) + 1, args.every):
            video.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, image = video.read()
            if not ok:
                break
            pitch_rows = rows_around(pitch_ys, settings.detection.roi_margin, image.shape[0])
            found = detector(np.asarray(image, np.uint8), pitch_rows)
            people = found.people().xyxy[found.people().scores >= threshold]
            balls += int((found.balls().scores >= threshold).sum())
            truth = np.array([o.xywh for o in labels[index]])
            truth[:, 2:] += truth[:, :2]
            overlaps = iou(truth, people)
            rows_, cols = linear_sum_assignment(-overlaps)  # best one-to-one pairing
            matched += int((overlaps[rows_, cols] >= MIN_IOU).sum())
            total += len(truth)
            frames += 1
        video.release()
        report["models"][name] = {
            "device": options.device,
            "frames": frames,
            "players_found": matched,
            "players_labelled": total,
            "recall": round(matched / total, 4),
            "ball_detections_per_frame": round(balls / frames, 2),
        }
        print(name, report["models"][name], flush=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
