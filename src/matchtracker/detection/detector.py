"""Pretrained YOLO on tiles. M2 replaces the weights with our fine-tuned ones."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from matchtracker.config import DetectionSettings
from matchtracker.detection.tiles import Array, merge_tiles, tile_starts

# COCO, the dataset the pretrained model learned from, has no player or referee classes.
PERSON, BALL = 0, 32


@dataclass(frozen=True)
class Detections:
    xyxy: Array  # N x 4 pixels: left, top, right, bottom
    scores: Array
    classes: Array

    def of_class(self, cls: int) -> "Detections":
        mask = self.classes == cls
        return Detections(self.xyxy[mask], self.scores[mask], self.classes[mask])


class TiledDetector:
    def __init__(self, settings: DetectionSettings) -> None:
        # Imported here so tests and the API load without PyTorch installed.
        from ultralytics import YOLO
        from ultralytics import settings as ultralytics_settings

        ultralytics_settings.update({"sync": False})  # turn off usage analytics
        settings.weights.parent.mkdir(parents=True, exist_ok=True)
        self._model = YOLO(str(settings.weights))  # downloads the weights on first use
        self._settings = settings

    def __call__(self, image: NDArray[np.uint8]) -> Detections:
        s = self._settings
        height, width = image.shape[:2]
        top, bottom = min(s.roi_top, height - 1), min(s.roi_bottom, height)
        starts = tile_starts(width, s.tile_width, s.tile_overlap)
        results = self._model.predict(
            [image[top:bottom, x : x + s.tile_width] for x in starts],
            imgsz=s.tile_width,
            conf=s.confidence,
            classes=[PERSON, BALL],
            verbose=False,
        )
        rows = []  # left, top, right, bottom, score, class, tile
        for i, (x, result) in enumerate(zip(starts, results, strict=True)):
            found = result.boxes.cpu().numpy()
            rows.append(
                np.column_stack(
                    [found.xyxy + [x, top, x, top], found.conf, found.cls, np.full(len(found), i)]
                )
            )
        table = np.concatenate(rows).astype(np.float64)
        xyxy, scores, classes = table[:, :4], table[:, 4], table[:, 5]
        keep = merge_tiles(xyxy, scores, classes, table[:, 6], s.duplicate_overlap)
        return Detections(xyxy[keep], scores[keep], classes[keep])
