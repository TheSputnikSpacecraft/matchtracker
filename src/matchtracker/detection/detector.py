"""YOLO on tiles. Works with the pretrained model or our fine-tuned one."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from matchtracker.config import DetectionSettings
from matchtracker.detection.classes import BALL, class_map
from matchtracker.detection.tiles import Array, merge_tiles, tile_starts


@dataclass(frozen=True)
class Detections:
    xyxy: Array  # N x 4 pixels: left, top, right, bottom
    scores: Array
    classes: Array  # ids from matchtracker.detection.classes

    def people(self) -> "Detections":
        return self._where(self.classes != BALL)

    def balls(self) -> "Detections":
        return self._where(self.classes == BALL)

    def _where(self, mask: NDArray[np.bool_]) -> "Detections":
        return Detections(self.xyxy[mask], self.scores[mask], self.classes[mask])


class TiledDetector:
    def __init__(self, settings: DetectionSettings) -> None:
        # Imported here so tests and the API load without PyTorch installed.
        from ultralytics import YOLO
        from ultralytics import settings as ultralytics_settings

        ultralytics_settings.update({"sync": False})  # turn off usage analytics
        settings.weights.parent.mkdir(parents=True, exist_ok=True)
        self._model = YOLO(str(settings.weights))  # downloads pretrained weights on first use
        self._classes = class_map(self._model.names)
        self._settings = settings

    def __call__(
        self, image: NDArray[np.uint8], pitch_rows: tuple[int, int] | None = None
    ) -> Detections:
        """``pitch_rows`` (top, bottom) limits the search to the pitch; see tiles.rows_around."""
        s = self._settings
        height, width = image.shape[:2]
        top, bottom = pitch_rows if pitch_rows is not None else (0, height)
        starts = tile_starts(width, s.tile_width, s.tile_overlap)
        results = self._model.predict(
            [image[top:bottom, x : x + s.tile_width] for x in starts],
            imgsz=s.tile_width,
            device=s.device,
            conf=s.confidence,
            classes=list(self._classes),
            agnostic_nms=True,  # one class per object, not "player" and "referee" both
            verbose=False,
        )
        rows = []  # left, top, right, bottom, score, class, tile
        for i, (x, result) in enumerate(zip(starts, results, strict=True)):
            found = result.boxes.cpu().numpy()
            ours = [self._classes[int(c)] for c in found.cls]
            rows.append(
                np.column_stack(
                    [found.xyxy + [x, top, x, top], found.conf, ours, np.full(len(found), i)]
                )
            )
        table = np.concatenate(rows).astype(np.float64)
        xyxy, scores, classes = table[:, :4], table[:, 4], table[:, 5]
        # Merge people as one group: each tile may have guessed a different role.
        keep = merge_tiles(xyxy, scores, classes == BALL, table[:, 6], s.duplicate_overlap)
        return Detections(xyxy[keep], scores[keep], classes[keep])
