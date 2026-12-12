"""Convert SoccerNet labels to the formats used for training (YOLO) and scoring (COCO)."""

from collections.abc import Sequence
from typing import Any

from matchtracker.data.soccernet import LabelledClip, LabelledFrame
from matchtracker.detection.classes import CLASS_NAMES

Box = tuple[float, float, float, float]


def clip_box(xywh: Box, width: int, height: int) -> Box | None:
    """Trim a box to the image. None if nothing is left."""
    x, y, w, h = xywh
    left, top = max(x, 0.0), max(y, 0.0)
    right, bottom = min(x + w, width), min(y + h, height)
    if right <= left or bottom <= top:
        return None
    return left, top, right - left, bottom - top


def boxes_of(frame: LabelledFrame) -> list[tuple[int, Box]]:
    """(class id, box) for every usable object in a frame."""
    found = []
    for obj in frame.objects:
        box = clip_box(obj.xywh, frame.width, frame.height)
        if box:
            found.append((CLASS_NAMES.index(obj.cls), box))
    return found


def yolo_label(frame: LabelledFrame) -> str:
    """One line per object: class, centre x, centre y, width, height, all scaled to 0-1."""
    lines = []
    for cls, (x, y, w, h) in boxes_of(frame):
        values = (
            (x + w / 2) / frame.width,
            (y + h / 2) / frame.height,
            w / frame.width,
            h / frame.height,
        )
        lines.append(f"{cls} " + " ".join(f"{v:.6f}" for v in values) + "\n")
    return "".join(lines)


def image_name(clip: LabelledClip, frame: LabelledFrame) -> str:
    return f"{clip.name}_{frame.file_name}"


def coco_ground_truth(samples: Sequence[tuple[LabelledClip, LabelledFrame]]) -> dict[str, Any]:
    """COCO-style ground truth. Each image also records its match, for per-match scores."""
    images: list[dict[str, Any]] = []
    annotations: list[dict[str, Any]] = []
    for image_id, (clip, frame) in enumerate(samples, start=1):
        images.append(
            {
                "id": image_id,
                "file_name": image_name(clip, frame),
                "width": frame.width,
                "height": frame.height,
                "game_id": clip.game_id,
            }
        )
        for cls, box in boxes_of(frame):
            annotations.append(
                {
                    # From 1: pycocotools treats a match with annotation 0 as "no match".
                    "id": len(annotations) + 1,
                    "image_id": image_id,
                    "category_id": cls,
                    "bbox": list(box),
                    "area": box[2] * box[3],
                    "iscrowd": 0,
                }
            )
    categories = [{"id": i, "name": name} for i, name in enumerate(CLASS_NAMES)]
    return {"images": images, "annotations": annotations, "categories": categories}
