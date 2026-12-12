"""Detection accuracy, scored by pycocotools: the reference implementation of mAP.

How AP works: rank all detections by confidence and walk down the list. Each one either
matches a real object (box overlap, "IoU", above a threshold) or is a false alarm. AP is the
area under the resulting precision-recall curve. AP50 needs IoU 0.5; AP50-95 averages ten
thresholds from 0.5 to 0.95, so it also rewards tight boxes.
"""

import contextlib
import io
from collections.abc import Collection, Mapping, Sequence
from copy import deepcopy
from typing import Any

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


def average_precision(
    truth: Mapping[str, Any],
    predictions: Sequence[Mapping[str, Any]],
    classes: Collection[int],
    image_ids: Collection[int] | None = None,
) -> dict[str, float | int | None]:
    """AP for ``classes`` treated as one class, so roles can be scored together as people.

    Predictions are COCO-style dicts: image_id, category_id, bbox (x, y, w, h), score.
    """
    ids = {i["id"] for i in truth["images"]} if image_ids is None else set(image_ids)
    data = deepcopy(dict(truth))
    data["categories"] = [{"id": 1, "name": "merged"}]
    data["images"] = [i for i in data["images"] if i["id"] in ids]
    data["annotations"] = [
        {**a, "category_id": 1}
        for a in data["annotations"]
        if a["image_id"] in ids and a["category_id"] in classes
    ]
    found = [
        {**p, "category_id": 1}
        for p in predictions
        if p["image_id"] in ids and p["category_id"] in classes
    ]
    result: dict[str, float | int | None] = {
        "images": len(data["images"]),
        "objects": len(data["annotations"]),
        "ap50": None,
        "ap50_95": None,
    }
    if not data["annotations"]:
        return result  # nothing to find, so AP is undefined rather than zero
    if not found:
        return {**result, "ap50": 0.0, "ap50_95": 0.0}

    with contextlib.redirect_stdout(io.StringIO()):  # pycocotools prints a lot
        coco = COCO()
        coco.dataset = data
        coco.createIndex()
        scorer = COCOeval(coco, coco.loadRes(found), "bbox")
        scorer.evaluate()
        scorer.accumulate()
    # precision[IoU, recall, class, size, max detections]: all sizes, up to 100 per image.
    precision = scorer.eval["precision"][:, :, 0, 0, -1]
    result["ap50"] = round(float(np.mean(precision[0])), 4)
    result["ap50_95"] = round(float(np.mean(precision)), 4)
    return result
