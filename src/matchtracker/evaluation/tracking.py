"""Tracking scores (HOTA, MOTA, IDF1) computed by TrackEval, the reference implementation.

TrackEval normally reads benchmark files from disk. Here its metrics are handed the frames
directly: for every frame, which labelled IDs and which tracker IDs are present, and how much
each pair of boxes overlaps.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

Raw = dict[str, dict[str, Any]]  # metric name -> TrackEval's raw counts


@dataclass(frozen=True)
class IdBoxes:
    """The people in one frame: an ID and a box (left, top, right, bottom) each."""

    ids: NDArray[np.int64]
    xyxy: NDArray[np.float64]


def box_iou(a: NDArray[np.float64], b: NDArray[np.float64]) -> NDArray[np.float64]:
    """Overlap (intersection over union) of every box in ``a`` with every box in ``b``."""
    size = np.minimum(a[:, None, 2:], b[None, :, 2:]) - np.maximum(a[:, None, :2], b[None, :, :2])
    shared = np.clip(size, 0, None).prod(axis=2)
    area_a = (a[:, 2:] - a[:, :2]).prod(axis=1)
    area_b = (b[:, 2:] - b[:, :2]).prod(axis=1)
    union = area_a[:, None] + area_b[None] - shared
    return np.asarray(np.divide(shared, union, out=np.zeros_like(shared), where=union > 0))


def _renumber(frames: Sequence[IdBoxes]) -> tuple[list[NDArray[np.int64]], int]:
    """TrackEval wants IDs numbered 0, 1, 2, ... with no gaps."""
    unique = np.unique(np.concatenate([f.ids for f in frames] or [np.zeros(0, np.int64)]))
    return [np.searchsorted(unique, f.ids).astype(np.int64) for f in frames], len(unique)


def _metrics() -> list[Any]:
    from trackeval.metrics import CLEAR, HOTA, Identity

    quiet = {"PRINT_CONFIG": False}
    return [HOTA(), CLEAR(quiet), Identity(quiet)]


def score_sequence(truth: Sequence[IdBoxes], found: Sequence[IdBoxes]) -> Raw:
    """Raw counts for one video. ``truth`` and ``found`` hold the same frames, in order."""
    if len(truth) != len(found):
        raise ValueError("truth and tracker output must cover the same frames")
    gt_ids, num_gt = _renumber(truth)
    tracker_ids, num_tracker = _renumber(found)
    data = {
        "num_timesteps": len(truth),
        "num_gt_ids": num_gt,
        "num_tracker_ids": num_tracker,
        "num_gt_dets": sum(len(f.ids) for f in truth),
        "num_tracker_dets": sum(len(f.ids) for f in found),
        "gt_ids": gt_ids,
        "tracker_ids": tracker_ids,
        "similarity_scores": [box_iou(t.xyxy, f.xyxy) for t, f in zip(truth, found, strict=True)],
    }
    return {type(m).__name__: m.eval_sequence(data) for m in _metrics()}


def combine(sequences: Mapping[str, Raw]) -> Raw:
    """Add up the counts of several videos, as benchmarks do (not an average of scores)."""
    return {
        type(m).__name__: m.combine_sequences(
            {k: v[type(m).__name__] for k, v in sequences.items()}
        )
        for m in _metrics()
    }


def summary(raw: Raw) -> dict[str, float | int]:
    """The headline numbers. HOTA is averaged over overlap thresholds 0.05 to 0.95."""
    hota, clear, identity = raw["HOTA"], raw["CLEAR"], raw["Identity"]
    return {
        "hota": round(float(np.mean(hota["HOTA"])), 4),
        "det_a": round(float(np.mean(hota["DetA"])), 4),
        "ass_a": round(float(np.mean(hota["AssA"])), 4),
        "mota": round(float(clear["MOTA"]), 4),
        "idf1": round(float(identity["IDF1"]), 4),
        "id_switches": int(clear["IDSW"]),
        "false_positives": int(clear["CLR_FP"]),
        "misses": int(clear["CLR_FN"]),
        "labelled_boxes": int(clear["CLR_TP"] + clear["CLR_FN"]),
    }
