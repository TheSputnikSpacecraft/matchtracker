"""Which tracker settings suit the SoccerTrack panorama, where the demo runs?

    uv run --extra vision python eval/panorama_tracking.py --cache   # detect; about 20 min a match
    uv run --extra vision python eval/panorama_tracking.py

eval/tracking.py tuned trackers on SoccerNet's moving TV camera. The panorama's camera never
moves, so camera motion is off here, and the candidates are scored as the demo runs: on our
detector's boxes, 1 frame in N, keeping only people placed on the pitch. The best on
SoccerTrack's validation matches is chosen; its test matches are only reported.

Only the 22 players are labelled, so a tracked referee counts as a false positive. That costs
every candidate about the same.
"""

import argparse
import json
import os
from collections.abc import Callable
from multiprocessing import Pool
from multiprocessing.pool import Pool as WorkerPool
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from matchtracker.config import Settings, TrackingSettings, load_settings
from matchtracker.data.soccertrack import parse_boxes, parse_keypoints
from matchtracker.data.tracking_cache import NO_TEAM, CachedClip, Truth
from matchtracker.detection.classes import PLAYER
from matchtracker.detection.detector import Detections, TiledDetector
from matchtracker.detection.tiles import rows_around
from matchtracker.engine.pipeline import clip_paths
from matchtracker.evaluation.replay import track_clip
from matchtracker.evaluation.tracking import Raw, combine, summary
from matchtracker.pitch.panorama import PanoramaMapper, on_pitch
from matchtracker.tracking.tracker import NO_MOTION, Track

DATA = Path("data/tracking/soccertrack")
TUNING = Path("eval/results/tracking_tuning.json")
RESULTS = Path("eval/results/panorama_tracking.json")


def _calibration(settings: Settings, match: str) -> tuple[Path, list[Any], list[Any]]:
    video, keypoints = clip_paths(settings, match)
    raw = json.loads(keypoints.read_text(encoding="utf-8"))
    pairs = parse_keypoints(raw, settings.pitch.length_m, settings.pitch.width_m)
    return video, [p for p, _ in pairs], [m for _, m in pairs]


def _truth(settings: Settings, match: str, frames: int) -> Truth:
    path = settings.data.root / "soccertrack" / "mot" / f"{match}.txt"
    with path.open(encoding="utf-8") as rows:
        labels = parse_boxes(rows)
    table = np.array(
        [(t, o.track_id, *o.xywh) for t in sorted(labels) if t < frames for o in labels[t]],
        np.float64,
    )
    xyxy = table[:, 2:6].copy()
    xyxy[:, 2:] += xyxy[:, :2]
    count = len(table)
    return Truth(
        frame=table[:, 0].astype(np.int32),
        track_id=table[:, 1].astype(np.int32),
        xyxy=xyxy.astype(np.float32),
        cls=np.full(count, PLAYER, np.int32),
        team=np.full(count, NO_TEAM, np.int32),
    )


def cache_match(
    settings: Settings, match: str, stride: int, max_frames: int | None = None
) -> CachedClip:
    """Detect every ``stride``-th frame of one match, as the demo does."""
    video_path, pixels, _ = _calibration(settings, match)
    video = cv2.VideoCapture(str(video_path))
    frames = min(int(video.get(cv2.CAP_PROP_FRAME_COUNT)), max_frames or 10**9)
    height = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
    width = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
    pitch_rows = rows_around([y for _, y in pixels], settings.detection.roi_margin, height)
    detector = TiledDetector(settings.detection)
    found: list[Detections] = []
    indices: list[int] = []
    try:
        for t in range(0, frames, stride):
            ok, image = video.read()
            if not ok:
                break
            found.append(detector(np.asarray(image, np.uint8), pitch_rows))
            indices.append(t)
            for _ in range(stride - 1):
                video.grab()
    finally:
        video.release()
    return CachedClip(
        name=match,
        game_id=match,
        frames=frames,
        height=height,
        width=width,
        truth=_truth(settings, match, frames),
        detections=Detections(
            np.concatenate([d.xyxy for d in found]).reshape(-1, 4),
            np.concatenate([d.scores for d in found]),
            np.concatenate([d.classes for d in found]),
        ),
        detection_frame=np.repeat(np.array(indices, np.int32), [len(d.scores) for d in found]),
        motion={stride: np.repeat(NO_MOTION[None], frames, 0)},  # the camera never moves
    )


def candidates() -> dict[str, dict[str, Any]]:
    """The demo's current settings, and the ones chosen on SoccerNet, without camera motion."""
    base = load_settings().tracking.model_dump()
    tuned = json.loads(TUNING.read_text(encoding="utf-8"))["best"]
    still = {"camera_motion": "none"}
    return {
        "bytetrack_default": base | {"method": "bytetrack"} | still,
        "botsort_default": base | {"method": "botsort"} | still,
        "bytetrack_soccernet_tuned": tuned["bytetrack"] | still,
        "botsort_soccernet_tuned": tuned["botsort"] | still,
    }


def _on_pitch_only(settings: Settings, match: str) -> Callable[[list[Track]], list[Track]]:
    """The demo's filter: drop people its pitch map places off the pitch."""
    video, pixels, metres = _calibration(settings, match)
    capture = cv2.VideoCapture(str(video))
    size = (int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    capture.release()
    mapper = PanoramaMapper.fit(pixels, metres, size)
    pitch, margin = settings.pitch, settings.pipeline.pitch_margin_m

    def keep(tracks: list[Track]) -> list[Track]:
        if not tracks:
            return tracks
        inside = on_pitch(
            mapper.to_pitch([t.foot for t in tracks]), pitch.length_m, pitch.width_m, margin
        )
        return [t for t, ok in zip(tracks, inside, strict=True) if ok]

    return keep


def run(job: tuple[str, dict[str, Any], int]) -> Raw:
    match, options, stride = job
    settings = load_settings()
    clip = CachedClip.load(DATA / f"{match}.npz")
    keep = _on_pitch_only(settings, match)
    return track_clip(clip, TrackingSettings.model_validate(options), stride, keep=keep)


def score(
    pool: WorkerPool, matches: list[str], options: dict[str, Any], stride: int
) -> dict[str, Any]:
    raws = pool.map(run, [(m, options, stride) for m in matches])
    by_match = dict(zip(matches, raws, strict=True))
    return {
        "settings": options,
        "overall": summary(combine(by_match)),
        "by_match": {m: summary(raw) for m, raw in by_match.items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", action="store_true", help="run the detector first")
    parser.add_argument("--frames", type=int, help="with --cache: only the first N (a trial)")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    args = parser.parse_args()

    settings = load_settings()
    stride = settings.pipeline.frame_stride
    validation, test = settings.data.soccertrack_validation, settings.data.soccertrack_test
    if args.cache:
        DATA.mkdir(parents=True, exist_ok=True)
        for match in validation + test:
            path = DATA / f"{match}.npz"
            if path.exists():
                print(f"{match}: already saved", flush=True)
                continue
            partial = path.with_suffix(".partial")
            cache_match(settings, match, stride, args.frames).save(partial)
            partial.replace(path)
            print(f"{match}: saved", flush=True)
        return

    tried = candidates()
    with Pool(args.workers) as pool:
        on_validation = {name: score(pool, validation, o, stride) for name, o in tried.items()}
        chosen = max(on_validation, key=lambda name: on_validation[name]["overall"]["hota"])
        on_test = {name: score(pool, test, o, stride) for name, o in tried.items()}
    report = {
        "stride": stride,
        "validation_matches": validation,
        "test_matches": test,
        "chosen": chosen,
        "chosen_by": "highest HOTA on the validation matches",
        "validation": on_validation,
        "test": on_test,
    }
    for split, results in (("validation", on_validation), ("test", on_test)):
        for name, result in results.items():
            print(split, name, result["overall"])
    print("chosen:", chosen)
    RESULTS.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"Wrote {RESULTS}")


if __name__ == "__main__":
    main()
