"""Run every stage over one SoccerTrack clip. Single process; M6 splits it up."""

import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from numpy.typing import NDArray

from matchtracker.config import Settings
from matchtracker.data.soccertrack import parse_keypoints
from matchtracker.detection.detector import Detections, TiledDetector
from matchtracker.engine.messages import ROLES, FrameMessage, Person, Point, StageTimes
from matchtracker.pitch.panorama import PanoramaMapper, on_pitch
from matchtracker.tracking.tracker import CameraMotion, PlayerTracker, Track

Image = NDArray[np.uint8]


@dataclass(frozen=True)
class Update:
    message: FrameMessage
    preview_jpeg: bytes


class ClipNotFoundError(Exception):
    """The match has not been downloaded."""


def clip_paths(settings: Settings, match: str) -> tuple[Path, Path]:
    root = settings.data.root / "soccertrack"
    video = root / "mot" / "clips" / f"{match}.mp4"
    keypoints = root / "raw" / match / f"{match}_keypoints.json"
    if not (video.is_file() and keypoints.is_file()):
        raise ClipNotFoundError(
            f"Match {match} is not downloaded. "
            f"Run: uv run python scripts/download_soccertrack.py --match {match}"
        )
    return video, keypoints


def _ms(start: float, end: float) -> float:
    return round((end - start) * 1000, 2)


def _draw_preview(image: Image, tracks: list[Track], width: int, quality: int) -> bytes:
    scale = min(1.0, width / image.shape[1])
    small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    font, white, yellow = cv2.FONT_HERSHEY_SIMPLEX, (255, 255, 255), (0, 220, 255)
    for track in tracks:
        x1, y1, x2, y2 = (round(v * scale) for v in track.xyxy)
        cv2.rectangle(small, (x1, y1), (x2, y2), yellow, 1)
        cv2.putText(small, str(track.id), (x1, y1 - 3), font, 0.4, white, 1, cv2.LINE_AA)
    ok, jpeg = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("could not encode the preview image")
    return jpeg.tobytes()


def _best_ball(balls: Detections, mapper: PanoramaMapper, settings: Settings) -> Point | None:
    """Most confident ball on the pitch. No margin: spare balls lie just outside the lines."""
    left, _, right, bottom = balls.xyxy.T
    points = mapper.to_pitch(np.column_stack([(left + right) / 2, bottom]))
    inside = on_pitch(points, settings.pitch.length_m, settings.pitch.width_m, 0)
    if not inside.any():
        return None
    x, y = points[int(np.argmax(np.where(inside, balls.scores, -1)))]
    return Point(x=round(float(x), 2), y=round(float(y), 2))


def run_clip(settings: Settings, match: str) -> Iterator[Update]:
    """Yield one update per processed frame."""
    video_path, keypoint_path = clip_paths(settings, match)
    pitch, options = settings.pitch, settings.pipeline

    video = cv2.VideoCapture(str(video_path))
    try:
        if not video.isOpened():
            raise RuntimeError(f"could not open {video_path}")
        width = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = video.get(cv2.CAP_PROP_FPS)

        raw = json.loads(keypoint_path.read_text(encoding="utf-8"))
        pairs = parse_keypoints(raw, pitch.length_m, pitch.width_m)
        pixels, metres = [p for p, _ in pairs], [m for _, m in pairs]
        mapper = PanoramaMapper.fit(pixels, metres, (width, height))
        detector = TiledDetector(settings.detection)
        tracker = PlayerTracker(settings.tracking)
        moving_camera = settings.tracking.method == "botsort" and (
            settings.tracking.camera_motion != "none"
        )
        camera_motion = CameraMotion() if moving_camera else None

        index = 0
        while True:
            start = perf_counter()
            ok, frame = video.read()
            if not ok:
                return
            image = np.asarray(frame, np.uint8)
            read = perf_counter()

            found = detector(image)
            detected = perf_counter()

            motion = camera_motion(image) if camera_motion else None
            tracks = tracker.update(found.people(), (height, width), motion)
            tracked = perf_counter()

            positions = mapper.to_pitch([t.foot for t in tracks])
            inside = on_pitch(positions, pitch.length_m, pitch.width_m, options.pitch_margin_m)
            visible = [t for t, keep in zip(tracks, inside, strict=True) if keep]
            people = [
                Person(id=t.id, role=ROLES[t.role], x=round(float(x), 2), y=round(float(y), 2))
                for t, (x, y) in zip(visible, positions[inside], strict=True)
            ]
            ball = _best_ball(found.balls(), mapper, settings)
            mapped = perf_counter()

            preview = _draw_preview(image, visible, options.preview_width, options.preview_quality)
            # Skip ahead. grab() advances without converting the image, which is cheaper.
            for _ in range(options.frame_stride - 1):
                video.grab()
            end = perf_counter()

            times = StageTimes(
                read=_ms(start, read),
                detect=_ms(read, detected),
                track=_ms(detected, tracked),
                map=_ms(tracked, mapped),
                preview=_ms(mapped, end),
                total=_ms(start, end),
            )
            yield Update(
                FrameMessage(
                    frame=index,
                    video_time_s=round(index / fps, 3),
                    people=people,
                    ball=ball,
                    times_ms=times,
                ),
                preview,
            )
            index += options.frame_stride
    finally:
        video.release()
