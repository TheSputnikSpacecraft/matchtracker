"""Run every stage over one SoccerTrack clip. Single process; M6 splits it up."""

import json
from collections import deque
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from numpy.typing import NDArray

from matchtracker.config import Settings
from matchtracker.data.soccertrack import parse_keypoints
from matchtracker.detection.detector import Detections, TiledDetector
from matchtracker.detection.tiles import rows_around
from matchtracker.engine.frames import Frame, read_frames, read_frames_in_process, video_shape
from matchtracker.engine.messages import ROLES, TEAMS, FrameMessage, Person, Point, StageTimes
from matchtracker.events.possession import PossessionTracker
from matchtracker.pitch.panorama import PanoramaMapper, on_pitch
from matchtracker.teams.colour import shirt_colours
from matchtracker.teams.live import Describe, LiveTeams
from matchtracker.tracking.ball import BallFrame, BallTrack
from matchtracker.tracking.tracker import CameraMotion, PlayerTracker, Track

Image = NDArray[np.uint8]
# Finds objects in one frame, searching only the given band of rows (top, bottom).
Detect = Callable[[Image, tuple[int, int]], Detections]


@dataclass(frozen=True)
class Update:
    message: FrameMessage
    preview_jpeg: bytes  # empty when previews are off
    boxes: dict[int, tuple[float, float, float, float]]  # each person's box in the image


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


def _on_pitch_balls(balls: Detections, mapper: PanoramaMapper, settings: Settings) -> Detections:
    """Ball candidates on the pitch. No margin: spare balls lie just outside the lines."""
    if len(balls.scores) == 0:
        return balls
    left, _, right, bottom = balls.xyxy.T
    points = mapper.to_pitch(np.column_stack([(left + right) / 2, bottom]))
    inside = on_pitch(points, settings.pitch.length_m, settings.pitch.width_m, 0)
    return Detections(balls.xyxy[inside], balls.scores[inside], balls.classes[inside])


def _ball_point(ball: BallFrame, mapper: PanoramaMapper) -> Point | None:
    if ball.position is None:
        return None
    x, y = mapper.to_pitch([ball.position])[0]
    return Point(x=round(float(x), 2), y=round(float(y), 2))


def _team_describer(settings: Settings) -> Describe:
    if settings.teams.method == "embedding":
        from matchtracker.teams.embedding import SiglipEmbedder

        return SiglipEmbedder(settings.teams)
    return lambda crops: shirt_colours(crops, settings.teams)


def _detected(
    frames: Iterable[Frame], detector: Detect, pitch_rows: tuple[int, int], ahead: bool
) -> Iterator[tuple[Frame, Detections, float]]:
    """Each frame with its detections and the milliseconds detection took.

    With ``ahead``, frame t + 1 is detected on a worker thread while the caller works on frame
    t. The detector spends its time in PyTorch or OpenVINO code that releases Python's lock
    (the GIL), so the two really run at once.
    """

    def detect(frame: Frame) -> tuple[Frame, Detections, float]:
        start = perf_counter()
        found = detector(frame.image, pitch_rows)
        return frame, found, (perf_counter() - start) * 1000

    if not ahead:
        yield from map(detect, frames)
        return
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="detect") as pool:
        pending: Future[tuple[Frame, Detections, float]] | None = None
        for frame in frames:
            submitted = pool.submit(detect, frame)
            if pending is not None:
                yield pending.result()
            pending = submitted
        if pending is not None:
            yield pending.result()


def run_clip(
    settings: Settings, match: str, detect: Detect | None = None, previews: bool = True
) -> Iterator[Update]:
    """Yield one update per processed frame.

    Updates come out ``max_gap + 1`` processed frames late (settings.ball): a missed ball can
    only be filled in once it is seen again. ``detect`` replaces the detector (evaluation
    passes saved detections); ``previews=False`` skips drawing the video picture.
    """
    video_path, keypoint_path = clip_paths(settings, match)
    pitch, options = settings.pitch, settings.pipeline
    height, width, fps, _ = video_shape(video_path)

    raw = json.loads(keypoint_path.read_text(encoding="utf-8"))
    pairs = parse_keypoints(raw, pitch.length_m, pitch.width_m)
    pixels, metres = [p for p, _ in pairs], [m for _, m in pairs]
    mapper = PanoramaMapper.fit(pixels, metres, (width, height))
    pitch_rows = rows_around([y for _, y in pixels], settings.detection.roi_margin, height)
    detector: Detect = detect or TiledDetector(settings.detection)
    tracker = PlayerTracker(settings.tracking)
    moving_camera = settings.tracking.method == "botsort" and (
        settings.tracking.camera_motion != "none"
    )
    camera_motion = CameraMotion() if moving_camera else None
    ball_track = BallTrack(settings.ball)
    live_teams = LiveTeams(settings.teams, _team_describer(settings))
    possession = PossessionTracker(settings.events, fps)
    waiting: deque[Update] = deque()  # finished except for the ball, oldest first

    def release(balls: list[BallFrame]) -> Iterator[Update]:
        for ball in balls:
            update = waiting.popleft()
            message = update.message.model_copy(update={"ball": _ball_point(ball, mapper)})
            events = possession.update(message)
            message = message.model_copy(update={"events": events, "possession": possession.team})
            yield Update(message, update.preview_jpeg, update.boxes)

    frames = (
        read_frames_in_process(video_path, options.frame_stride, options.live)
        if options.reader == "process"
        else read_frames(video_path, options.frame_stride)
    )
    for frame, found, detect_ms in _detected(frames, detector, pitch_rows, options.detect_ahead):
        image = frame.image
        start = perf_counter()
        motion = camera_motion(image) if camera_motion else None
        tracks = tracker.update(found.people(), (height, width), motion)
        tracked = perf_counter()

        positions = mapper.to_pitch([t.foot for t in tracks])
        inside = on_pitch(positions, pitch.length_m, pitch.width_m, options.pitch_margin_m)
        visible = [t for t, keep in zip(tracks, inside, strict=True) if keep]
        on_pitch_xy = positions[inside]
        teams = live_teams.update(image, visible, on_pitch_xy[:, 0].tolist())
        people = [
            Person(
                id=t.id,
                role=ROLES[t.role],
                team=None if team is None else TEAMS[team],
                x=round(float(x), 2),
                y=round(float(y), 2),
            )
            for t, (x, y), team in zip(visible, on_pitch_xy, teams, strict=True)
        ]
        balls = ball_track.push(_on_pitch_balls(found.balls(), mapper, settings))
        mapped = perf_counter()

        preview = (
            _draw_preview(image, visible, options.preview_width, options.preview_quality)
            if previews
            else b""
        )
        end = perf_counter()

        times = StageTimes(
            read=round(frame.read_ms, 2),
            detect=round(detect_ms, 2),
            track=_ms(start, tracked),
            map=_ms(tracked, mapped),
            preview=_ms(mapped, end),
            total=round(frame.read_ms + detect_ms + (end - start) * 1000, 2),
        )
        message = FrameMessage(
            frame=frame.index,
            video_time_s=round(frame.index / fps, 3),
            people=people,
            ball=None,  # set when the ball track releases this frame
            times_ms=times,
            latency_ms=_ms(frame.captured_s, end),
            dropped_frames=frame.dropped,
        )
        boxes = {t.id: t.xyxy for t in visible}
        waiting.append(Update(message, preview, boxes))
        yield from release(balls)
    yield from release(ball_track.flush())
