import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from matchtracker.detection.detector import Detections
from matchtracker.engine.frames import Frame, read_frames, read_frames_in_process
from matchtracker.engine.pipeline import _detected

FRAMES = 30


@pytest.fixture(scope="module")
def video(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A small clip whose frame t is a flat grey of brightness 8 t, to tell frames apart."""
    path = tmp_path_factory.mktemp("video") / "clip.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"MJPG"), 25.0, (64, 48))
    for t in range(FRAMES):
        writer.write(np.full((48, 64, 3), 8 * t, np.uint8))
    writer.release()
    return path


def brightness(frame: Frame) -> int:
    return round(float(frame.image.mean()) / 8)


def test_inline_reader_skips_by_stride(video: Path) -> None:
    frames = list(read_frames(video, stride=3))
    assert [f.index for f in frames] == list(range(0, FRAMES, 3))
    assert [brightness(f) for f in frames] == list(range(0, FRAMES, 3))


def test_process_reader_matches_inline_and_never_drops_offline(video: Path) -> None:
    inline = list(read_frames(video, stride=2))
    shared = list(read_frames_in_process(video, stride=2, live=False, slots=2))
    assert [f.index for f in shared] == [f.index for f in inline]
    assert all(np.array_equal(a.image, b.image) for a, b in zip(inline, shared, strict=True))
    assert shared[-1].dropped == 0


def test_live_reader_drops_frames_when_the_consumer_is_slow(video: Path) -> None:
    seen = []
    for frame in read_frames_in_process(video, stride=1, live=True, slots=1):
        seen.append(frame)
        time.sleep(0.12)  # three frames' time at 25 fps
    assert len(seen) < FRAMES
    assert seen[-1].dropped > 0
    assert [f.index for f in seen] == sorted(f.index for f in seen)
    assert all(brightness(f) == f.index for f in seen)  # each picture still matches its number


def test_live_reader_hands_over_the_newest_frame(video: Path) -> None:
    """After a slow step, the next frame must be one read just now, not one queued long ago."""
    ages = []
    for frame in read_frames_in_process(video, stride=1, live=True, slots=3):
        ages.append(time.perf_counter() - frame.captured_s)  # one clock across processes
        time.sleep(0.2)  # five frames' time at 25 fps
    # Frames queued behind each other would be about 0.4 s old; the newest is under 0.04 s
    # plus decoding. The bound leaves room for a busy machine.
    assert sorted(ages[1:])[len(ages[1:]) // 2] < 0.15


def test_stopping_early_ends_the_reader(video: Path) -> None:
    for frame in read_frames_in_process(video, stride=1, live=False, slots=2):
        if frame.index == 3:
            break  # the generator's cleanup must stop the reader process without hanging


@pytest.mark.parametrize("ahead", [False, True])
def test_detecting_ahead_keeps_order_and_results(video: Path, ahead: bool) -> None:
    def fake_detector(image: np.ndarray, rows: tuple[int, int]) -> Detections:
        value = float(image.mean())
        return Detections(np.array([[value, 0, value + 1, 1]]), np.array([1.0]), np.array([2.0]))

    out = list(_detected(read_frames(video, stride=1), fake_detector, (0, 48), ahead))
    assert [f.index for f, _, _ in out] == list(range(FRAMES))
    assert all(found.xyxy[0, 0] == pytest.approx(f.image.mean()) for f, found, _ in out)
