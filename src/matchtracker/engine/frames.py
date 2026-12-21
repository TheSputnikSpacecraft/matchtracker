"""Reading video frames, in this process or in a separate one (M6).

A 4K frame is 13 MB. Sending it between processes through a pipe means pickling and copying
it, which costs tens of milliseconds. Instead the reader process writes each frame into a slot
of a shared memory block, and only the slot number goes through the queue.

Two modes (docs/DECISIONS.md D6):
- ``live=False`` (evaluation): the reader waits for a free slot. Every frame is processed, so
  results are repeatable.
- ``live=True`` (the demo): the reader keeps the video's own pace, as a camera would. The
  consumer always takes the newest frame waiting and drops older ones (counted), so the picture
  is never more than about one frame behind, however slow processing is.
"""

import multiprocessing as mp
import queue
import time
from collections.abc import Iterator
from dataclasses import dataclass
from multiprocessing.shared_memory import SharedMemory
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

Image = NDArray[np.uint8]


@dataclass(frozen=True)
class Frame:
    index: int  # frame number in the video
    image: Image
    read_ms: float
    captured_s: float  # time.perf_counter() when it was read: the same clock in every process
    dropped: int  # frames dropped so far (live mode only)


def video_shape(path: Path) -> tuple[int, int, float, int]:
    """Height, width, fps and frame count."""
    video = cv2.VideoCapture(str(path))
    try:
        if not video.isOpened():
            raise RuntimeError(f"could not open {path}")
        return (
            int(video.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            int(video.get(cv2.CAP_PROP_FRAME_WIDTH)),
            video.get(cv2.CAP_PROP_FPS),
            int(video.get(cv2.CAP_PROP_FRAME_COUNT)),
        )
    finally:
        video.release()


def read_frames(path: Path, stride: int) -> Iterator[Frame]:
    """Every ``stride``-th frame, read in this process."""
    video = cv2.VideoCapture(str(path))
    try:
        index = 0
        while True:
            start = time.perf_counter()
            ok, image = video.read()
            if not ok:
                return
            done = time.perf_counter()
            yield Frame(index, np.asarray(image, np.uint8), (done - start) * 1000, start, 0)
            for _ in range(stride - 1):  # grab() skips a frame without decoding it to pixels
                video.grab()
            index += stride
    finally:
        video.release()


def _reader(
    path: str,
    stride: int,
    live: bool,
    memory_name: str,
    shape: tuple[int, int, int, int],
    free: "mp.Queue[int | None]",
    filled: "mp.Queue[tuple[int, int, float, float, int] | None]",
) -> None:
    """The reader process: fill free slots with frames until the video ends or it is told
    to stop (a None in ``free``)."""
    memory = SharedMemory(name=memory_name)
    slots = np.ndarray(shape, np.uint8, memory.buf)
    video = cv2.VideoCapture(path)
    seconds_per_frame = stride / (video.get(cv2.CAP_PROP_FPS) or 25.0)
    began = time.perf_counter()
    dropped = 0
    try:
        index = 0
        while True:
            if live:  # keep the video's pace, as a camera would
                time.sleep(
                    max(0.0, began + (index // stride) * seconds_per_frame - time.perf_counter())
                )
            start = time.perf_counter()
            ok, image = video.read()
            if not ok:
                break
            done = time.perf_counter()
            try:
                slot = free.get(block=not live)
            except queue.Empty:  # live and every slot busy: drop this frame
                slot = -1
            if slot is None:
                break
            if slot < 0:
                dropped += 1
            else:
                slots[slot] = image
                filled.put((slot, index, (done - start) * 1000, start, dropped))
            for _ in range(stride - 1):
                video.grab()
            index += stride
    finally:
        filled.put(None)
        video.release()
        del slots
        memory.close()


def read_frames_in_process(path: Path, stride: int, live: bool, slots: int = 3) -> Iterator[Frame]:
    """Every ``stride``-th frame, read by a separate process through shared memory.

    Each frame is copied out of its slot (about 3 ms for 4K) and the slot handed back at once,
    so callers may keep frames as long as they like.
    """
    height, width, _, _ = video_shape(path)
    shape = (slots, height, width, 3)
    memory = SharedMemory(create=True, size=int(np.prod(shape)))
    context = mp.get_context("spawn")  # what Windows does anyway; the same everywhere
    free: mp.Queue[int | None] = context.Queue()
    filled: mp.Queue[tuple[int, int, float, float, int] | None] = context.Queue()
    for slot in range(slots):
        free.put(slot)
    process = context.Process(
        target=_reader,
        args=(str(path), stride, live, memory.name, shape, free, filled),
        name="reader",
        daemon=True,
    )
    process.start()
    frames = np.ndarray(shape, np.uint8, memory.buf)
    skipped = 0  # frames read but passed over for a newer one (live mode)
    ended = False
    try:
        while not ended and (item := filled.get()) is not None:
            while live:  # a newer frame is waiting: the older one is stale, so drop it
                try:
                    newer = filled.get_nowait()
                except queue.Empty:
                    break
                if newer is None:
                    ended = True
                    break
                free.put(item[0])
                skipped += 1
                item = newer
            slot, index, read_ms, captured, dropped = item
            image = frames[slot].copy()
            free.put(slot)
            yield Frame(index, image, read_ms, captured, dropped + skipped)
    finally:
        free.put(None)  # stop the reader if we finished early
        process.join(timeout=5)
        if process.is_alive():
            process.terminate()
        del frames
        memory.close()
        memory.unlink()
