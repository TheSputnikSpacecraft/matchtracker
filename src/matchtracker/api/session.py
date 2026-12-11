"""Run the pipeline on a background thread and fan its updates out to viewers."""

import asyncio
import logging
import threading
from collections.abc import AsyncIterator, Callable, Iterable, Iterator
from contextlib import contextmanager

from matchtracker.engine.messages import StatusMessage
from matchtracker.engine.pipeline import Update

log = logging.getLogger(__name__)

Event = Update | StatusMessage
PipelineFactory = Callable[[str], Iterable[Update]]


class SessionBusyError(Exception):
    """A session is already running."""


class Session:
    """One match at a time.

    The event loop must never block, or every browser freezes, so the slow vision work runs
    on its own thread and hands results over with ``call_soon_threadsafe``.
    """

    def __init__(self, pipeline: PipelineFactory) -> None:
        self._pipeline = pipeline
        self._viewers: set[asyncio.Queue[Event]] = set()
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self.status = StatusMessage(state="idle")

    def start(self, match: str) -> None:
        # Check the thread, not the status: it can outlive its final status briefly.
        if self._thread and self._thread.is_alive():
            raise SessionBusyError
        self._stop = threading.Event()
        self._set_status(StatusMessage(state="running", match=match))
        self._thread = threading.Thread(
            target=self._run,
            args=(match, asyncio.get_running_loop(), self._stop),
            name="pipeline",
            daemon=True,
        )
        self._thread.start()

    async def stop(self) -> None:
        self._stop.set()
        if self._thread:
            await asyncio.to_thread(self._thread.join)
        self._set_status(StatusMessage(state="idle"))

    def _run(self, match: str, loop: asyncio.AbstractEventLoop, stop: threading.Event) -> None:
        final = StatusMessage(state="finished", match=match)
        try:
            for update in self._pipeline(match):
                if stop.is_set():
                    return
                loop.call_soon_threadsafe(self._publish, update)
        except Exception as error:
            log.exception("pipeline failed")
            final = StatusMessage(state="failed", match=match, error=type(error).__name__)
        if not stop.is_set():
            loop.call_soon_threadsafe(self._set_status, final)

    def _set_status(self, status: StatusMessage) -> None:
        self.status = status
        self._publish(status)

    def _publish(self, event: Event) -> None:
        for queue in self._viewers:
            # A slow viewer loses its oldest event instead of slowing everyone else down.
            if queue.full():
                queue.get_nowait()
            queue.put_nowait(event)

    @contextmanager
    def _viewer(self) -> Iterator[asyncio.Queue[Event]]:
        queue: asyncio.Queue[Event] = asyncio.Queue(maxsize=4)
        self._viewers.add(queue)
        try:
            yield queue
        finally:
            self._viewers.discard(queue)

    async def events(self) -> AsyncIterator[Event]:
        """The current status, then everything that happens next."""
        with self._viewer() as queue:
            yield self.status
            while True:
                yield await queue.get()
