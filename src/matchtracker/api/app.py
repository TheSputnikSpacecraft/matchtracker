"""FastAPI service: start and stop a session, and stream its results."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from functools import partial
from pathlib import Path
from typing import Annotated

import anyio
import anyio.abc
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from matchtracker.api.session import PipelineFactory, Session, SessionBusyError
from matchtracker.config import Settings
from matchtracker.engine.messages import HelloMessage, StatusMessage
from matchtracker.engine.pipeline import ClipNotFoundError, Update, clip_paths, run_clip


class StartRequest(BaseModel):
    # Digits only: this value becomes part of a file path.
    match: Annotated[str, Field(pattern=r"^\d{1,12}$")]


def create_app(
    settings: Settings, pipeline: PipelineFactory | None = None, site: Path | None = None
) -> FastAPI:
    """``pipeline`` is replaceable so tests run without video files or PyTorch. ``site`` is
    the built frontend (frontend/dist), served at / so one server and one port do everything."""
    session = Session(pipeline or partial(run_clip, settings))

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        yield
        await session.stop()

    app = FastAPI(title="matchtracker", lifespan=lifespan)

    @app.get("/api/session")
    async def get_session() -> StatusMessage:
        return session.status

    @app.post("/api/session", status_code=201)
    async def start_session(request: StartRequest) -> StatusMessage:
        try:
            if pipeline is None:
                clip_paths(settings, request.match)
            session.start(request.match)
        except ClipNotFoundError as error:
            raise HTTPException(404, str(error)) from error
        except SessionBusyError as error:
            raise HTTPException(409, "A session is already running. Stop it first.") from error
        return session.status

    @app.delete("/api/session")
    async def stop_session() -> StatusMessage:
        await session.stop()
        return session.status

    @app.websocket("/api/stream")
    async def stream(socket: WebSocket) -> None:
        await socket.accept()

        async def send(group: anyio.abc.TaskGroup) -> None:
            hello = HelloMessage(
                pitch_length_m=settings.pitch.length_m, pitch_width_m=settings.pitch.width_m
            )
            try:
                await socket.send_text(hello.model_dump_json())
                async for event in session.events():
                    message = event.message if isinstance(event, Update) else event
                    await socket.send_text(message.model_dump_json())
            except WebSocketDisconnect:
                pass
            group.cancel_scope.cancel()

        async def wait_for_disconnect(group: anyio.abc.TaskGroup) -> None:
            try:
                while True:
                    await socket.receive_text()
            except WebSocketDisconnect:
                pass
            group.cancel_scope.cancel()

        # Without the second task, a closed browser tab goes unnoticed until the next send.
        # An anyio task group (what Starlette itself uses) rather than asyncio tasks: hand-made
        # cancel-and-gather cleanup could leak a stray CancelledError when the server shut the
        # connection down at the same moment, which failed CI about one run in ten.
        async with anyio.create_task_group() as group:
            group.start_soon(send, group)
            group.start_soon(wait_for_disconnect, group)

    @app.get("/api/video")
    async def video() -> StreamingResponse:
        """Annotated video as MJPEG: a stream of JPEGs that an <img> tag can play."""

        async def frames() -> AsyncIterator[bytes]:
            async for event in session.events():
                if isinstance(event, Update):
                    header = b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
                    yield header + event.preview_jpeg + b"\r\n"

        return StreamingResponse(frames(), media_type="multipart/x-mixed-replace; boundary=frame")

    if site is not None:  # last, so the /api routes above take precedence
        app.mount("/", StaticFiles(directory=site, html=True), name="site")
    return app
