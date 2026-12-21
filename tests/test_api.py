import threading
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from matchtracker.api.app import create_app
from matchtracker.config import load_settings
from matchtracker.engine.messages import (
    FrameMessage,
    HelloMessage,
    Person,
    Point,
    StageTimes,
    StatusMessage,
)
from matchtracker.engine.pipeline import Update

SETTINGS = load_settings(Path(__file__).parents[1] / "configs" / "default.yaml")
START = {"match": "117093"}


def make_update(frame):
    message = FrameMessage(
        frame=frame,
        video_time_s=frame / 25,
        people=[Person(id=7, role="referee", team=None, x=1.5, y=-2)],
        ball=Point(x=0, y=0),
        times_ms=StageTimes(read=1, detect=2, track=3, map=4, preview=5, total=15),
    )
    return Update(message, b"jpeg", {})


class FakePipeline:
    """Yields frames until released, so tests control the timing."""

    def __init__(self, error=None):
        self.release = threading.Event()
        self.error = error

    def __call__(self, match):
        if self.error:
            raise self.error
        while not self.release.wait(0.01):
            yield make_update(0)


@pytest.fixture
def pipeline():
    return FakePipeline()


@pytest.fixture
def client(pipeline):
    with TestClient(create_app(SETTINGS, pipeline)) as test_client:
        yield test_client
        pipeline.release.set()


def wait_for_state(client, state):
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        if client.get("/api/session").json()["state"] == state:
            return
        time.sleep(0.01)
    pytest.fail(f"never became {state}")


def test_stream_matches_the_schema(client):
    with client.websocket_connect("/api/stream") as socket:
        hello = HelloMessage.model_validate_json(socket.receive_text())
        assert (hello.pitch_length_m, hello.pitch_width_m) == (105, 68)
        assert StatusMessage.model_validate_json(socket.receive_text()).state == "idle"

        assert client.post("/api/session", json=START).status_code == 201
        assert StatusMessage.model_validate_json(socket.receive_text()).state == "running"
        frame = FrameMessage.model_validate_json(socket.receive_text())
        assert (frame.people[0].id, frame.people[0].role) == (7, "referee")


def test_late_viewer_is_told_the_current_status(client):
    client.post("/api/session", json=START)
    with client.websocket_connect("/api/stream") as socket:
        socket.receive_text()
        assert StatusMessage.model_validate_json(socket.receive_text()).state == "running"


def test_second_session_is_refused(client):
    client.post("/api/session", json=START)
    assert client.post("/api/session", json=START).status_code == 409


def test_stop_then_start_again(client):
    client.post("/api/session", json=START)
    assert client.delete("/api/session").json()["state"] == "idle"
    assert client.post("/api/session", json=START).status_code == 201


def test_end_of_video(client, pipeline):
    client.post("/api/session", json=START)
    pipeline.release.set()
    wait_for_state(client, "finished")


def test_pipeline_error_is_reported_without_leaking_details():
    app = create_app(SETTINGS, FakePipeline(error=RuntimeError("secret C:/path")))
    with TestClient(app) as client:
        client.post("/api/session", json=START)
        wait_for_state(client, "failed")
        assert "secret" not in client.get("/api/session").text


@pytest.mark.parametrize("match", ["../../etc", "abc", "", "1" * 13])
def test_bad_match_id_is_rejected(client, match):
    assert client.post("/api/session", json={"match": match}).status_code == 422


def test_match_that_is_not_downloaded_is_404():
    with TestClient(create_app(SETTINGS)) as client:
        assert client.post("/api/session", json={"match": "999"}).status_code == 404


def test_site_is_served_beside_the_api(tmp_path):
    (tmp_path / "index.html").write_text("<h1>site</h1>", encoding="utf-8")
    with TestClient(create_app(SETTINGS, FakePipeline(), site=tmp_path)) as client:
        assert client.get("/").text == "<h1>site</h1>"
        assert client.get("/api/session").json()["state"] == "idle"  # the API still wins
