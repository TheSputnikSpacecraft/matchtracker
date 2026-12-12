"""Start the server: uv run --extra vision python -m matchtracker.api [--weights PATH]"""

import argparse
from pathlib import Path

import uvicorn

from matchtracker.api.app import create_app
from matchtracker.config import load_settings

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, help="detector weights (default: the config's)")
    args = parser.parse_args()
    settings = load_settings()
    if args.weights is not None:
        detection = settings.detection.model_copy(update={"weights": args.weights})
        settings = settings.model_copy(update={"detection": detection})
    # 127.0.0.1 keeps it private to this computer; there is no login.
    # The video stream never ends by itself, so give Ctrl+C a time limit.
    uvicorn.run(create_app(settings), host="127.0.0.1", port=8000, timeout_graceful_shutdown=3)
