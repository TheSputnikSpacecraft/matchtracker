"""Start the server: uv run --extra vision python -m matchtracker.api [--weights PATH]"""

import argparse
from pathlib import Path

import uvicorn

from matchtracker.api.app import create_app
from matchtracker.config import load_settings

SITE = Path("frontend/dist")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, help="detector weights (default: the config's)")
    parser.add_argument("--device", choices=["cpu", "xpu", "npu"], help="default: the config's")
    # 127.0.0.1 keeps it private to this computer; there is no login. Docker passes 0.0.0.0,
    # and its port mapping decides who can reach it.
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    settings = load_settings()
    update = {"weights": args.weights} if args.weights else {}
    update |= {"device": args.device} if args.device else {}
    settings = settings.model_copy(
        update={"detection": settings.detection.model_copy(update=update)}
    )
    site = SITE if (SITE / "index.html").is_file() else None  # built by: cd frontend; npm run build
    # The video stream never ends by itself, so give Ctrl+C a time limit.
    uvicorn.run(
        create_app(settings, site=site),
        host=args.host,
        port=args.port,
        timeout_graceful_shutdown=3,
    )
