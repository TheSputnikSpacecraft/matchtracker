"""Start the server: uv run --extra vision python -m matchtracker.api"""

import uvicorn

from matchtracker.api.app import create_app
from matchtracker.config import load_settings

if __name__ == "__main__":
    # 127.0.0.1 keeps it private to this computer; there is no login.
    # The video stream never ends by itself, so give Ctrl+C a time limit.
    app = create_app(load_settings())
    uvicorn.run(app, host="127.0.0.1", port=8000, timeout_graceful_shutdown=3)
