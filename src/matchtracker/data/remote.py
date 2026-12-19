"""Read individual clips out of SoccerNet's multi-GB zips without downloading them whole.

A zip keeps its file index at the end. Over HTTP range requests we fetch that index, then
only the byte ranges of the files we want.
"""

import re
import zipfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import cv2
import numpy as np
from huggingface_hub import HfFileSystem, hf_hub_download
from numpy.typing import NDArray

_MEMBER = re.compile(r"^(SNGS-\d{3})/(Labels-GameState\.json|img1/\d{6}\.jpg)$")
_BLOCK_BYTES = 2**20


def clip_of(member: str) -> str | None:
    """Clip name if ``member`` is a file we expect, else None.

    The strict pattern also blocks "zip slip", where an archive entry such as ``../../x``
    writes outside the target folder.
    """
    match = _MEMBER.match(member)
    return match.group(1) if match else None


@contextmanager
def open_split(repo: str, split: str) -> Iterator[zipfile.ZipFile]:
    path = f"datasets/{repo}/{split}.zip"
    with HfFileSystem().open(path, "rb", block_size=_BLOCK_BYTES) as f, zipfile.ZipFile(f) as z:
        yield z


@contextmanager
def download_split(repo: str, split: str, folder: Path) -> Iterator[zipfile.ZipFile]:
    """Download a split's zip, then delete it so only one is ever on disk."""
    path = Path(hf_hub_download(repo, f"{split}.zip", repo_type="dataset", local_dir=folder))
    try:
        with zipfile.ZipFile(path) as archive:
            yield archive
    finally:
        path.unlink(missing_ok=True)


def decode_jpeg(data: bytes) -> NDArray[np.uint8]:
    """A colour image (blue, green, red) from JPEG bytes; raises if they are not one."""
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("could not decode a frame")
    return np.asarray(image, np.uint8)
