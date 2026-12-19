"""Improved method: describe each crop with SigLIP, a pretrained image model.

SigLIP was trained to match images with captions, so its vectors capture what a picture
shows (kit colour, pattern, shorts and socks) rather than raw pixel values.
"""

from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from matchtracker.config import TeamSettings


class SiglipEmbedder:
    def __init__(self, settings: TeamSettings, device: str = "cpu") -> None:
        # Imported here so the API and tests load without PyTorch installed.
        import torch
        from transformers import AutoImageProcessor, SiglipVisionModel

        self._torch: Any = torch
        self._processor = AutoImageProcessor.from_pretrained(settings.embedding_model)
        self._model = SiglipVisionModel.from_pretrained(settings.embedding_model).to(device).eval()
        self._device, self._batch = device, settings.embedding_batch

    def __call__(self, crops: list[NDArray[np.uint8]]) -> NDArray[np.float64]:
        """One unit-length vector per crop (N x D)."""
        out = []
        for start in range(0, len(crops), self._batch):
            rgb = [cv2.cvtColor(c, cv2.COLOR_BGR2RGB) for c in crops[start : start + self._batch]]
            inputs = self._processor(images=rgb, return_tensors="pt").to(self._device)
            with self._torch.inference_mode():
                vectors = self._model(**inputs).pooler_output
            out.append(vectors.float().cpu().numpy())
        if not out:
            return np.zeros((0, 0))
        table = np.concatenate(out).astype(np.float64)
        return table / np.linalg.norm(table, axis=1, keepdims=True)
