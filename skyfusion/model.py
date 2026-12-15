"""The coarse stage: a public sky segmentation network (U-2-Net trained on sky) run through ONNX Runtime.

The network sees the whole photo at 320 x 320 and returns, for every one of those pixels, how sure it is that it
is sky, from 0 to 1. The example script published with the model stretches each answer to fill 0 to 1. That is
left out here: in a photo with no sky it would turn the least unlikely pixels into certain sky.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

SIDE = 320
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
SPREAD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def prepare(rgb: np.ndarray) -> np.ndarray:
    """An RGB uint8 photo to the network's input: 1 x 3 x 320 x 320, float32."""
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError("the photo must be an 8-bit RGB array of shape (height, width, 3)")
    shrinking = min(rgb.shape[:2]) > SIDE
    small = cv2.resize(rgb, (SIDE, SIDE), interpolation=cv2.INTER_AREA if shrinking else cv2.INTER_LINEAR)
    x = (small.astype(np.float32) / 255.0 - MEAN) / SPREAD
    return x.transpose(2, 0, 1)[None]


class SkyModel:
    def __init__(self, path: str | Path, threads: int | None = None):
        import onnxruntime as ort  # imported here so that the fusion works, and is tested, without it
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"model file not found: {path}")
        options = ort.SessionOptions()
        if threads:
            options.intra_op_num_threads = threads
        self.session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        self.input = self.session.get_inputs()[0].name
        self.output = self.session.get_outputs()[0].name

    def __call__(self, rgb: np.ndarray) -> np.ndarray:
        """The coarse mask, 320 x 320, float32, 0 to 1."""
        out = self.session.run([self.output], {self.input: prepare(rgb)})[0]
        return np.clip(out[0, 0].astype(np.float32), 0.0, 1.0)
