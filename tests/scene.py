"""A drawn house under a drawn sky, with the exact mask known. No photo and no network is needed to test the rest."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Scene:
    rgb: np.ndarray       # the photo, uint8
    sky: np.ndarray       # how much of each pixel is sky, 0 to 1
    coarse: np.ndarray    # what a 48-pixel network would say: the house is right, the thin branches are lost
    window: np.ndarray    # a window that reflects the sky: the same colours as the sky itself
    old: np.ndarray       # the sky alone, float
    front: np.ndarray     # everything in front of it, float


def scene(height: int = 360, width: int = 480, seed: int = 0) -> Scene:
    rng = np.random.default_rng(seed)
    y = np.linspace(0, 1, height)[:, None, None]
    old = np.broadcast_to(np.array([120, 170, 225]) + y * np.array([60, 40, 15]), (height, width, 3)) + rng.normal(0, 1.5, (height, width, 3))
    front = np.broadcast_to(np.array([120.0, 78, 60]), (height, width, 3)) + rng.normal(0, 9, (height, width, 3))
    top = int(height * 0.55)
    window = np.zeros((height, width), bool)
    y0, y1, x0, x1 = int(height * 0.68), int(height * 0.80), int(width * 0.4), int(width * 0.52)
    window[y0:y1, x0:x1] = True
    front[y0:y1, x0:x1] = old[int(height * 0.2):int(height * 0.2) + y1 - y0, x0:x1]
    over = 4          # drawn four times too large and shrunk, so edges are true mixes
    cover = np.zeros((height * over, width * over), np.uint8)
    cover[top * over:] = 255
    for k in range(9):      # branches two to three pixels wide that reach up into the sky
        x = int(width * over * (0.1 + 0.09 * k))
        cv2.line(cover, (x, top * over), (x + 60 * over // 2, int(top * 0.35) * over), 255, 2 * over + k % 2 * over)
    cover = cv2.resize(cover, (width, height), interpolation=cv2.INTER_AREA).astype(np.float64) / 255
    rgb = np.clip(np.rint(cover[..., None] * front + (1 - cover[..., None]) * old), 0, 255).astype(np.uint8)
    coarse = np.zeros((height, width), np.float32)
    coarse[:top] = 1.0
    small = cv2.resize(coarse, (64, 48), interpolation=cv2.INTER_AREA)
    return Scene(rgb, 1 - cover, small, window, old, front)
