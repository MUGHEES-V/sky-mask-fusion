"""Putting a new sky behind the photo.

A pixel at the edge of a branch is a mix: part branch, part old sky. Blending the new sky over it keeps the old
grey in the mix, and every branch gets a pale outline. So the old sky's colour is first worked out around each such
pixel and taken out of the mix, and the new sky is put in its place.
"""
from __future__ import annotations

import cv2
import numpy as np


def horizon_row(alpha: np.ndarray, share: float = 0.01) -> int:
    """The lowest row in which at least `share` of the pixels are sky. The new sky's lower edge is put there."""
    rows = np.flatnonzero((alpha > 0.5).mean(axis=1) >= share)
    return int(rows[-1]) + 1 if len(rows) else 0


def place_sky(sky: np.ndarray, width: int, height: int, horizon: int) -> np.ndarray:
    """The sky picture scaled to cover the photo from its top to the horizon, keeping its shape.

    It is centred sideways and cut at the top, so its lower edge, where the real horizon was, meets the photo's.
    Below the horizon its last row is repeated; the mask is zero there, or nearly.
    """
    horizon = max(1, min(height, horizon))
    scale = max(width / sky.shape[1], horizon / sky.shape[0])
    w, h = max(width, round(sky.shape[1] * scale)), max(horizon, round(sky.shape[0] * scale))
    big = cv2.resize(sky, (w, h), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    left = (w - width) // 2
    top = big[h - horizon:h, left:left + width]
    if horizon == height:
        return np.ascontiguousarray(top)
    return np.concatenate([top, np.repeat(top[-1:], height - horizon, axis=0)], axis=0)


def old_sky_colour(rgb: np.ndarray, alpha: np.ndarray, radius: int) -> tuple[np.ndarray, np.ndarray]:
    """The average colour of the certain sky near every pixel, and where there was any to average."""
    sure = (alpha > 0.98).astype(np.float32)
    k = (2 * radius + 1, 2 * radius + 1)
    weight = cv2.blur(sure, k, borderType=cv2.BORDER_REFLECT)
    total = cv2.blur(rgb.astype(np.float32) * sure[..., None], k, borderType=cv2.BORDER_REFLECT)
    known = weight > 1e-4
    return total / np.maximum(weight, 1e-4)[..., None], known


def replace_sky(rgb: np.ndarray, alpha: np.ndarray, sky: np.ndarray, clean_edges: bool = True,
                horizon: int | None = None, radius: int | None = None) -> np.ndarray:
    """The photo with `sky` behind it. Pixels where the mask is exactly zero come back unchanged."""
    if rgb.shape[:2] != alpha.shape:
        raise ValueError("the photo and the mask must have the same height and width")
    h, w = alpha.shape
    if not (alpha > 0).any():
        return rgb.copy()
    new = place_sky(sky, w, h, horizon if horizon is not None else horizon_row(alpha)).astype(np.float32)
    a = alpha[..., None].astype(np.float32)
    photo = rgb.astype(np.float32)
    if clean_edges:
        old, known = old_sky_colour(rgb, alpha, radius or max(4, round(0.01 * min(h, w))))
        # photo = a * old + (1 - a) * front, so (1 - a) * front = photo - a * old
        front = np.clip(photo - a * old, 0.0, 255.0 * (1.0 - a))
        front = np.where(known[..., None], front, (1.0 - a) * photo)
    else:
        front = (1.0 - a) * photo
    out = np.clip(np.rint(a * new + front), 0, 255).astype(np.uint8)
    return np.where(alpha[..., None] > 0, out, rgb)
