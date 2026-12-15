"""The refinement stage: what does sky look like in this one photo?

The coarse mask is right about most of the photo. Its confident pixels, sky and not sky, train a small classifier
on colour, and that classifier is then asked about every pixel at full size. It sees the gap between two branches
that a 320-pixel mask cannot hold. It also calls a window sky when the window reflects the sky, because the colour
is the same. That is why its answer is never used alone: see fuse.py.

This stage was designed for this repo. It needs no second network and no training data.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

SURE_SKY, SURE_NOT = 0.95, 0.05
SAMPLES = 4000        # training pixels per class
MIN_SAMPLES = 200     # below this there is nothing to learn from
ROWS_AT_ONCE = 256


@dataclass
class ColourModel:
    weights: np.ndarray
    mean: np.ndarray
    spread: np.ndarray
    position: bool

    def __call__(self, rgb: np.ndarray) -> np.ndarray:
        """How much each pixel looks like this photo's sky, 0 to 1."""
        h, w = rgb.shape[:2]
        out = np.empty((h, w), dtype=np.float32)
        for y in range(0, h, ROWS_AT_ONCE):
            rows = rgb[y:y + ROWS_AT_ONCE]
            f = features(rows, y, h, self.position)
            z = ((f - self.mean) / self.spread) @ self.weights[:-1] + self.weights[-1]
            out[y:y + ROWS_AT_ONCE] = 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))
        return out


def features(rows: np.ndarray, first_row: int, height: int, position: bool) -> np.ndarray:
    """Colour in CIELAB with its squares and products and, if asked for, the height in the photo."""
    lab = cv2.cvtColor(rows.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
    l, a, b = lab[..., 0] / 50.0, lab[..., 1] / 30.0, lab[..., 2] / 30.0
    parts = [l, a, b, l * l, a * a, b * b, l * a, l * b, a * b]
    if position:
        y = ((np.arange(rows.shape[0], dtype=np.float32) + first_row + 0.5) / height)[:, None]
        y = np.broadcast_to(y, l.shape)
        parts += [y, y * l, y * b]
    return np.stack(parts, axis=-1).astype(np.float32)


def fit(rgb: np.ndarray, coarse: np.ndarray, position: bool = False, ridge: float = 1.0, seed: int = 0) -> ColourModel | None:
    """Fit the colour model to the confident pixels of the coarse mask (full size). None when there are too few."""
    small = min(1.0, 1200 / max(coarse.shape))
    if small < 1.0:     # training pixels are picked from a smaller copy; a photo has far more than are needed
        size = (round(coarse.shape[1] * small), round(coarse.shape[0] * small))
        rgb = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
        coarse = cv2.resize(coarse, size, interpolation=cv2.INTER_AREA)
    sky, rest = np.flatnonzero(coarse.ravel() > SURE_SKY), np.flatnonzero(coarse.ravel() < SURE_NOT)
    if min(len(sky), len(rest)) < MIN_SAMPLES:
        return None
    rng = np.random.default_rng(seed)
    pick = np.concatenate([rng.choice(s, min(SAMPLES, len(s)), replace=False) for s in (sky, rest)])
    y = (coarse.ravel()[pick] > 0.5).astype(np.float64)
    f = features(rgb, 0, rgb.shape[0], position)
    x = f.reshape(-1, f.shape[-1])[pick].astype(np.float64)
    mean, spread = x.mean(axis=0), x.std(axis=0) + 1e-6
    x = np.column_stack([(x - mean) / spread, np.ones(len(x))])
    weights = np.zeros(x.shape[1])
    penalty = np.eye(x.shape[1]) * ridge
    penalty[-1, -1] = 1e-6
    for _ in range(25):       # Newton's method on the ridge-penalised logistic loss
        p = 1.0 / (1.0 + np.exp(-np.clip(x @ weights, -30, 30)))
        step = np.linalg.solve(x.T @ (x * (p * (1 - p) + 1e-6)[:, None]) + penalty, x.T @ (y - p) - penalty @ weights)
        weights += step
        if np.abs(step).max() < 1e-6:
            break
    return ColourModel(weights.astype(np.float32), mean.astype(np.float32), spread.astype(np.float32), position)
