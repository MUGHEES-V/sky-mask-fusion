"""Scoring a mask, and a replaced sky, against branches whose exact cover is known."""
from __future__ import annotations

import cv2
import numpy as np

NEAR = 0.005      # pixels within this share of the photo's shorter side from a branch are scored


def near(cover: np.ndarray, shorter: int) -> np.ndarray:
    return cv2.distanceTransform((cover <= 0).astype(np.uint8), cv2.DIST_L2, 5) <= NEAR * shorter


def alpha_error(alpha: np.ndarray, cover: np.ndarray, zone: np.ndarray) -> float:
    """Mean absolute error of the mask near the branches, 0 to 1. `alpha` is cut to the drawn piece."""
    return float(np.abs(alpha - (1.0 - cover))[zone].mean())


def picture_error(out: np.ndarray, new: np.ndarray, cover: np.ndarray, front: np.ndarray, zone: np.ndarray) -> float:
    """Mean absolute error of the replaced picture near the branches, in 8-bit levels."""
    truth = cover[..., None] * front + (1.0 - cover[..., None]) * new.astype(np.float32)
    return float(np.abs(out.astype(np.float32) - truth)[zone].mean())
