"""The guided filter (He, Sun and Tang) in its fast form: it makes a mask follow the edges of the photo.

The linear model is fitted on a small copy of the photo and only the result is brought to full size, so the cost
hardly depends on the radius and a 24-megapixel photo is no problem.
"""
from __future__ import annotations

import cv2
import numpy as np


def guided_filter(guide: np.ndarray, mask: np.ndarray, radius: int, eps: float = 1e-3, shrink: int = 1) -> np.ndarray:
    """`guide` is a grey picture and `mask` the map to filter, both float 0 to 1 with the same shape."""
    if guide.shape != mask.shape:
        raise ValueError("the guide and the mask must have the same shape")
    if radius < 1:
        return mask.astype(np.float32)
    h, w = mask.shape
    guide = guide.astype(np.float32)
    mask = mask.astype(np.float32)
    shrink = max(1, min(int(shrink), radius))
    if shrink > 1:
        size = (max(1, w // shrink), max(1, h // shrink))
        g, m = (cv2.resize(a, size, interpolation=cv2.INTER_AREA) for a in (guide, mask))
        r = max(1, round(radius / shrink))
    else:
        g, m, r = guide, mask, radius

    def mean(a: np.ndarray) -> np.ndarray:
        return cv2.blur(a, (2 * r + 1, 2 * r + 1), borderType=cv2.BORDER_REFLECT)

    g, m = g.astype(np.float64), m.astype(np.float64)
    mg, mm = mean(g), mean(m)
    a = (mean(g * m) - mg * mm) / (mean(g * g) - mg * mg + eps)
    b = mm - a * mg
    a, b = mean(a).astype(np.float32), mean(b).astype(np.float32)
    if shrink > 1:
        a, b = (cv2.resize(x, (w, h), interpolation=cv2.INTER_LINEAR) for x in (a, b))
    return np.clip(a * guide + b, 0.0, 1.0)
