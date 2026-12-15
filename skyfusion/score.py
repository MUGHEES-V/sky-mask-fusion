"""Counting what a mask got right, on pictures with labels.

The labels are outlines drawn by hand. A tree is one solid shape, sky between its branches included, so sky found
there counts as a mistake in the figures for vegetation. Unlabelled pixels are left out of every count.
"""
from __future__ import annotations

import numpy as np

UNLABELLED, OTHER, SKY, WINDOW, BUILDING, VEGETATION = 0, 1, 2, 3, 4, 5
VISIBLE = 0.02       # a photo has a visible window error when more than this share of its window pixels is called sky


def count(alpha: np.ndarray, labels: np.ndarray) -> dict:
    m = alpha > 0.5
    known, sky = labels != UNLABELLED, labels == SKY
    out = {"both": int((m & sky).sum()), "either": int(((m | sky) & known).sum()), "sky": int(sky.sum()), "labelled": int(known.sum())}
    for name, value in (("window", WINDOW), ("building", BUILDING), ("vegetation", VEGETATION)):
        here = labels == value
        out[name] = int(here.sum())
        out[name + "_as_sky"] = int((m & here).sum())
    return out


def total(counts: list[dict]) -> dict:
    """Pooled over pixels of all pictures, and the number of pictures with a visible window error."""
    s = {k: sum(c[k] for c in counts) for k in counts[0]}
    share = lambda k: s[k + "_as_sky"] / s[k] if s[k] else 0.0
    with_windows = [c for c in counts if c["window"] > 0]
    return {"pictures": len(counts), "iou": s["both"] / max(1, s["either"]), "sky_missed": 1 - s["both"] / max(1, s["sky"]),
            "window_as_sky": share("window"), "building_as_sky": share("building"), "vegetation_as_sky": share("vegetation"),
            "pictures_with_windows": len(with_windows),
            "pictures_with_visible_window_error": sum(1 for c in with_windows if c["window_as_sky"] / c["window"] > VISIBLE)}
