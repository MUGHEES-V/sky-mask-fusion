"""From a photo to a sky mask at full size."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import cv2
import numpy as np

from .fuse import Settings, fuse
from .guided import guided_filter
from .refine import fit


@dataclass
class Masks:
    coarse: np.ndarray           # the network's answer, enlarged to the photo
    refined: np.ndarray | None   # the colour model's answer; None when there was too little to learn from
    alpha: np.ndarray            # the joined mask: 1 is sky, 0 is not, in between is a mix of the two

    @property
    def sky_share(self) -> float:
        return float(self.alpha.mean())


def grey(rgb: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0


def enlarge(small: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    return np.clip(cv2.resize(small, (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR), 0.0, 1.0)


def join(rgb: np.ndarray, small: np.ndarray, settings: Settings) -> Masks:
    """Everything after the network. `small` is the coarse mask at the network's own size."""
    coarse = enlarge(small, rgb.shape[:2])
    colour = fit(rgb, coarse, settings.position)
    if colour is None:            # no sky, or nothing but sky: the coarse mask is all there is
        return Masks(coarse, None, coarse)
    refined = colour(rgb)
    alpha = fuse(coarse, refined, settings)
    radius = round(settings.guided * min(coarse.shape))
    if radius > 0:
        alpha = guided_filter(grey(rgb), alpha, radius, shrink=max(1, radius // 4))
    return Masks(coarse, refined, alpha)


def sky_mask(rgb: np.ndarray, model: Callable[[np.ndarray], np.ndarray], settings: Settings | None = None) -> Masks:
    """`model` takes the RGB photo and returns a coarse mask of any size, 0 to 1 (see model.SkyModel)."""
    return join(rgb, model(rgb), settings or Settings())
