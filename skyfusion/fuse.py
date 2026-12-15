"""Joining the coarse mask and the refinement.

The rule: the refinement is trusted only where the coarse mask agrees that there may be sky. The coarse network
has seen the whole photo and knows a window from the sky; the refinement has seen only colours but at full size.
Inside the area where the coarse mask gives sky a chance, the refinement decides, as far as it is sure. Outside
it, the refinement has no say, whatever it claims.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class Settings:
    agree: float = 0.1         # the coarse mask must give sky at least this chance
    grow: float = 0.0          # widen that area by this share of the photo's shorter side
    position: bool = False     # the refinement also knows the height in the photo
    levels: float = 0.0        # the refinement's answers this close to 0 or 1 become 0 or 1; 0 leaves them as they are
    guided: float = 0.0        # radius of the final guided filter, as a share of the shorter side; 0 leaves it out
    rule: bool = True          # False trusts the refinement everywhere; only the comparison uses it

    def to_dict(self) -> dict:
        return asdict(self)


def agreement(coarse: np.ndarray, settings: Settings) -> np.ndarray:
    """Where the refinement may speak."""
    area = coarse >= settings.agree
    px = round(settings.grow * min(coarse.shape))
    if px > 0:
        # distances rather than a large kernel: the cost does not grow with the radius
        far = cv2.distanceTransform((~area).astype(np.uint8), cv2.DIST_L2, 5)
        area = far <= px
    return area


def stretch(refined: np.ndarray, levels: float) -> np.ndarray:
    """Near-certain answers made certain. The colour model rarely says 1.0, and a sky at 0.96 everywhere would leave
    four per cent of the old clouds in the new picture."""
    return np.clip((refined - levels) / (1.0 - 2.0 * levels), 0.0, 1.0)


def fuse(coarse: np.ndarray, refined: np.ndarray, settings: Settings) -> np.ndarray:
    """Both masks at full size, 0 to 1. Returns the joined mask, float32, 0 to 1."""
    if coarse.shape != refined.shape:
        raise ValueError("the two masks must have the same shape")
    if settings.levels > 0:
        refined = stretch(refined, settings.levels)
    sure = np.abs(2.0 * refined - 1.0)              # 0 when the refinement is guessing, 1 when it is certain
    joined = sure * refined + (1.0 - sure) * coarse
    if settings.rule:
        joined = np.where(agreement(coarse, settings), joined, coarse)
    return joined.astype(np.float32)
