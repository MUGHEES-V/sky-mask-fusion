"""Reading the labelled pictures and drawing branches over real skies. Shared by the tools."""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.append(str(Path(__file__).resolve().parent.parent))      # last, so that an installed or copied package wins

from skyfusion.score import BUILDING, OTHER, SKY, UNLABELLED, VEGETATION, WINDOW  # noqa: E402

LABELMEFACADE = {(0, 0, 0): UNLABELLED, (128, 0, 0): BUILDING, (0, 128, 128): SKY, (0, 0, 128): WINDOW, (0, 128, 0): VEGETATION}


def read_rgb(path: Path) -> np.ndarray:
    data = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if data is None:
        raise OSError(f"cannot read {path}")
    return np.ascontiguousarray(data[:, :, ::-1])


def to_labels(colours: np.ndarray, table: dict) -> np.ndarray:
    code = colours.astype(np.int64) @ np.array([65536, 256, 1])
    out = np.full(code.shape, OTHER, dtype=np.uint8)
    for (r, g, b), value in table.items():
        out[code == r * 65536 + g * 256 + b] = value
    return out


def labelmefacade(root: Path, part: str) -> list[tuple[str, Path, Path]]:
    lines = [Path(line.strip()).name for line in (root / f"{part}.txt").read_text(encoding="utf-8").splitlines() if line.strip()]
    return [(n, root / "images" / n, root / "labels" / (Path(n).stem + ".png")) for n in lines]


# ---------- branches drawn over real skies: the one test here with an exact answer at full size ----------

# photo -> the part of it that is nothing but sky, as shares of width and height (x0, y0, x1, y1), chosen by eye
DRAWN = {
    "tune": {"grey-a": (0.02, 0.0, 0.98, 0.14), "house-d": (0.03, 0.0, 0.62, 0.20), "sky-a": (0.0, 0.0, 1.0, 0.18)},
    "test": {"grey-b": (0.0, 0.0, 0.55, 0.28), "plate-a": (0.0, 0.0, 0.40, 0.13), "plate-b": (0.0, 0.0, 0.30, 0.24)},
}


def _twig(canvas: np.ndarray, rng: np.random.Generator, x: float, y: float, angle: float, width: float, length: float, depth: int) -> None:
    steps = 7
    for i in range(steps):
        nx, ny = x + np.cos(angle) * length / steps, y + np.sin(angle) * length / steps
        w = max(1.0, width * (1 - 0.6 * i / steps))
        cv2.line(canvas, (int(x), int(y)), (int(nx), int(ny)), 255, int(round(w)), cv2.LINE_8)
        if depth > 0 and i >= 1:
            for side in (-1, 1):
                if rng.random() < 0.75:
                    _twig(canvas, rng, nx, ny, angle + side * rng.uniform(0.4, 1.0), w * 0.55, length * rng.uniform(0.35, 0.6), depth - 1)
        x, y, angle = nx, ny, angle + rng.normal(0, 0.12)


def branches(height: int, width: int, rng: np.random.Generator, shorter: int) -> np.ndarray:
    """How much of each pixel is covered by branches, 0 to 1. Drawn four times too large and shrunk."""
    over = 4
    canvas = np.zeros((height * over, width * over), dtype=np.uint8)
    for _ in range(3):
        from_top = rng.random() < 0.6
        x = rng.uniform(0.1, 0.9) * width if from_top else (0 if rng.random() < 0.5 else width)
        y = 0 if from_top else rng.uniform(0.1, 0.6) * height
        angle = np.pi / 2 + rng.uniform(-0.6, 0.6) if from_top else (0.2 if x == 0 else np.pi - 0.2) + rng.uniform(-0.3, 0.3)
        _twig(canvas, rng, x * over, y * over, angle, rng.uniform(0.004, 0.007) * shorter * over, rng.uniform(0.5, 0.9) * height * over, 3)
    return cv2.resize(canvas, (width, height), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0


def with_branches(rgb: np.ndarray, part: tuple[float, float, float, float], rng: np.random.Generator):
    """The photo with branches drawn over a piece of its sky. Returns it, the covered share of every pixel of that
    piece, the colour of the branches, and the piece as (x0, y0, x1, y1)."""
    h, w = rgb.shape[:2]
    x0, y0, x1, y1 = round(part[0] * w), round(part[1] * h), round(part[2] * w), round(part[3] * h)
    cover = branches(y1 - y0, x1 - x0, rng, min(h, w))
    base = np.array([[70, 58, 45], [48, 46, 40], [60, 72, 38], [92, 84, 74]][int(rng.integers(4))], dtype=np.float32)
    front = np.clip(base + rng.normal(0, 7, size=(*cover.shape, 3)), 0, 255).astype(np.float32)
    out = rgb.copy()
    piece = out[y0:y1, x0:x1].astype(np.float32)
    out[y0:y1, x0:x1] = np.rint(cover[..., None] * front + (1 - cover[..., None]) * piece).astype(np.uint8)
    return out, cover, front, (x0, y0, x1, y1)
