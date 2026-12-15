"""Make the pictures in media/ from the photos in tools/photos.json.

    python tools/demo.py --model weights/skyseg.onnx --photos photos
"""
from __future__ import annotations

import argparse
from dataclasses import replace as change
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import _data
from skyfusion.frozen import SETTINGS
from skyfusion.mask import join
from skyfusion.model import SkyModel
from skyfusion.replace import horizon_row, replace_sky

ROOT = Path(__file__).resolve().parent.parent
PAPER, INK, GAP, STRIP = (255, 255, 255), (30, 30, 30), 12, 40


def font(size: int):
    return ImageFont.load_default(size)


def to_grey(mask: np.ndarray) -> np.ndarray:
    return np.repeat(np.rint(mask * 255).astype(np.uint8)[..., None], 3, axis=2)


def fit(a: np.ndarray, width: int) -> np.ndarray:
    height = round(a.shape[0] * width / a.shape[1])
    return cv2.resize(a, (width, height), interpolation=cv2.INTER_AREA if width < a.shape[1] else cv2.INTER_NEAREST)


def sheet(rows: list[list[tuple[str, np.ndarray]]], width: int, path: Path, quality: int = 88) -> None:
    """Rows of captioned pictures, every picture `width` wide."""
    rows = [[(text, fit(a, width)) for text, a in row] for row in rows]
    heights = [max(a.shape[0] for _, a in row) + STRIP for row in rows]
    columns = max(len(r) for r in rows)
    page = Image.new("RGB", (columns * width + (columns - 1) * GAP, sum(heights) + GAP * (len(rows) - 1)), PAPER)
    draw, y = ImageDraw.Draw(page), 0
    for row, h in zip(rows, heights):
        for n, (text, a) in enumerate(row):
            x = n * (width + GAP)
            draw.text((x + 2, y + 8), text, fill=INK, font=font(21))
            page.paste(Image.fromarray(a), (x, y + STRIP))
        y += h + GAP
    path.parent.mkdir(exist_ok=True)
    page.save(path, quality=quality, optimize=True)
    print(path.name, page.size, f"{path.stat().st_size / 1e3:.0f} kB")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--photos", required=True)
    args = ap.parse_args()
    model, root = SkyModel(args.model), Path(args.photos)
    photo = lambda name: _data.read_rgb(root / f"{name}.jpg")
    source = photo("sky-a")
    sky = source[:round(source.shape[0] * 0.28)]

    rows = []
    for name in ("grey-b", "grey-a"):
        rgb = photo(name)
        m = join(rgb, model(rgb), SETTINGS)
        rows.append([("Photo", rgb), ("Sky mask", to_grey(m.alpha)), ("New sky", replace_sky(rgb, m.alpha, sky))])
        print(name, f"sky {100 * m.sky_share:.1f}%")
    sheet(rows, 620, ROOT / "media" / "replaced.jpg")

    rgb, cover, _, (x0, y0, x1, y1) = _data.with_branches(photo("grey-b"), _data.DRAWN["test"]["grey-b"], np.random.default_rng(101))
    m = join(rgb, model(rgb), SETTINGS)
    horizon = horizon_row(m.alpha)
    old = replace_sky(rgb, m.coarse, sky, clean_edges=False, horizon=horizon)
    new = replace_sky(rgb, m.alpha, sky, horizon=horizon)
    side = min(420, y1 - y0)
    # the window of this size with the most half-covered pixels
    edge = cv2.boxFilter(((cover > 0.1) & (cover < 0.9)).astype(np.float32), -1, (side, side), normalize=False, anchor=(0, 0), borderType=cv2.BORDER_CONSTANT)
    edge = edge[:cover.shape[0] - side + 1, :cover.shape[1] - side + 1]
    v, u = np.unravel_index(int(edge.argmax()), edge.shape)
    cut = np.s_[y0 + v:y0 + v + side, x0 + u:x0 + u + side]
    exact = to_grey(1 - cover[v:v + side, u:u + side])
    sheet([[("Photo, branches drawn in", rgb[cut]), ("Mask, network alone", to_grey(m.coarse[cut])), ("Mask, joined", to_grey(m.alpha[cut]))],
           [("The exact mask", exact), ("New sky, network alone", old[cut]), ("New sky, joined, edges cleaned", new[cut])]],
          420, ROOT / "media" / "branches.jpg")

    best = None
    for name in ("house-d", "plate-a", "plate-b", "grey-a", "grey-b"):
        rgb = photo(name)
        small = model(rgb)
        fused, free = join(rgb, small, SETTINGS), join(rgb, small, change(SETTINGS, rule=False))
        wrong = float(((free.alpha > 0.5) & (fused.alpha <= 0.5)).mean())
        print(f"{name}: {100 * wrong:.2f}% of the photo is called sky by the colour model and stopped by the rule")
        if best is None or wrong > best[0]:
            best = (wrong, name, rgb, free, fused)
    _, name, rgb, free, fused = best
    sheet([[("Photo", rgb), ("Colour model trusted everywhere", to_grey(free.alpha)), ("Trusted where the network agrees", to_grey(fused.alpha))]], 620, ROOT / "media" / "rule.jpg")
    print("rule.jpg shows", name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
