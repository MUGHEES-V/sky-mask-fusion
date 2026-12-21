"""The short clip at the top of the README: the sky mask, the new sky, and where the rule stops the colour model.

    python tools/clip.py --model weights/skyseg.onnx --photos photos --out media/clip.gif --mp4 clip.mp4

It runs the package on the CPU with the frozen settings, on the photos of tools/demo.py, and draws nothing of its
own but a red tint. The first photo is `grey-b`, as in the first row of media/replaced.jpg: the photo, its joined
sky mask as a red tint (the mask the package returns, soft edges included), then the same photo with the new sky
(the top 28 per cent of `sky-a`, as in the README). Then the photo that media/rule.jpg shows, chosen by the rule in
tools/demo.py (the photo where the rule stops the most): the colour model's mask when it is trusted everywhere, the
joined mask, and a still close view of the part of the joined mask where a roof window is partly called sky (the
view is a fixed window of 600 by 450 photo pixels, picked by hand for this clip). The timing is for reading, not the
speed of the tool. Needs Pillow and ffmpeg, which the package does not.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from dataclasses import replace as change
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import _data  # noqa: E402
from skyfusion.frozen import SETTINGS  # noqa: E402
from skyfusion.mask import join  # noqa: E402
from skyfusion.model import SkyModel  # noqa: E402
from skyfusion.replace import horizon_row, replace_sky  # noqa: E402

CREDIT_A = "Photo: Elliott Brown, CC BY-SA 2.0"
CREDIT_SKY = "Photo: Elliott Brown, CC BY-SA 2.0. Sky: W.carter, CC0"
CREDIT_B = "Photo: Jamie Whiffen, CC0"
# (start, end, caption, credit) in seconds
SCENES = [(0.0, 1.4, "A photo with a grey sky", CREDIT_A),
          (1.4, 3.2, "The joined sky mask, in red", CREDIT_A),
          (3.2, 4.8, "The sky replaced", CREDIT_SKY),
          (4.8, 6.4, "Colour model alone: windows marked sky", CREDIT_B),
          (6.4, 8.0, "Joined mask: windows left alone", CREDIT_B),
          (8.0, 9.8, "Miss: part of a roof window is sky", CREDIT_B)]
END, TINT_LEN, TINT = 9.8, 0.3, (255, 40, 30)
CLOSE = (2300, 375, 600, 450)  # x, y, width, height in photo pixels, around the roof window
DARK = (17, 20, 24)


def ease(x: float) -> float:
    x = min(1.0, max(0.0, x))
    return 1 - (1 - x) ** 3


def compute(model_path: str, root: Path) -> dict:
    model = SkyModel(model_path)
    photo = lambda name: _data.read_rgb(root / f"{name}.jpg")
    source = photo("sky-a")
    sky = source[:round(source.shape[0] * 0.28)]
    grey = photo("grey-b")
    joined = join(grey, model(grey), SETTINGS)
    best = None
    for name in ("house-d", "plate-a", "plate-b", "grey-a", "grey-b"):
        rgb = photo(name)
        small = model(rgb)
        fused, free = join(rgb, small, SETTINGS), join(rgb, small, change(SETTINGS, rule=False))
        wrong = float(((free.alpha > 0.5) & (fused.alpha <= 0.5)).mean())
        if best is None or wrong > best[0]:
            best = (wrong, name, rgb, free, fused)
    _, name, rgb, free, fused = best
    print("the rule photo is", name)
    x, y, w, h = CLOSE
    return {"grey": grey, "grey_mask": joined.alpha, "grey_new": replace_sky(grey, joined.alpha, sky),
            "rule": rgb, "free": free.alpha, "fused": fused.alpha,
            "close": np.ascontiguousarray(rgb[y:y + h, x:x + w]),
            "close_mask": np.ascontiguousarray(fused.alpha[y:y + h, x:x + w])}


def fit(a: np.ndarray, width: int, height: int) -> np.ndarray:
    return cv2.resize(a, (width, height), interpolation=cv2.INTER_AREA if width < a.shape[1] else cv2.INTER_CUBIC)


def stage(pics: dict, width: int):
    """Everything scaled once for this clip width. The picture area is as tall as the first photo."""
    area = round(pics["grey"].shape[0] * width / pics["grey"].shape[1])
    s = {}
    for key in pics:
        h, w = pics[key].shape[:2]
        s[key] = fit(pics[key], width, round(h * width / w))
    return s, area


def tinted(img: np.ndarray, mask: np.ndarray, amount: float) -> np.ndarray:
    a = (np.clip(mask, 0, 1)[..., None] * 0.55 * amount).astype(np.float32)
    return (img * (1 - a) + np.array(TINT, np.float32) * a).astype(np.uint8)


def picture(t: float, s: dict, width: int, area: int) -> np.ndarray:
    def ramp(start):
        return ease((t - start) / TINT_LEN)

    if t < SCENES[1][0]:
        img = s["grey"]
    elif t < SCENES[2][0]:
        img = tinted(s["grey"], s["grey_mask"], ramp(SCENES[1][0]))
    elif t < SCENES[3][0]:
        img = s["grey_new"]
    elif t < SCENES[4][0]:
        img = tinted(s["rule"], s["free"], ramp(SCENES[3][0]))
    elif t < SCENES[5][0]:
        img = tinted(s["rule"], s["fused"], 1.0)
    else:
        img = tinted(s["close"], s["close_mask"], 1.0)
    out = np.empty((area, width, 3), np.uint8)
    out[:] = DARK
    top = (area - img.shape[0]) // 2
    out[top:top + img.shape[0]] = img
    return out


def frame_at(t: float, s: dict, width: int, height: int, area: int, fonts) -> np.ndarray:
    k = width / 800
    canvas = Image.new("RGB", (width, height), DARK)
    canvas.paste(Image.fromarray(picture(t, s, width, area)), (0, 0))
    text = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(text)
    mid = area + (height - area) / 2
    for start, end, caption, credit in SCENES:
        fade_in = ease((t - start) / 0.2)
        alpha = min(fade_in, 1 - ease((t - (end - 0.2)) / 0.2)) if end < END else fade_in
        if alpha > 0:
            draw.text((round(18 * k), mid), caption, font=fonts[0], fill=(242, 242, 242, round(255 * alpha)),
                      anchor="lm")
        if start <= t < end:
            draw.text((width - round(14 * k), mid), credit, font=fonts[1], fill=(150, 156, 163, 255),
                      anchor="rm")
    return np.asarray(Image.alpha_composite(canvas.convert("RGBA"), text).convert("RGB"))


def render(pics: dict, width: int, fps: int, folder: Path) -> int:
    s, area = stage(pics, width)
    height = area + round(58 * width / 800)
    height += height % 2
    fonts = (ImageFont.load_default(size=round(21 * width / 800)), ImageFont.load_default(size=round(12 * width / 800)))
    n = round(END * fps)
    for i in range(n):
        Image.fromarray(frame_at(i / fps, s, width, height, area, fonts)).save(folder / f"{i:04d}.png")
    return n


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--photos", required=True)
    ap.add_argument("--out", required=True, help="the GIF")
    ap.add_argument("--mp4", help="also write an MP4 at 1280 pixels wide")
    args = ap.parse_args()
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise SystemExit("ffmpeg is not on the PATH")
    pics = compute(args.model, Path(args.photos))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        n = render(pics, 800, 12, Path(tmp))
        subprocess.run([ffmpeg, "-v", "error", "-y", "-framerate", "12", "-i", str(Path(tmp) / "%04d.png"), "-vf",
                        "split[a][b];[a]palettegen=stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=4"
                        ":diff_mode=rectangle", "-loop", "0", str(out)], check=True)
        print(out, out.stat().st_size, "bytes,", n, "frames")
    if args.mp4:
        with tempfile.TemporaryDirectory() as tmp:
            n = render(pics, 1280, 24, Path(tmp))
            subprocess.run([ffmpeg, "-v", "error", "-y", "-framerate", "24", "-i", str(Path(tmp) / "%04d.png"),
                            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "22", "-preset", "slow", "-movflags",
                            "+faststart", "-an", args.mp4], check=True)
            print(args.mp4, Path(args.mp4).stat().st_size, "bytes,", n, "frames")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
