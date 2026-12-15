"""Command line.

    skyfusion mask    photo.jpg --model skyseg.onnx --out mask.png
    skyfusion replace photo.jpg --model skyseg.onnx --sky sky.jpg --out new.png [--mask-out mask.png]
    skyfusion convert skyseg.onnx skyseg-fp16.onnx

Exit codes: 0 fine, 1 no sky was found to replace, 2 a file or an option could not be read.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from .mask import sky_mask
from .replace import horizon_row, replace_sky
from .frozen import SETTINGS


def load(path: str) -> np.ndarray:
    """The photo, upright. A phone photo is often stored on its side with a note saying which way is up."""
    with Image.open(path) as im:
        return np.array(ImageOps.exif_transpose(im).convert("RGB"), dtype=np.uint8)


def save(path: str, array: np.ndarray) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(array).save(path)


def build_model(path: str, threads: int | None):
    from .model import SkyModel
    return SkyModel(path, threads)


def mask_cmd(args) -> int:
    masks = sky_mask(load(args.photo), build_model(args.model, args.threads), SETTINGS)
    save(args.out, np.rint(masks.alpha * 255).astype(np.uint8))
    print(f"sky covers {100 * masks.sky_share:.1f}% of the photo; written to {args.out}")
    return 0


def replace_cmd(args) -> int:
    photo, sky = load(args.photo), load(args.sky)
    masks = sky_mask(photo, build_model(args.model, args.threads), SETTINGS)
    if masks.sky_share < args.min_sky / 100:
        print(f"sky covers only {100 * masks.sky_share:.2f}% of the photo: nothing to replace", file=sys.stderr)
        return 1
    save(args.out, replace_sky(photo, masks.alpha, sky))
    if args.mask_out:
        save(args.mask_out, np.rint(masks.alpha * 255).astype(np.uint8))
    print(f"sky covers {100 * masks.sky_share:.1f}% of the photo, horizon at row {horizon_row(masks.alpha)} "
          f"of {photo.shape[0]}; written to {args.out}")
    return 0


def convert_cmd(args) -> int:
    from .convert import to_fp16
    before, after = to_fp16(args.source, args.target)
    print(f"{before / 1e6:.1f} MB to {after / 1e6:.1f} MB; written to {args.target}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="skyfusion", description="Sky masks and sky replacement for exterior photos.")
    sub = ap.add_subparsers(dest="command", required=True)
    for name, fn, text in (("mask", mask_cmd, "write the sky mask"), ("replace", replace_cmd, "put a new sky behind the photo")):
        p = sub.add_parser(name, help=text)
        p.add_argument("photo")
        p.add_argument("--model", required=True, help="path of skyseg.onnx (see tools/fetch_model.py)")
        p.add_argument("--out", required=True)
        p.add_argument("--threads", type=int)
        p.set_defaults(fn=fn)
        if name == "replace":
            p.add_argument("--sky", required=True, help="a picture of nothing but sky")
            p.add_argument("--mask-out")
            p.add_argument("--min-sky", type=float, default=0.5, help="refuse when sky covers less than this percentage")
    c = sub.add_parser("convert", help="write a half-precision copy of the model")
    c.add_argument("source")
    c.add_argument("target")
    c.set_defaults(fn=convert_cmd)
    try:
        args = ap.parse_args(argv)
    except SystemExit as e:
        return 2 if e.code not in (0, None) else 0
    try:
        return args.fn(args)
    except (OSError, ValueError, ImportError) as e:
        print(f"could not run: {e}", file=sys.stderr)
        return 2
