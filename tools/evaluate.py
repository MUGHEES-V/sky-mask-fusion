"""The held-out run: 845 LabelMeFacade test pictures, and three photos with branches drawn over their sky.

    python tools/evaluate.py --model weights/skyseg.onnx --half weights/skyseg-fp16.onnx --facades data/labelmefacade --photos photos

Run once, after tools/tune.py wrote the settings. Writes results/heldout.json. `--part train` is a rehearsal on the
tuning side: it writes to results/rehearsal.json.
"""
from __future__ import annotations

import argparse
import json
import platform
import statistics
import time
from dataclasses import replace as change
from pathlib import Path

import numpy as np

import _data
import _drawn
from skyfusion.frozen import SETTINGS
from skyfusion.mask import enlarge, join
from skyfusion.model import SkyModel
from skyfusion.replace import horizon_row, place_sky, replace_sky
from skyfusion.score import count, total

ROOT = Path(__file__).resolve().parent.parent
SEEDS = {"train": (1, 2), "test": (101, 102, 103, 104, 105)}
NEW_SKY = ("sky-a", 0.28)       # the top of this photo is the sky that is put in


def facades(model, half, root: Path, part: str) -> dict:
    per, seconds, seconds_half, moved, worst, pixels = {}, [], [], 0, 0.0, 0
    for n, (name, photo, label) in enumerate(_data.labelmefacade(root, part), 1):
        rgb, labels = _data.read_rgb(photo), _data.to_labels(_data.read_rgb(label), _data.LABELMEFACADE)
        t = time.perf_counter()
        small = model(rgb)
        seconds.append(time.perf_counter() - t)
        t = time.perf_counter()
        other = half(rgb)
        seconds_half.append(time.perf_counter() - t)
        moved += int(((small > 0.5) != (other > 0.5)).sum())
        worst = max(worst, float(np.abs(small - other).max()))
        pixels += small.size
        fused = join(rgb, small, SETTINGS)
        alone = join(rgb, small, change(SETTINGS, rule=False))
        per[name] = {"coarse": count(fused.coarse, labels), "no_rule": count(alone.alpha, labels), "fused": count(fused.alpha, labels)}
        if n % 100 == 0:
            print(f"{n} pictures", flush=True)
    return {"totals": {k: total([p[k] for p in per.values()]) for k in ("coarse", "no_rule", "fused")},
            "half_precision": {"pixels": pixels, "pixels_on_the_other_side": moved, "largest_difference": worst,
                               "median_seconds": statistics.median(seconds), "median_seconds_half": statistics.median(seconds_half)},
            "pictures": per}


def drawn(model, root: Path, part: str) -> list[dict]:
    source = _data.read_rgb(root / f"{NEW_SKY[0]}.jpg")
    sky = source[:round(source.shape[0] * NEW_SKY[1])]
    rows = []
    for name, where in _data.DRAWN["tune" if part == "train" else "test"].items():
        clean = _data.read_rgb(root / f"{name}.jpg")
        for seed in SEEDS[part]:
            rgb, cover, front, (x0, y0, x1, y1) = _data.with_branches(clean, where, np.random.default_rng(seed))
            small = model(rgb)
            t = time.perf_counter()
            masks = join(rgb, small, SETTINGS)
            seconds = time.perf_counter() - t
            cut, zone = np.s_[y0:y1, x0:x1], _drawn.near(cover, min(rgb.shape[:2]))
            horizon = horizon_row(masks.alpha)
            new = place_sky(sky, rgb.shape[1], rgb.shape[0], horizon)[cut]
            picture = {k: _drawn.picture_error(replace_sky(rgb, a, sky, clean_edges=c, horizon=horizon)[cut], new, cover, front, zone)
                       for k, a, c in (("coarse_plain", masks.coarse, False), ("fused_plain", masks.alpha, False), ("fused_cleaned", masks.alpha, True))}
            rows.append({"photo": name, "seed": seed, "megapixels": rgb.shape[0] * rgb.shape[1] / 1e6, "pixels_scored": int(zone.sum()),
                         "mask_error": {"coarse": _drawn.alpha_error(masks.coarse[cut], cover, zone), "fused": _drawn.alpha_error(masks.alpha[cut], cover, zone)},
                         "picture_error": picture, "seconds_after_the_network": seconds})
            print(name, seed, rows[-1]["mask_error"], flush=True)
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    for name in ("model", "half", "facades", "photos"):
        ap.add_argument(f"--{name}", required=True)
    ap.add_argument("--part", choices=("train", "test"), default="test")
    args = ap.parse_args()
    out = ROOT / "results" / ("heldout.json" if args.part == "test" else "rehearsal.json")
    if args.part == "test" and out.exists():
        print(f"{out} exists: the held-out run has been made")
        return 1
    model, half = SkyModel(args.model), SkyModel(args.half)
    result = {"settings": SETTINGS.to_dict(), "part": args.part, "processor": platform.processor(),
              "file_bytes": Path(args.model).stat().st_size, "file_bytes_half": Path(args.half).stat().st_size,
              "drawn": drawn(model, Path(args.photos), args.part), "facades": facades(model, half, Path(args.facades), args.part)}
    out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(result["facades"]["totals"], indent=1), json.dumps(result["facades"]["half_precision"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
