"""Choose the settings on the tuning side only: the 100 LabelMeFacade training pictures and three photos with
branches drawn over their sky. Writes results/tuning.json and skyfusion/frozen.json. The rule is in PROTOCOL.md.

    python tools/tune.py --model weights/skyseg.onnx --facades data/labelmefacade --photos photos
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

import _data
import _drawn
from skyfusion import Settings, fuse
from skyfusion.guided import guided_filter
from skyfusion.mask import enlarge, grey, join
from skyfusion.model import SkyModel
from skyfusion.refine import fit
from skyfusion.score import count, total

ROOT = Path(__file__).resolve().parent.parent
GRID = {"agree": (0.02, 0.1, 0.3), "grow": (0.0, 0.005, 0.015), "position": (False, True), "levels": (0.0, 0.05, 0.1), "guided": (0.0, 0.001, 0.003)}
SEEDS = (1, 2)
WINDOW_ROOM, IOU_ROOM = 0.001, 0.005


def candidates() -> list[Settings]:
    return [Settings(**dict(zip(GRID, v))) for v in itertools.product(*GRID.values())]


def finish(rgb, coarse, refined, s: Settings, shorter: int) -> np.ndarray:
    """The last steps of mask.join on ready-made masks, so that one colour model serves many settings."""
    alpha = fuse(coarse, refined, s)
    radius = round(s.guided * shorter)
    return guided_filter(grey(rgb), alpha, radius, shrink=max(1, radius // 4)) if radius > 0 else alpha


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    for name in ("model", "facades", "photos"):
        ap.add_argument(f"--{name}", required=True)
    args = ap.parse_args()
    model, options = SkyModel(args.model), candidates()

    counts, plain = {s: [] for s in options}, []
    for n, (_, photo, label) in enumerate(_data.labelmefacade(Path(args.facades), "train"), 1):
        rgb, labels = _data.read_rgb(photo), _data.to_labels(_data.read_rgb(label), _data.LABELMEFACADE)
        small = model(rgb)
        coarse = enlarge(small, rgb.shape[:2])
        plain.append(count(coarse, labels))
        colour = {p: fit(rgb, coarse, p) for p in GRID["position"]}
        refined = {p: c(rgb) if c else None for p, c in colour.items()}
        for s in options:
            r = refined[s.position]
            counts[s].append(plain[-1] if r is None else count(finish(rgb, coarse, r, s, min(coarse.shape)), labels))
        if n % 20 == 0:
            print(f"{n} pictures", flush=True)

    errors, plain_errors = {s: [] for s in options}, []
    for name, part in _data.DRAWN["tune"].items():
        clean = _data.read_rgb(Path(args.photos) / f"{name}.jpg")
        for seed in SEEDS:
            rgb, cover, _, (x0, y0, x1, y1) = _data.with_branches(clean, part, np.random.default_rng(seed))
            shorter = min(rgb.shape[:2])
            coarse = enlarge(model(rgb), rgb.shape[:2])
            zone = _drawn.near(cover, shorter)
            plain_errors.append(_drawn.alpha_error(coarse[y0:y1, x0:x1], cover, zone))
            # only the drawn piece is scored; the margin is wider than any radius in the grid
            m = round(0.03 * shorter)
            a0, b0 = max(0, x0 - m), max(0, y0 - m)
            piece = np.s_[b0:y1 + m, a0:x1 + m]
            cut = np.s_[y0 - b0:y1 - b0, x0 - a0:x1 - a0]
            for p in GRID["position"]:
                refined = fit(rgb, coarse, p)(rgb)[piece]
                for s in (o for o in options if o.position == p):
                    alpha = finish(rgb[piece], coarse[piece], refined, s, shorter)
                    errors[s].append(_drawn.alpha_error(alpha[cut], cover, zone))
            print(f"{name}, seed {seed}", flush=True)

    base = total(plain)
    rows = [{"settings": s.to_dict(), "branch_error": float(np.mean(errors[s])), **total(counts[s])} for s in options]
    for r in rows:
        r["allowed"] = r["window_as_sky"] <= base["window_as_sky"] + WINDOW_ROOM and r["iou"] >= base["iou"] - IOU_ROOM
    rows.sort(key=lambda r: r["branch_error"])
    allowed = [r for r in rows if r["allowed"]]
    if not allowed:
        print("no setting keeps within the limits")
        return 1
    best = allowed[0]
    # the split computation above must agree with the shipped function
    name, part = next(iter(_data.DRAWN["tune"].items()))
    rgb, cover, _, (x0, y0, x1, y1) = _data.with_branches(_data.read_rgb(Path(args.photos) / f"{name}.jpg"), part, np.random.default_rng(SEEDS[0]))
    s = Settings(**best["settings"])
    whole = _drawn.alpha_error(join(rgb, model(rgb), s).alpha[y0:y1, x0:x1], cover, _drawn.near(cover, min(rgb.shape[:2])))
    out = {"coarse_alone": {"branch_error": float(np.mean(plain_errors)), **base}, "settings_tried": len(rows), "settings_allowed": len(allowed),
           "chosen": best, "check_first_drawn_photo": {"in_pieces": errors[s][0], "whole_photo": whole}, "all": rows}
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "tuning.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    (ROOT / "skyfusion" / "frozen.json").write_text(json.dumps({"settings": best["settings"]}, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({k: out[k] for k in ("coarse_alone", "settings_tried", "settings_allowed", "chosen", "check_first_drawn_photo")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
