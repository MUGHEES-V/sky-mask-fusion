"""Print the README's tables and the pass marks from results/heldout.json, so that no figure is typed by hand.

    python tools/tables.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
NAMES = {"coarse": "Network alone", "no_rule": "With the colour model, trusted everywhere", "fused": "With the colour model, trusted only where the network agrees"}


def main() -> int:
    r = json.loads((ROOT / "results" / "heldout.json").read_text(encoding="utf-8"))
    t, half, drawn = r["facades"]["totals"], r["facades"]["half_precision"], r["drawn"]
    pct = lambda v: f"{100 * v:.2f}%"
    print("| Mask | Window called sky | Pictures with a visible window error | Sky IoU | Building called sky | Tree outline called sky |\n|---|---|---|---|---|---|")
    for k, name in NAMES.items():
        v = t[k]
        print(f"| {name} | {pct(v['window_as_sky'])} | {v['pictures_with_visible_window_error']} of {v['pictures_with_windows']} | {v['iou']:.4f} | {pct(v['building_as_sky'])} | {pct(v['vegetation_as_sky'])} |")

    print("\n| Photo | Mask error, network alone | Mask error, joined | Picture error, network alone | Picture error, joined, plain blend | Picture error, joined, old sky taken out |\n|---|---|---|---|---|---|")
    def line(name, rows):
        f = lambda a, b: float(np.mean([x[a][b] for x in rows]))
        print(f"| {name} | {f('mask_error', 'coarse'):.3f} | {f('mask_error', 'fused'):.3f} | {f('picture_error', 'coarse_plain'):.1f} | {f('picture_error', 'fused_plain'):.1f} | {f('picture_error', 'fused_cleaned'):.1f} |")
        return f("mask_error", "coarse"), f("mask_error", "fused")
    for photo in dict.fromkeys(x["photo"] for x in drawn):
        line(f"`{photo}`", [x for x in drawn if x["photo"] == photo])
    coarse, fused = line(f"All {len(drawn)}", drawn)

    same = 1 - half["pixels_on_the_other_side"] / half["pixels"]
    size = r["file_bytes_half"] / r["file_bytes"]
    print(f"\nHalf precision: {r['file_bytes'] / 1e6:.1f} MB to {r['file_bytes_half'] / 1e6:.1f} MB ({100 * size:.1f}%), {100 * same:.4f}% of mask pixels on the same side, "
          f"largest difference {half['largest_difference']:.3f}, median {half['median_seconds']:.2f} s against {half['median_seconds_half']:.2f} s")
    print("Seconds after the network: " + ", ".join(sorted({f"{x['photo']} {x['megapixels']:.0f} MP {np.median([y['seconds_after_the_network'] for y in drawn if y['photo'] == x['photo']]):.1f} s" for x in drawn})))

    marks = [
        ("1 windows", t["fused"]["window_as_sky"] <= t["coarse"]["window_as_sky"] + 0.001),
        ("2 the rule", t["no_rule"]["window_as_sky"] >= 2 * t["fused"]["window_as_sky"]),
        ("3 sky IoU", t["fused"]["iou"] >= t["coarse"]["iou"] - 0.005),
        ("4 branches", fused <= coarse / 2 and all(x["mask_error"]["fused"] < x["mask_error"]["coarse"] for x in drawn)),
        ("5 edges", all(x["picture_error"]["fused_cleaned"] < x["picture_error"]["fused_plain"] for x in drawn)),
        ("6 half precision", size <= 0.55 and same >= 0.999),
    ]
    print()
    for name, ok in marks:
        print(f"mark {name}: {'met' if ok else 'MISSED'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
