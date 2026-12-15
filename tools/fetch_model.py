"""Download the sky segmentation network and check it against its recorded SHA-256.

    python tools/fetch_model.py --out /path/to/weights

The file is 176 MB, over GitHub's limit for one file, so it is not in this repo. It is the U-2-Net from
github.com/xiongzhu666/Sky-Segmentation-and-Post-processing (MIT licence), fetched from a copy on Hugging Face.
"""
from __future__ import annotations

import argparse
import hashlib
import urllib.request
from pathlib import Path

URL = "https://huggingface.co/JianyuanWang/skyseg/resolve/main/skyseg.onnx"
SHA256 = "ab9c34c64c3d821220a2886a4a06da4642ffa14d5b30e8d5339056a089aa1d39"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    dest = Path(args.out) / "skyseg.onnx"
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        part = dest.with_suffix(".part")
        req = urllib.request.Request(URL, headers={"User-Agent": "sky-mask-fusion-fetch/0.1 (python-urllib)"})
        with urllib.request.urlopen(req, timeout=120) as r, open(part, "wb") as f:
            while block := r.read(1 << 20):
                f.write(block)
        part.replace(dest)
    ok = hashlib.sha256(dest.read_bytes()).hexdigest() == SHA256
    print(f"{dest}: {'ok' if ok else 'DIFFERENT FILE from the one the results were made with'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
