"""Half-precision copy of the model: the weights as 16-bit floats, inputs and outputs unchanged."""
from __future__ import annotations

import warnings
from pathlib import Path


def to_fp16(source: str | Path, target: str | Path) -> tuple[int, int]:
    """Write the half-precision model. Returns the two file sizes in bytes."""
    import onnx
    from onnxconverter_common import float16
    with warnings.catch_warnings():      # one line for every weight too small for 16 bits; they are rounded, not lost
        warnings.filterwarnings("ignore", message="the float32 number")
        half = float16.convert_float_to_float16(onnx.load(str(source)), keep_io_types=True)
    Path(target).parent.mkdir(parents=True, exist_ok=True)
    onnx.save(half, str(target))
    return Path(source).stat().st_size, Path(target).stat().st_size
