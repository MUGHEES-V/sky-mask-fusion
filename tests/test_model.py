import numpy as np
import pytest

from skyfusion.model import MEAN, SPREAD, SkyModel, prepare

onnx = pytest.importorskip("onnx")
from onnx import TensorProto, helper  # noqa: E402


@pytest.fixture
def tiny(tmp_path):
    """A network of one layer: 0.2 plus a tenth of the red channel. Its answers never come near 1."""
    half = np.array([0.1, 0, 0], np.float32).reshape(1, 3, 1, 1)
    nodes = [helper.make_node("Conv", ["x", "w", "b"], ["y"])]
    graph = helper.make_graph(nodes, "tiny", [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3, 320, 320])],
                              [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 1, 320, 320])],
                              [helper.make_tensor("w", TensorProto.FLOAT, half.shape, half.ravel()),
                               helper.make_tensor("b", TensorProto.FLOAT, [1], [0.2])])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    path = tmp_path / "tiny.onnx"
    onnx.save(model, str(path))
    return path


def test_the_input_is_scaled_the_way_the_network_was_trained():
    x = prepare(np.full((500, 700, 3), [255, 0, 128], np.uint8))
    assert x.shape == (1, 3, 320, 320) and x.dtype == np.float32
    want = (np.array([1, 0, 128 / 255]) - MEAN) / SPREAD
    assert np.allclose(x[0, :, 10, 10], want, atol=1e-5)


def test_rows_and_columns_are_not_swapped():
    rgb = np.zeros((400, 800, 3), np.uint8)
    rgb[:200] = 255
    x = prepare(rgb)[0, 0]
    assert x[:150].min() > 2 and x[170:].max() < -2


@pytest.mark.parametrize("bad", [np.zeros((10, 10), np.uint8), np.zeros((10, 10, 4), np.uint8), np.zeros((10, 10, 3), np.float32)])
def test_anything_but_an_8_bit_rgb_photo_is_refused(bad):
    with pytest.raises(ValueError):
        prepare(bad)


def test_a_weak_answer_is_not_stretched_into_certain_sky(tiny):
    rgb = np.zeros((330, 400, 3), np.uint8)
    rgb[:165] = 255
    out = SkyModel(tiny, threads=1)(rgb)
    assert out.shape == (320, 320) and out.dtype == np.float32
    assert np.allclose(out[5, 5], 0.2 + 0.1 * (1 - 0.485) / 0.229, atol=1e-4)
    assert out.max() < 0.5


def test_a_missing_model_file_is_named(tmp_path):
    with pytest.raises(FileNotFoundError, match="nothing.onnx"):
        SkyModel(tmp_path / "nothing.onnx")


def test_the_half_precision_copy_gives_the_same_answers(tiny, tmp_path):
    pytest.importorskip("onnxconverter_common")
    from skyfusion.convert import to_fp16
    before, after = to_fp16(tiny, tmp_path / "half.onnx")
    assert before == tiny.stat().st_size and after == (tmp_path / "half.onnx").stat().st_size
    stored = {t.name: t.data_type for t in onnx.load(str(tmp_path / "half.onnx")).graph.initializer}
    assert set(stored.values()) == {TensorProto.FLOAT16}
    rgb = np.random.default_rng(0).integers(0, 255, (330, 400, 3), dtype=np.uint8)
    assert np.abs(SkyModel(tiny)(rgb) - SkyModel(tmp_path / "half.onnx")(rgb)).max() < 2e-3
