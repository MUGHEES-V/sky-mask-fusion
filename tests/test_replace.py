import numpy as np
import pytest

from scene import scene
from skyfusion.replace import horizon_row, old_sky_colour, place_sky, replace_sky


def new_sky(height=200, width=300):
    y = np.linspace(0, 1, height)[:, None, None]
    return np.broadcast_to(np.array([250, 150, 90]) * (1 - 0.3 * y), (height, width, 3)).astype(np.uint8)


def test_a_pixel_that_is_not_sky_comes_back_unchanged():
    s = scene()
    alpha = np.where(s.sky < 0.02, 0, s.sky).astype(np.float32)
    out = replace_sky(s.rgb, alpha, new_sky())
    assert np.array_equal(out[alpha == 0], s.rgb[alpha == 0])
    assert (out[alpha == 1] != s.rgb[alpha == 1]).any(axis=1).mean() > 0.99


def test_taking_the_old_sky_out_comes_closer_to_the_true_picture():
    s = scene()
    alpha = s.sky.astype(np.float32)
    h, w = alpha.shape
    truth = alpha[..., None] * place_sky(new_sky(), w, h, horizon_row(alpha)) + (1 - alpha[..., None]) * s.front
    mixed = (alpha > 0.05) & (alpha < 0.95)
    clean, plain = (np.abs(replace_sky(s.rgb, alpha, new_sky(), clean_edges=c) - truth)[mixed].mean() for c in (True, False))
    assert clean < 0.2 * plain
    assert clean < 4


def test_far_from_any_certain_sky_it_falls_back_to_plain_blending():
    rgb = np.full((60, 60, 3), 100, np.uint8)
    alpha = np.full((60, 60), 0.5, np.float32)
    a, b = (replace_sky(rgb, alpha, new_sky(), clean_edges=c, horizon=60) for c in (True, False))
    assert np.array_equal(a, b)


def test_the_old_sky_colour_is_the_average_of_the_certain_sky_nearby():
    rgb = np.zeros((40, 40, 3), np.uint8)
    rgb[:, :20] = [10, 100, 200]
    alpha = np.zeros((40, 40), np.float32)
    alpha[:, :20] = 1
    colour, known = old_sky_colour(rgb, alpha, 5)
    assert np.allclose(colour[:, 22], [10, 100, 200], atol=0.5)
    assert known[:, :25].all() and not known[:, 25:].any()


def test_the_horizon_is_the_lowest_row_with_enough_sky():
    alpha = np.zeros((50, 200), np.float32)
    alpha[:20] = 1
    alpha[30, 0] = 1           # one stray pixel in 200 is less than one per cent
    assert horizon_row(alpha) == 20
    assert horizon_row(np.zeros((5, 5), np.float32)) == 0


def test_the_lower_edge_of_the_sky_picture_lands_on_the_horizon():
    sky = np.zeros((100, 100, 3), np.uint8)
    sky[-10:] = 255
    out = place_sky(sky, 50, 60, 40)
    assert out.shape == (60, 50, 3)
    assert out[38, 25].min() > 200 and out[20, 25].max() < 50
    assert np.array_equal(out[40:], np.repeat(out[39:40], 20, axis=0))


def test_the_sky_picture_keeps_its_shape_and_covers_the_photo():
    rng = np.random.default_rng(0)
    for sh, sw, w, h, horizon in ((50, 400, 120, 90, 80), (400, 50, 120, 90, 80), (30, 30, 200, 100, 100)):
        assert place_sky(rng.integers(0, 255, (sh, sw, 3), dtype=np.uint8), w, h, horizon).shape == (h, w, 3)
    disc = np.zeros((100, 400, 3), np.uint8)
    yy, xx = np.mgrid[:100, :400]
    disc[(yy - 50) ** 2 + (xx - 200) ** 2 < 900] = 255
    seen = place_sky(disc, 100, 50, 50)[..., 0] > 127
    assert abs(int(seen.any(axis=0).sum()) - int(seen.any(axis=1).sum())) <= 1


def test_a_mask_with_no_sky_returns_a_copy():
    rgb = scene().rgb
    out = replace_sky(rgb, np.zeros(rgb.shape[:2], np.float32), new_sky())
    assert np.array_equal(out, rgb) and out is not rgb


def test_a_mask_of_the_wrong_size_is_refused():
    with pytest.raises(ValueError):
        replace_sky(scene().rgb, np.zeros((10, 10), np.float32), new_sky())
