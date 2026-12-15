import numpy as np

import _data
from skyfusion.score import BUILDING, OTHER, SKY, UNLABELLED, WINDOW


def test_label_colours():
    c = np.array([[[0, 128, 128], [0, 0, 128], [128, 0, 0], [0, 0, 0], [9, 9, 9]]], np.uint8)
    assert _data.to_labels(c, _data.LABELMEFACADE).tolist() == [[SKY, WINDOW, BUILDING, UNLABELLED, OTHER]]


def test_no_photo_is_on_both_sides():
    assert not set(_data.DRAWN["tune"]) & set(_data.DRAWN["test"])


def test_the_drawn_photo_is_the_mix_it_claims_to_be():
    rgb = np.random.default_rng(0).integers(120, 250, (300, 400, 3), dtype=np.uint8)
    out, cover, front, (x0, y0, x1, y1) = _data.with_branches(rgb, (0.1, 0.0, 0.9, 0.5), np.random.default_rng(3))
    assert (x0, y0, x1, y1) == (40, 0, 360, 150) and cover.shape == (150, 320)
    assert 0.01 < cover.mean() < 0.8 and ((cover > 0) & (cover < 1)).any()
    outside = np.ones(rgb.shape[:2], bool)
    outside[y0:y1, x0:x1] = False
    assert np.array_equal(out[outside], rgb[outside])
    want = cover[..., None] * front + (1 - cover[..., None]) * rgb[y0:y1, x0:x1]
    assert np.abs(out[y0:y1, x0:x1] - want).max() <= 0.51


def test_the_same_seed_draws_the_same_branches():
    a, b = (_data.branches(90, 120, np.random.default_rng(5), 200) for _ in range(2))
    assert np.array_equal(a, b)
