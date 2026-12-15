import numpy as np
import pytest

from skyfusion.guided import guided_filter


def step(shape=(80, 120), at=60):
    g = np.full(shape, 0.2, np.float32)
    g[:, at:] = 0.8
    return g


def test_a_flat_mask_stays_flat():
    for shrink in (1, 2):
        assert np.allclose(guided_filter(step(), np.full((80, 120), 0.7, np.float32), 6, shrink=shrink), 0.7, atol=1e-4)


def test_a_blurred_mask_snaps_to_the_edge_in_the_photo():
    guide = step()
    ramp = np.clip((np.arange(120) - 50) / 20, 0, 1).astype(np.float32)[None].repeat(80, 0)
    truth = (guide > 0.5).astype(np.float32)
    out = guided_filter(guide, ramp, 20)
    near = slice(52, 68)
    assert np.abs(out - truth)[:, near].mean() < 0.6 * np.abs(ramp - truth)[:, near].mean()
    assert out[:, 60].mean() - out[:, 59].mean() > 0.4


def test_radius_zero_changes_nothing():
    mask = np.random.default_rng(0).random((20, 30)).astype(np.float32)
    assert np.array_equal(guided_filter(np.zeros((20, 30), np.float32), mask, 0), mask)


def test_the_fast_form_is_close_to_the_full_one():
    rng = np.random.default_rng(1)
    guide = np.clip(step() + rng.normal(0, 0.01, (80, 120)), 0, 1).astype(np.float32)
    mask = step(at=58)
    assert np.abs(guided_filter(guide, mask, 8, shrink=1) - guided_filter(guide, mask, 8, shrink=2)).mean() < 0.03


def test_the_result_stays_between_zero_and_one_and_shapes_must_match():
    mask = (step() > 0.5).astype(np.float32)
    out = guided_filter(step(), mask, 5)
    assert out.min() >= 0 and out.max() <= 1
    with pytest.raises(ValueError):
        guided_filter(step(), mask[:-1], 5)
