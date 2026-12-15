import numpy as np

from scene import scene
from skyfusion import Settings, sky_mask


def test_the_joined_mask_keeps_the_branches_and_leaves_the_window_alone():
    s = scene()
    m = sky_mask(s.rgb, lambda rgb: s.coarse, Settings(levels=0.1))
    upper = np.s_[:180]
    assert np.abs(m.alpha - s.sky)[upper].mean() < 0.35 * np.abs(m.coarse - s.sky)[upper].mean()
    assert (m.refined[s.window] > 0.5).mean() > 0.9      # the refinement alone gets the window wrong
    assert m.alpha[s.window].max() < 0.05                # the rule does not let it through


def test_without_the_rule_the_window_becomes_sky():
    s = scene()
    assert (sky_mask(s.rgb, lambda rgb: s.coarse, Settings(rule=False)).alpha[s.window] > 0.5).mean() > 0.9


def test_a_photo_without_sky_gives_an_empty_mask():
    s = scene()
    m = sky_mask(s.rgb, lambda rgb: np.zeros((48, 64), np.float32))
    assert m.refined is None and not m.alpha.any() and m.sky_share == 0


def test_masks_come_back_at_the_size_of_the_photo():
    s = scene(height=301, width=417)
    for guided in (0.0, 0.02):
        m = sky_mask(s.rgb, lambda rgb: s.coarse, Settings(guided=guided))
        assert m.coarse.shape == m.refined.shape == m.alpha.shape == (301, 417)
        assert m.alpha.dtype == np.float32 and 0 <= m.alpha.min() and m.alpha.max() <= 1


def test_the_guided_setting_is_used():
    s = scene()
    a, b = (sky_mask(s.rgb, lambda rgb: s.coarse, Settings(guided=g)).alpha for g in (0.0, 0.02))
    assert np.abs(a - b).max() > 0.05


def test_sky_share_is_the_mean_of_the_mask():
    s = scene()
    m = sky_mask(s.rgb, lambda rgb: s.coarse, Settings(levels=0.1))
    assert m.sky_share == m.alpha.mean()
    assert abs(m.sky_share - s.sky.mean()) < 0.02
