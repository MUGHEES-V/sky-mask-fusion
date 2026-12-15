import cv2
import numpy as np

from scene import scene
from skyfusion import refine
from skyfusion.mask import enlarge


def fitted(position=False, **kw):
    s = scene(**kw)
    return s, refine.fit(s.rgb, enlarge(s.coarse, s.rgb.shape[:2]), position)


def test_it_finds_the_branches_the_coarse_mask_lost():
    s, model = fitted()
    out = model(s.rgb)
    branch = (s.sky < 0.05) & (np.arange(s.rgb.shape[0])[:, None] < s.rgb.shape[0] * 0.5)
    assert branch.sum() > 500
    assert (out[branch] < 0.5).mean() > 0.97
    assert (out[s.sky == 1] > 0.5).mean() > 0.97


def test_it_also_calls_a_reflecting_window_sky_which_is_why_the_rule_exists():
    s, model = fitted()
    assert (model(s.rgb)[s.window] > 0.5).mean() > 0.9


def test_none_when_there_is_no_sky_or_nothing_but_sky():
    s = scene()
    for value in (0.0, 1.0):
        assert refine.fit(s.rgb, np.full(s.rgb.shape[:2], value, np.float32)) is None


def test_the_answer_does_not_depend_on_how_many_rows_are_done_at_once(monkeypatch):
    for position in (False, True):
        s, model = fitted(position)
        whole = model(s.rgb)
        monkeypatch.setattr(refine, "ROWS_AT_ONCE", 37)
        assert np.allclose(model(s.rgb), whole, atol=1e-5)
        monkeypatch.undo()


def test_the_same_photo_gives_the_same_answer_twice():
    (s, a), (_, b) = fitted(), fitted()
    assert np.array_equal(a(s.rgb), b(s.rgb))


def test_the_height_feature_is_the_share_of_the_photo_above_the_row():
    rgb = np.zeros((10, 4, 3), np.uint8)
    f = refine.features(rgb[6:], 6, 10, True)
    assert f.shape == (4, 4, 12)
    assert np.allclose(f[:, 0, 9], [0.65, 0.75, 0.85, 0.95])


def test_colour_is_read_as_red_green_blue():
    blue = refine.features(np.full((1, 1, 3), [30, 60, 220], np.uint8), 0, 1, False)[0, 0]
    assert blue[2] < -1        # CIELAB b is strongly negative for blue


def test_training_pixels_are_the_confident_ones_only():
    # a band the coarse mask is unsure about has a colour of its own; it must not pull the model
    s = scene()
    coarse = enlarge(s.coarse, s.rgb.shape[:2])
    plain = refine.fit(s.rgb, coarse)
    rgb, unsure = s.rgb.copy(), coarse.copy()
    unsure[100:130] = 0.6
    rgb[100:130] = [250, 20, 250]
    model = refine.fit(rgb, unsure)
    ok = np.ones(coarse.shape, bool)
    ok[95:135] = False
    assert np.abs(model(s.rgb)[ok] - plain(s.rgb)[ok]).mean() < 0.01
