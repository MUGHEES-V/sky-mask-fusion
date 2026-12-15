import numpy as np

from skyfusion.score import BUILDING, OTHER, SKY, UNLABELLED, VEGETATION, WINDOW, count, total


def example():
    labels = np.array([[SKY, SKY, SKY, SKY], [WINDOW, WINDOW, BUILDING, BUILDING], [VEGETATION, OTHER, UNLABELLED, UNLABELLED]], np.uint8)
    alpha = np.array([[1, 1, 1, 0], [1, 0, 0, 0], [1, 0, 1, 1]], np.float32)
    return alpha, labels


def test_the_counts():
    c = count(*example())
    assert c["both"] == 3 and c["sky"] == 4
    assert c["either"] == 6              # the two unlabelled pixels called sky are left out
    assert (c["window"], c["window_as_sky"]) == (2, 1)
    assert (c["building"], c["building_as_sky"]) == (2, 0)
    assert (c["vegetation"], c["vegetation_as_sky"]) == (1, 1)


def test_totals_are_pooled_over_pixels_and_count_visible_errors_per_picture():
    labels = np.full((10, 100), WINDOW, np.uint8)
    labels[0] = SKY
    clean, spotted = np.zeros((10, 100), np.float32), np.zeros((10, 100), np.float32)
    clean[0] = spotted[0] = 1
    clean[1, :18] = 1            # exactly 2 per cent of 900 window pixels: not more than the limit
    spotted[1, :19] = 1
    t = total([count(clean, labels), count(spotted, labels)])
    assert t["pictures_with_windows"] == 2 and t["pictures_with_visible_window_error"] == 1
    assert np.isclose(t["window_as_sky"], 37 / 1800)
    assert np.isclose(t["iou"], 200 / 237) and t["sky_missed"] == 0


def test_a_pixel_is_sky_above_one_half():
    labels = np.array([[SKY, SKY]], np.uint8)
    assert count(np.array([[0.5, 0.51]], np.float32), labels)["both"] == 1
