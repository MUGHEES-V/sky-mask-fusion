import numpy as np
import pytest

from skyfusion.fuse import Settings, agreement, fuse


def flat(value, shape=(40, 60)):
    return np.full(shape, value, np.float32)


def test_outside_the_agreement_area_the_refinement_has_no_say():
    coarse, refined = flat(0.06), flat(1.0)
    coarse[:20] = 0.9
    out = fuse(coarse, refined, Settings(agree=0.1))
    assert np.array_equal(out[20:], coarse[20:])
    assert np.allclose(out[:20], 1.0)


def test_without_the_rule_the_refinement_wins_everywhere():
    out = fuse(flat(0.0), flat(1.0), Settings(rule=False))
    assert np.allclose(out, 1.0)


def test_a_guessing_refinement_leaves_the_coarse_mask_alone():
    coarse = np.linspace(0.2, 1, 60, dtype=np.float32)[None].repeat(40, 0)
    assert np.allclose(fuse(coarse, flat(0.5), Settings(agree=0.1)), coarse)


def test_a_certain_refinement_takes_sky_away_too():
    assert np.allclose(fuse(flat(1.0), flat(0.0), Settings()), 0.0)


def test_a_half_certain_refinement_is_mixed_in_by_how_certain_it_is():
    # refined 0.75 is certain to the degree 0.5: half of 0.75 and half of 0.25
    assert np.allclose(fuse(flat(0.25), flat(0.75), Settings(agree=0.1)), 0.5)


def test_levels_make_near_certain_answers_certain_and_keep_the_middle():
    refined = np.array([[0.04, 0.1, 0.3, 0.5, 0.9, 0.97]], np.float32)
    out = fuse(np.full((1, 6), 0.5, np.float32), refined, Settings(levels=0.1, rule=False))
    assert np.allclose(out[0, [0, 1, 4, 5]], [0, 0, 1, 1])
    assert np.isclose(out[0, 3], 0.5)
    # 0.3 becomes 0.25, which is certain to the degree 0.5: half of 0.25 and half of the coarse 0.5
    assert np.isclose(out[0, 2], 0.375)


def test_the_area_starts_exactly_at_the_chosen_chance():
    coarse = np.array([[0.09, 0.11]], np.float32)
    assert agreement(coarse, Settings(agree=0.1)).tolist() == [[False, True]]


def test_growing_widens_the_area_by_a_share_of_the_shorter_side():
    coarse = flat(0.0, (100, 300))
    coarse[:, :50] = 1.0
    area = agreement(coarse, Settings(grow=0.05))
    assert area[:, :55].all() and not area[:, 56:].any()


def test_growing_an_empty_area_gives_an_empty_area():
    assert not agreement(flat(0.0, (100, 100)), Settings(grow=0.02)).any()


def test_masks_of_different_shapes_are_refused():
    with pytest.raises(ValueError):
        fuse(flat(0.0), flat(0.0, (40, 61)), Settings())
