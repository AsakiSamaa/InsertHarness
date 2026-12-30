"""Small numerical fixtures for the offline demonstration statistics."""
import numpy as np
import pytest

from offline.teleop_forces import (
    comparisons, contiguous_duration, max_drop_from_run_start, measures, phase_masks, reference,
)


def test_reference_and_components_are_computed_before_norm():
    z = np.arange(20)
    w = np.tile([4., 3., 1., 0., 0., .5], (20, 1))
    w[0] += [-3., -4., -.1, 0., 0., .5]
    s = dict(xyz=np.column_stack([z * 0, z * 0, z]), w=w)
    delta = measures(w - reference(s))
    assert delta["force_N"][0] == pytest.approx(np.sqrt(25.01))
    assert delta["lateral_N"][0] == 5
    assert delta["axial_N"][0] == pytest.approx(-.1)
    status = comparisons(delta, measures(w))
    assert status["axial_near_zero"][0] and not status["force_le0p1"][0]


def test_boundaries_and_dual_hard_guard():
    w = np.zeros((6, 6))
    w[:, 2] = [5., 10., 10., 80., 0., 0.]
    w[:, 3] = [1., 2.5, 5., 0., 0., 0.]
    absolute = np.zeros_like(w)
    absolute[4, 3] = 8.
    absolute[5, 2] = 80.
    status = comparisons(measures(w), measures(absolute))
    assert status["low"].tolist() == [True, False, False, False, True, True]
    assert status["residual"].tolist() == [True, True, False, False, True, True]
    assert status["local"].tolist() == [False, False, False, True, False, False]
    assert status["hard"].tolist() == [False, False, False, True, True, True]


def test_duration_never_bridges_a_gap_or_a_dropped_condition():
    t = np.array([0., .08, .12, .20, .28, .55, .6, .68])
    assert contiguous_duration(t, np.array([1, 1, 0, 1, 1, 1, 1, 1], bool)) == pytest.approx(.13)
    assert contiguous_duration(t, t > 1) < 0
    assert contiguous_duration(t, t == .28) == 0.


def test_fixed_hole_axis_differs_from_resultant_for_oblique_loads():
    w = np.zeros((7, 6))
    w[:, 0] = [30., 30., 31., 0., 0., 0., 0.]
    w[:, 2] = [40., 45., 0., -51., 10., 10.1, 0.]
    w[:, 3] = [5., 0., 0., 0., 0., 0., 5.1]
    c = comparisons(measures(w), measures(w))
    assert c["total50_side30"].tolist() == [False, True, True, True, False, False, True]
    assert c["axial50_side30"].tolist() == [False, False, True, True, False, False, True]
    assert np.flatnonzero(c["disagree50"]).tolist() == [1]
    assert np.flatnonzero(c["total50_feed10"]).tolist() == [0, 1, 2, 3, 5, 6]


def test_xy_drop_uses_start_of_each_run_and_never_bridges_gaps():
    t = np.array([0., .05, .1, .15, .2, .5, .55, .6])
    z = np.array([22., 21.9, 20., 18., 17.8, 15., 15.4, 14.9])
    assert max_drop_from_run_start(t, z, t != .1) == pytest.approx(.2)
    assert max_drop_from_run_start(t, z, t > 1.) is None


def test_phase_ends_at_first_seat_even_with_rebound_and_excludes_unverified():
    z = np.array([42., 38., 22., 22., 22., 21., 16., 15., 1., 4., 0., 0., 0., 0., 0.])
    i = np.arange(len(z))
    s = dict(id="fixture", t=i * .05, frame=2 * i, xyz=np.column_stack([0 * z, 0 * z, z]),
             trace_check="ok", height_above_seat_mm="22", loaded_xy_end_frame="8",
             down1_frame="10", past6_frame="14", following=i > 0, loaded=(i == 2) | (i == 4),
             mode=np.full(len(i), "XY"), phase=np.where((i == 5) | (i == 6), "partial_descent", ""))
    masks = phase_masks(s)
    assert np.flatnonzero(masks["search"]).tolist() == [2, 3, 4]
    assert np.flatnonzero(masks["press"]).tolist() == [2, 4]
    assert np.flatnonzero(masks["insert"]).tolist() == [5, 6, 7]
    assert np.array_equal(masks["terminal"], i >= 8)
    masks = phase_masks(dict(s, trace_check="gap"))
    assert "deep" not in masks and masks["mid_other"].any()
