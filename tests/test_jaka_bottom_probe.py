"""Paced bottom probes using a numerical jaw, a held tip and a compliant target."""

import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from src.control.adaptive import HeldPoint
from src.control.bottom_check import bottom_check
from src.control.primitives import ContactPrimitives, MotionStop


class Slide:
    """The 40 mm tool meets a rigid floor at tip Z=0. Commands can compress the servo."""

    def __init__(self, height=.01, *, stiffness=50., wall=20., limits=None, period=.01, yaw=0., tilt=0.):
        self.goal = np.array([0., 0., height])
        self.t = 0.
        self.steps = []
        self.stiffness, self.wall = stiffness, wall
        self.frame = Rotation.from_euler("ZX", [yaw, tilt], degrees=True)
        self.offset = self.frame.inv().apply([0., 0., -40.])
        self.change = lambda row: None
        self.c = ContactPrimitives(self.observe, self.command, period_s=period, limits=limits)
        self.c.load = np.array([1., 2., 3., .1, .2, .3])
        HeldPoint(self.c).attach(self.offset)

    def observe(self):
        tip = self.goal.copy()
        tip[2] = max(tip[2], 0.)
        reaction = [-self.wall * tip[0], -self.wall * tip[1], (tip[2] - self.goal[2]) * self.stiffness, 0., .002, 0.]
        # Deliberately differ from the measured rotation in the rotated cases.
        # The contact frame comes from feedback, independent of a pending target.
        row = dict(time_s=self.t, wrench_world=self.c.load + reaction, limited=False, holding=True,
                   tcp_pos_m=(tip + [0., 0., 40.]) / 1000, target_m=(self.goal - self.offset) / 1000,
                   tcp_quat_wxyz=np.roll(self.frame.as_quat(), 1), target_rotation=np.eye(3))
        self.change(row)
        return row

    def command(self, dx, dr, *, gap_mm):
        assert gap_mm is None and not dr.any() and bool(dx[2]) != bool(dx[:2].any())
        assert np.linalg.norm(dx) <= (.4 if dx[2] > 0 else .2) * self.c.dt + 1.e-12
        self.steps.append(dx.copy())
        self.goal += dx
        self.t += self.c.dt
        return self.observe()


@pytest.mark.parametrize("period", [.008, .01, .05])
def test_two_bounded_presses_and_opposite_shifts_without_a_hold_or_tilt(period):
    slide = Slide(period=period)
    result = bottom_check(slide.c, .2, force_limit_N=.8)
    assert result.reason == "completed" and result.abort is None
    assert len(result.presses) == len(result.releases) == len(result.shifts) == 2
    assert result.presses[1]["recontacted"]
    for press, release in zip(result.presses, result.releases):
        assert press["threshold_reached"] and .8 <= press["normal_N"] <= .8 + 50 * .2 * period + 1e-9
        assert press["end_tcp_mm"][2] == pytest.approx(0.)
        assert press["commanded_mm"] > press["measured_mm"]
        assert release["below_threshold"] and 0 < release["commanded_mm"] <= .4
        assert release["measured_mm"] == pytest.approx(0.)
        assert release["end_target_mm"][2] <= 1e-9
    for direction, row in zip(("+jaw_y", "-jaw_y"), result.shifts):
        assert row["direction"] == direction and row["threshold_reached"]
        assert .8 <= row["side_N"] <= .8 + 20 * .2 * period + 1e-9
        assert 0 < row["commanded_mm"] < .1
        assert row["return_motion"]["end_target_mm"] == pytest.approx(row["start_target_mm"])
        assert row["tip_moment_Nm"][0] == pytest.approx(-.04 * row["wrench_N_Nm"][1])
    assert result.peak_force_N >= result.peak_axial_N >= .8
    assert result.peak_lateral_N >= .8
    assert result.peak_moment_Nm == pytest.approx(.002)
    assert result.peak_tip_moment_Nm == pytest.approx(np.hypot(.002, .04 * result.peak_lateral_N))
    assert slide.goal[:2] == pytest.approx([0., 0.])
    json.dumps(result._asdict(), allow_nan=False)


def test_no_preload_gap_does_not_create_an_artificial_recontact():
    slide = Slide(height=0., wall=0.)

    def preloaded(row):
        row["wrench_world"][2] = slide.c.load[2] + 1.5

    slide.change = preloaded
    result = bottom_check(slide.c, .2)
    assert result.reason == "completed"
    assert all(p["stop"] == "already_loaded" and p["commanded_mm"] == 0 for p in result.presses)
    assert all(r["stop"] == "no_target_offset" and not r["below_threshold"] for r in result.releases)
    assert not result.presses[1]["recontacted"]
    assert all(dx[2] == 0 for dx in slide.steps)
    assert all(not r["threshold_reached"] and r["commanded_mm"] == pytest.approx(.1) for r in result.shifts)


@pytest.mark.parametrize("yaw,tilt,expected", [
    (0., 0., [0., 1., 0.]),
    (0., 180., [0., -1., 0.]),
    (90., 180., [1., 0., 0.]),  # JAKA's downward simulation pose
    (-30., 35., [.5, np.sqrt(.75), 0.]),
])
def test_opposite_shifts_follow_projected_measured_jaw_y_and_retrace_the_command(yaw, tilt, expected):
    slide = Slide(yaw=yaw, tilt=tilt)
    result = bottom_check(slide.c, .2)
    assert result.reason == "completed" and len(result.shifts) == 2
    for sign, row in zip((1, -1), result.shifts):
        axis = sign * np.array(expected)
        assert row["direction_base"] == pytest.approx(axis)
        assert row["resistance_N"] == pytest.approx(-axis @ row["wrench_N_Nm"][:3])
        assert row["threshold_reached"] and 1. <= row["resistance_N"] <= 1.041
        delta = np.subtract(row["end_target_mm"], row["start_target_mm"])
        assert delta == pytest.approx(row["commanded_mm"] * axis)
        assert row["measured_mm"] == pytest.approx(row["commanded_mm"])
        back = row["return_motion"]
        assert back["direction_base"] == pytest.approx(-axis)
        assert back["end_target_mm"] == pytest.approx(row["start_target_mm"])
        assert back["commanded_mm"] == pytest.approx(row["commanded_mm"])


def test_cross_axis_load_is_recorded_but_does_not_stop_opening_axis_motion():
    slide = Slide(wall=0.)

    def cross_load(row):
        row["wrench_world"][0] += 1.5

    slide.change = cross_load
    result = bottom_check(slide.c, .2)
    assert result.reason == "completed" and len(result.shifts) == 2
    for row in result.shifts:
        assert row["side_N"] == pytest.approx(1.5)
        assert row["resistance_N"] == pytest.approx(0.)
        assert not row["threshold_reached"] and row["commanded_mm"] == pytest.approx(.10)


@pytest.mark.parametrize("tilt", [90., -90., 89.999999])
def test_degenerate_projection_does_not_fall_back_to_a_base_axis(tilt):
    slide = Slide(tilt=tilt)
    result = bottom_check(slide.c, .2)
    assert result.reason == result.abort["reason"] == "jaw_axis_degenerate"
    assert not slide.steps and not result.presses and not result.releases and not result.shifts


def test_no_first_contact_stops_at_the_requested_reach():
    slide = Slide(height=1.)
    result = bottom_check(slide.c, np.float64(.013))
    assert result.reason == "reach_limit" and result.abort is None
    assert len(result.presses) == 1 and not result.presses[0]["threshold_reached"]
    assert not result.releases and not result.shifts
    assert slide.goal == pytest.approx([0., 0., .987])


def test_second_probe_cannot_accumulate_another_reach():
    slide = Slide()

    def disappearing_support(row):
        if any(dx[2] > 0 for dx in slide.steps):
            row["wrench_world"][2] = slide.c.load[2]

    slide.change = disappearing_support
    result = bottom_check(slide.c, .04)
    assert result.reason == "reach_limit" and not result.shifts
    assert result.presses[0]["threshold_reached"] and not result.presses[1]["threshold_reached"]
    assert slide.goal[2] == pytest.approx(-.03)


@pytest.mark.parametrize("tick", [0, 1, 2])
def test_local_limit_preserves_the_offending_packet_and_stops_immediately(tick):
    slide = Slide(limits=dict(moment_Nm=.2))

    def overload(row):
        if len(slide.steps) == tick:
            row["wrench_world"][-1] += .3

    slide.change = overload
    result = bottom_check(slide.c, .2)
    assert len(slide.steps) == tick and result.abort["reason"] == "moment_limit"
    assert result.peak_moment_Nm == pytest.approx(np.hypot(.3, .002))
    assert not result.releases and not result.shifts
    if tick:
        assert result.presses[-1]["wrench_N_Nm"][-1] == pytest.approx(.3)
        assert result.presses[-1]["stop"] == "moment_limit"


def test_lateral_limit_does_not_issue_a_return_command():
    slide = Slide(limits=dict(lateral_N=.25))
    result = bottom_check(slide.c, .2)
    assert result.abort["reason"] == "lateral_limit"
    assert len(result.shifts) == 1 and result.shifts[0]["return_motion"] is None
    assert slide.steps[-1][1] > 0 and slide.goal[1] > 0
    assert result.peak_lateral_N == pytest.approx(result.abort["value"])


def test_actual_tip_reaches_lateral_bound_before_target():
    slide = Slide(wall=0.)

    def extra_motion(row):
        row["tcp_pos_m"][1] *= 2

    slide.change = extra_motion
    result = bottom_check(slide.c, .2)
    assert result.reason == "completed"
    for shift in result.shifts:
        assert shift["stop"] == "measured_limit"
        assert shift["measured_mm"] == pytest.approx(.10)
        assert shift["commanded_mm"] == pytest.approx(.05)
        assert shift["return_motion"]["end_target_mm"] == pytest.approx(shift["start_target_mm"])


def test_reversal_resistance_stops_before_opposite_probe():
    slide = Slide()

    def block_return(row):
        if slide.steps and slide.steps[-1][1] < 0:
            row["wrench_world"][1] = slide.c.load[1] + 1.1

    slide.change = block_return
    result = bottom_check(slide.c, .2)
    assert result.abort["reason"] == "return_resistance" and len(result.shifts) == 1
    assert result.shifts[0]["return_motion"]["threshold_reached"]
    assert slide.goal[1] > 0 and sum(dx[1] < 0 for dx in slide.steps) == 1


def test_release_has_a_finite_stroke_and_a_tension_stop():
    slide = Slide(height=-.7, stiffness=4.)
    result = bottom_check(slide.c, 1.)
    assert result.abort["reason"] == "release_limit" and len(result.presses) == 1
    assert slide.goal[2] == pytest.approx(-.3)
    slide = Slide(height=-.03)

    def tension(row):
        if slide.steps:
            row["wrench_world"][2] = slide.c.load[2] - 2.

    slide.change = tension
    result = bottom_check(slide.c, .2)
    assert result.abort["reason"] == "pull_limit"
    assert not result.releases[0]["below_threshold"]
    assert len(slide.steps) == 1 and not result.shifts


@pytest.mark.parametrize("reach,force,timeout", [(0., 1., 1.), (5.1, 1., 1.), (1., 1.1, 1.),
                                                 (1., True, 1.), (1., 1., np.nan)])
def test_invalid_request_precedes_any_motion(reach, force, timeout):
    slide = Slide()
    with pytest.raises(ValueError):
        bottom_check(slide.c, reach, force_limit_N=force, timeout_s=timeout)
    assert not slide.steps


def test_target_and_tip_are_checked_before_motion_and_timeout_stops_the_next_step():
    slide = Slide()
    result = bottom_check(slide.c, .2, inside=lambda xyz: xyz[2] >= -.009)
    assert result.abort["reason"] == "region_limit"
    assert slide.goal[2] == pytest.approx(-.008)
    slide = Slide()
    result = bottom_check(slide.c, .2, timeout_s=.025)
    assert result.abort["reason"] == "timeout" and len(slide.steps) == 2
    slide = Slide()
    slide.c.fast_hold = lambda threshold: threshold == 1.
    result = bottom_check(slide.c, .2)
    assert result.abort["reason"] == "axial_peak" and not slide.steps


@pytest.mark.parametrize("changed", [dict(holding=False), dict(time_s=0.), dict(limited=True)])
def test_station_stop_and_lost_grasp_are_not_local_aborts(changed):
    slide = Slide()
    slide.change = lambda row: row.update(changed) if slide.steps else None
    with pytest.raises(MotionStop):
        bottom_check(slide.c, .2)
    assert len(slide.steps) == 1
