"""Explicit force relief, diagnostic cancellation and passive ends. Numerical feedback only."""
import json
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from virtual_bore import Bore, BoreHost

from skills.contact_end import EndPolicy
from src.control.primitives import Contact, ContactPrimitives, MotionStop
from src.control.unload import UnloadStop, unload, unload_limits

PROFILE = dict(free_force_N=5., free_moment_Nm=1., residual_force_N=10., residual_moment_Nm=2.5)


class Point:
    """A blocked tip. The command can return to the measured tip without extracting it."""

    def __init__(self, offset, wrench=lambda n: [0.] * 6, *, gap=.008):
        self.wrench, self.gap = wrench, gap
        self.commands = []
        self.tip = np.array([0., 0., -15.])
        self.target = self.tip + offset

    def observe(self):
        return dict(time_s=len(self.commands) * self.gap, target_m=self.target / 1000,
                    tcp_pos_m=self.tip / 1000, wrench_world=np.array(self.wrench(len(self.commands))))

    def command(self, dx):
        self.commands.append(dx.copy())
        self.target += dx
        return self.observe()

    def run(self, mode="combined", *, axis="-z", limits=None, **kwargs):
        return unload(self, np.zeros(6), axis, .008, mode=mode, limits={**PROFILE, **(limits or {})}, **kwargs)[1]


@pytest.mark.parametrize("mode,expected", [("axial", [.06, 0., 0.]), ("lateral", [0., 0., -.08]),
                                           ("combined", [0., 0., 0.])])
def test_diagnostic_cancels_preload_in_selected_directions(mode, expected):
    point = Point([.06, 0., -.08], lambda n: [0., 0., 1., 0., 0., 0.])
    r = point.run(mode, trigger="diagnostic_preload")
    assert r["load_level"] == "low_load" and r["status"] == "preload_removed"
    assert r["preload_release_verified"] is None and r["force_N"] == 1.
    assert r["target_restored"] == (mode == "combined")
    assert r["target_gap_after_mm"] == pytest.approx(expected, abs=1e-8)
    assert r["measured_retreat_mm"] == 0. and r["before_tcp_base_mm"] == r["after_tcp_base_mm"]
    assert max(np.linalg.norm(dx) for dx in point.commands) <= .4 * .008 + 1e-12
    assert point.target[2] <= point.tip[2] + 1e-8
    json.dumps(r, allow_nan=False)


@pytest.mark.parametrize("force,moment,level", [(5., 1., "low_load"), (5.1, 1., "residual"),
    (5., 1.1, "residual"), (10., 2.5, "residual"), (10.1, 0., "above_limit"), (0., 2.6, "above_limit")])
def test_diagnostic_does_not_move_without_an_offset(force, moment, level):
    point = Point([0., 0., 0.], lambda n: [0, 0, force, moment, 0, 0])
    r = point.run(trigger="diagnostic_preload")
    assert not point.commands and r["status"] == "unchanged"
    assert r["load_level"] == level and not r["replan_required"]
    assert r["target_restored"] is r["preload_release_verified"] is None


def test_cancel_once_without_following_an_alternating_force_or_a_drifting_tip():
    p = Point([0., 0., -.05], lambda n: [0., 0., (-1.)**n * 4., 0., 0., 0.])
    command = p.command

    def advance(dx):
        p.tip[2] -= .002
        return command(dx)

    p.command = advance
    r = p.run(trigger="diagnostic_preload")
    assert 0. < r["commanded_mm"] < .05 and r["measured_retreat_mm"] < 0
    assert all(dx[2] > 0 for dx in p.commands)
    assert r["status"] == "partial" and r["reason"] == "measured_gap_closed"
    assert r["replan_required"] and not r["target_restored"]


@pytest.mark.parametrize("settings,reason", [(dict(max_path_mm=.04), "travel_limit"),
                                              (dict(timeout_s=.024), "time_limit")])
def test_partial_cancellation_stays_inside_independent_budgets(settings, reason):
    p = Point([0., 0., -.1], lambda n: [0., 0., 2., 0., 0., 0.])
    r = p.run(limits=settings)
    assert r["status"] == "partial" and r["reason"] == reason and r["replan_required"]
    assert r["path_mm"] <= r["limits"]["max_path_mm"] + 1e-9
    assert r["elapsed_s"] <= r["limits"]["timeout_s"] + 1e-9


def test_region_rejection_does_not_issue_an_increment():
    p = Point([-.1, 0., 0.], lambda n: [1., 0., 0., 0., 0., 0.])
    r = p.run(inside=lambda xyz: xyz[0] <= 0.)
    assert not p.commands and r["status"] == "partial" and r["reason"] == "region_limit"


@pytest.mark.parametrize("gap", [0., -.01, .15])
def test_stale_feedback_latches_before_accepting_a_false_free_sample(gap):
    p = Point([0., 0., -.1], lambda n: [0] * 6 if n else [0, 0, .8, 0, 0, 0], gap=gap)
    with pytest.raises(UnloadStop) as exc:
        p.run()
    assert len(p.commands) == 1
    assert exc.value.unload["reason"] == "stale_feedback"
    assert exc.value.unload["force_N"] == .8
    assert exc.value.unload["force_after_N"] is exc.value.unload["force_reduction_N"] is None


@pytest.mark.parametrize("tick", [0, 1, 2])
def test_local_overload_on_any_feedback_stops_this_action_only(tick):
    p = Point([.1, 0., 0.], lambda n: [4. if n >= tick else 0., 0., 1., .9 if n >= tick else 0., 0., 0.])
    c = ContactPrimitives(p.observe, p.command, limits=dict(lateral_N=3., moment_Nm=.8))
    r = p.run(axis="+x", excess=c.excesses)
    assert len(p.commands) == tick and r["status"] == "aborted"
    assert r["abort"]["reason"] == "moment_limit" and r["replan_required"]
    assert r["active_limits"] == ["moment_limit", "lateral_limit"]
    assert (r["axial_N"], r["lateral_N"]) == (1., 4.)
    assert r["approach_base"] == [1., 0., 0.] and r["protection_axis_base"] == [0., 0., -1.]


def make_host():
    port = Bore(start=1.05, floor=1., noise=0., lag_s=0.)
    port.require_motion = Mock()
    port.m["unload_limits"] = PROFILE.copy()
    port.w[2] = 1.5
    return BoreHost(port)


def no_motion(primitive):
    return Contact(False, None, np.zeros(6))


@pytest.mark.parametrize("force,level", [(1.5, "low_load"), (8., "residual"), (11., "above_limit")])
def test_position_policy_never_moves(force, level):
    host = make_host()
    host.port.m["contact_limits"] = dict(force_N=50., lateral_N=30., moment_Nm=5.)
    host.port.w[2] = force
    host.port.region.contains = Mock(side_effect=AssertionError("no proposed path"))
    result = host.contact_action(no_motion)
    r = result["unload"]
    assert r["trigger"] == "none" and r["status"] == "position" and r["load_level"] == level
    assert host.port.t == 0. and not result["replan_required"]


def test_diagnostic_release_requires_a_touch_and_only_cancels_preload():
    host = make_host()
    r = host.contact_action(no_motion, end_policy=EndPolicy.PRELOAD)["unload"]
    assert r["steps"] == 0

    def diagnostic(primitive):
        return primitive.move_until_contact("-z", .2, 1., 1.)

    r = host.contact_action(diagnostic, end_policy=EndPolicy.PRELOAD)["unload"]
    assert r["trigger"] == "diagnostic_preload" and r["status"] == "preload_removed"
    assert r["commanded_mm"] == pytest.approx(.049) and r["measured_retreat_mm"] == pytest.approx(0.)
    assert host.port.z == pytest.approx(1.001)


def test_already_reported_abort_survives_a_subsequent_lower_sample():
    host = make_host()

    def diagnostic(primitive):
        primitive.touch = (np.array([0., 0., -1.]), np.zeros(3))
        return Contact(False, None, np.zeros(6), "lateral_limit", dict(reason="lateral_limit", value=6., limit=5.))

    result = host.contact_action(diagnostic, end_policy=EndPolicy.PRELOAD)
    assert result["replan_required"] and result["abort"]["reason"] == "lateral_limit"
    assert result["unload"]["status"] == "aborted" and host.port.t == 0.
    assert host.port.fault is None


def test_no_argument_unload_reduces_contact_load_and_keeps_the_reference():
    h = make_host()
    reference = h.port.reference
    r = h._unload_contact()["unload"]
    assert r["trigger"] == "explicit" and r["mode"] == "combined"
    assert r["status"] == "completed" and r["force_after_N"] <= .35
    assert r["force_reduction_N"] == pytest.approx(1.5 - r["force_after_N"])
    assert 1. <= h.port.z < 1.05 and h.port.reference is reference
    after = h.port.t
    r = h._unload_contact()["unload"]
    assert r["status"] == "unchanged" and h.port.t == after


def test_tighter_workpiece_limit_prevents_explicit_motion_without_latching():
    h = make_host()
    h.port.w[3] = .11
    h.workpiece = SimpleNamespace(contact_limits=dict(moment_Nm=.1))
    result = h._unload_contact()
    assert result["abort"]["reason"] == "moment_limit" and result["replan_required"]
    assert result["unload"]["moment_status"] == "above_limit"
    assert result["unload"]["limits"]["residual_moment_Nm"] == .1
    assert not h.port.fault and h.port.t == 0.


def test_explicit_release_does_not_clear_or_bypass_a_lock():
    host = make_host()
    host.port.fault = "latched"
    host.port.require_motion.side_effect = MotionStop("latched")
    with pytest.raises(MotionStop, match="latched"):
        host._unload_contact()
    assert host.port.fault == "latched" and host.port.t == 0.


def test_hard_stop_precedes_any_release_command():
    h = make_host()
    h.port.m.update(contact_stop_N=10., moment_stop_Nm=8.)
    h.port.w[2] = 10.
    h.workpiece = SimpleNamespace(contact_limits=dict(force_N=2.))
    with pytest.raises(UnloadStop, match="hard stop") as exc:
        h.contact_action(no_motion)
    assert exc.value.result["contacted"] is False and exc.value.unload["force_N"] == 10.
    assert h.port.fault and h.port.t == 0.


def test_lost_grasp_on_last_command_overrides_low_force():
    h = make_host()
    command = h.port.increment
    h.port.increment = lambda *args, **kwargs: dict(command(*args, **kwargs), holding=False)
    with pytest.raises(UnloadStop, match="lost grasp") as exc:
        h._unload_contact()
    assert exc.value.unload["status"] == "stopped"
    assert h.port.fault and h.port.t == h.port.dt


def test_invalid_end_wrench_never_authorizes_a_release_increment():
    h = make_host()
    h.port.w[2] = np.nan
    with pytest.raises(UnloadStop) as exc:
        h.contact_action(no_motion)
    report = exc.value.unload
    assert report["force_status"] == report["moment_status"] == "unknown"
    assert h.port.fault and h.port.t == 0.
    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize("settings", [
    dict(relief_stroke_mm=0), dict(relief_stroke_mm=3.1), dict(direction_deadband_N=0),
    dict(direction_deadband_N=float("nan")),
    dict(lateral_mm=.30), dict(extended_mm=.5), dict(residual_force_N=.2), dict(free_force_N=5.1),
    dict(residual_moment_Nm=2.51), dict(timeout_s=0), dict(max_path_mm=float("nan")), dict(speed_mm_s=.41),
])
def test_unload_limits_reject_invalid_or_weakened_configuration(settings):
    with pytest.raises(ValueError):
        unload_limits(settings)



@pytest.mark.parametrize("mode,delta", [("combined", [.06, 0., .08]), ("lateral", [.1, 0., 0.]),
                                         ("axial", [0., 0., .1])])
def test_force_drives_a_single_stroke_even_at_zero_target_gap(mode, delta):
    point = Point([0., 0., 0.], lambda n: [3., 0., 4., .2, 0., 0.])
    report = point.run(mode)
    assert report["commanded_delta_mm"] == pytest.approx(delta)
    assert report["status"] == "completed" and report["force_reduction_N"] == 0.
    assert report["force_after_N"] == 5. and report["load_level"] == "low_load"
    assert max(map(np.linalg.norm, point.commands)) <= .4 * .008 + 1e-10
    assert sum(map(np.linalg.norm, point.commands)) == pytest.approx(.1)
    assert not report["replan_required"]
    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize("force", [[0., 0., .1], [0., 0., -4.], [.1, -.1, .3], [0., 0., 0.]])
def test_no_motion_from_noise_tension_torque_or_previous_offset(force):
    point = Point([.2, -.2, -.1], lambda n: [*force, .4, 0., 0.])
    r = point.run()
    assert not point.commands and r["status"] == "unchanged"
    assert r["force_after_N"] == pytest.approx(np.linalg.norm(force))
    assert r["force_reduction_N"] == 0.


def test_relief_after_side_seek_never_pressurizes_the_hole():
    point = Point([0., 0., 0.], lambda n: [-3., 0., -2., 0., 0., 0.])
    report = point.run(axis="+x")
    assert report["commanded_delta_mm"] == pytest.approx([-.1, 0., 0.])
    assert report["protection_axis_base"] == [0., 0., -1.]
    assert not point.run(mode="lateral", axis="+x")["steps"]


def test_tare_and_signed_difference_use_norms_not_norm_of_the_delta():
    tare = np.array([4., 3., 1., 0., 0., 0.])
    point = Point([0., 0., 0.], lambda n: tare + ([0., 3., 0., 0., 0., 0.] if n else [0., 0., 2., 0., 0., 0.]))
    _, r = unload(point, tare, "-z", .008)
    assert len(point.commands) == 1 and r["replan_required"]
    assert r["status"] == "partial" and r["reason"] == "force_increased"
    assert r["force_reduction_N"] == -1. and r["force_after_N"] == 3.


def test_no_reversal_or_reacquisition_on_loss_of_support():
    point = Point([0., 0., 0.], lambda n: [0., 0., (-1.)**n * 2., 0., 0., 0.])
    report = point.run()
    assert len(point.commands) == 1 and point.commands[0][2] > 0.
    assert report["reason"] == "reaction_ended" and report["force_reduction_N"] == 0.


def test_lateral_wall_relief_at_inserted_depth_and_zero_target_gap():
    port = Bore(floor=12., start=8., side=3., noise=0., lag_s=0.)
    port.w[0] = 3.
    port.require_motion = Mock()
    host = BoreHost(port)
    report = host._unload_contact()["unload"]
    assert report["target_gap_before_mm"] == pytest.approx([0., 0., 0.])
    assert port.x == pytest.approx(.1) and port.z == 8.
    assert report["status"] == "completed" and not port.fault
    assert report["force_reduction_N"] == pytest.approx(1.)
    assert report["force_after_N"] == pytest.approx(2.)


def test_explicit_relief_limits_measured_motion_independently_of_commands():
    point = Point([0., 0., 0.], lambda n: [0., 0., 2., 0., 0., 0.])
    advance = point.command

    def drift(dx):
        point.tip[2] += .101
        return advance(dx)

    point.command = drift
    r = point.run()
    assert len(point.commands) == 1 and r["status"] == "partial"
    assert r["reason"] == "measured_travel_limit" and r["replan_required"]
