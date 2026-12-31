"""Offline force policy tests on the numerical peg and simulated controller."""

from types import SimpleNamespace

import numpy as np
import pytest
from test_jaka_auto_tare_v6 import untared as untared
from test_jaka_seek_v5 import held as held
from test_jaka_structured import isolate as isolate, station as station

from simulation.controller import Controller
from src.control.primitives import ContactPrimitives, MotionStop, contact_limits
from src.planning.workpiece import Workpiece


def part(**fields):
    return Workpiece.parse(dict(name="test", section=dict(shape="circle", diameter_mm=10), **fields))


def test_legacy_target_has_no_measured_force_effect():
    with pytest.warns(DeprecationWarning, match="max_target_force_N"):
        old = part(max_force_N=1.5)
    assert old.max_force_N == old.max_target_force_N == old.limit_force(2.) == 1.5
    assert old.summary() == part(max_target_force_N=1.5).summary()
    assert old.contact_limits is None and "max_force_N" not in old.summary()
    with pytest.raises(ValueError, match="only max_target_force_N"):
        part(max_target_force_N=1.5, max_force_N=1.5)


@pytest.mark.parametrize("limits", [
    {"typo": 1.}, {"force_N": False}, {"lateral_N": 0}, {"moment_Nm": -1.},
    {"force_N": float("nan")}, {"moment_Nm": float("inf")}, [],
])
def test_invalid_contact_limits(limits):
    with pytest.raises(ValueError, match="contact_limits"):
        part(contact_limits=limits)


def test_measured_limits_are_independent_and_only_tighten_station(held):
    b, _ = held
    assert b.h.effective_contact_limits() == dict(force_N=50., lateral_N=30., moment_Nm=5.)
    assert b.p.m["unload_limits"]["residual_moment_Nm"] == 2.5
    assert b.p.m["unload_limits"]["free_moment_Nm"] == 1.
    b.p.m["contact_limits"]["lateral_N"] = 3.
    b.h.workpiece = part(max_target_force_N=1., contact_limits=dict(lateral_N=4., moment_Nm=.3))
    assert b.h.effective_contact_limits() == dict(force_N=50., lateral_N=3., moment_Nm=.3)
    assert b.p.m["contact_limits"] == dict(force_N=50., lateral_N=3., moment_Nm=5.)
    assert contact_limits(legacy=True) == dict(force_N=6., lateral_N=2.5, moment_Nm=.75)
    with pytest.raises(ValueError):
        contact_limits(dict(force_N=50.1))


def test_all_overloads_remain_visible_during_release():
    c = ContactPrimitives(None, None, limits=dict(force_N=2., lateral_N=1., moment_Nm=.3))
    w = np.array([2., 0., 2., .4, 0., 0.])
    axis = np.array([0., 0., -1.])
    assert c.excess(w, axis).info["reason"] == "force_limit"
    assert {e.info["reason"] for e in c.excesses(w, axis)} == {"force_limit", "moment_limit", "lateral_limit"}


CONTACT_ACTIONS = [
    dict(skill="move_to_contact", max_dist_mm=3.),
    dict(skill="act_on_contact", state="unresolved_jam"),
    dict(skill="probe_contact", axis="x_mm"),
    dict(skill="apply_correction", direction="+x"),
    dict(skill="act_on_contact", force_N=1.),
    dict(skill="verify_bottom"),
]


@pytest.mark.parametrize("action", CONTACT_ACTIONS)
@pytest.mark.parametrize("constraint", [dict(max_target_force_N=.8), dict(contact_limits=dict(force_N=.8))])
def test_incompatible_request_is_rejected_before_tare_or_motion(untared, action, constraint):
    b, arm, tare = untared
    if action["skill"] == "verify_bottom" and "max_target_force_N" in constraint:
        # The former 4 N press has gone. Use a cap below the 0.4 N probe minimum.
        constraint = dict(max_target_force_N=.3)
    b.h.workpiece = part(**constraint)
    if action["skill"] not in ("move_to_contact", "act_on_contact") or "state" in action:
        # These operations require a previous tare and cannot auto-tare.
        b.p.reference = arm.reference.copy()
    reference = b.p.reference
    start = arm.pose.copy()
    receipt = b.send(action)["last_result"]
    assert receipt["status"] == "blocked" and receipt["data"]["executed"] is False, receipt
    assert "force" in str(receipt["issues"]) or "force" in receipt["data"].get("detail", ""), receipt
    tare.assert_not_called()
    assert not b.ep.robot_calls and b.p.reference is reference
    np.testing.assert_array_equal(arm.pose, start)


@pytest.mark.parametrize("action", CONTACT_ACTIONS)
def test_each_contact_skill_and_release_use_the_workpiece_moment(held, action):
    b, arm = held
    b.h.workpiece = part(contact_limits=dict(moment_Nm=.03))
    arm.pose[2, 3] = .1405
    arm.pose[0, 3] = .000025  # The virtual plane produces 1 N lateral force and 0.04 Nm.
    receipt = b.send(action)["last_result"]
    assert receipt["status"] == "partial", receipt
    abort = receipt["data"]["abort"]
    assert abort["reason"] == "moment_limit" and abort["limit"] == .03
    release = receipt["data"]["unload"]
    assert release["status"] == "aborted" and release["steps"] == 0 and release["limits"]["residual_moment_Nm"] == .03
    assert b.p.m["unload_limits"]["residual_moment_Nm"] == 2.5


@pytest.mark.parametrize("pattern", ["straight", "wiggle", "spiral"])
def test_workpiece_measured_limit_applies_to_all_patterns(held, pattern):
    b, _ = held
    b.h.workpiece = part(contact_limits=dict(force_N=2.))
    with pytest.raises(ValueError, match="feed"):
        b.h.check_contact_force("guarded_insert", dict(f_down=2.1, search_pattern=pattern))
    b.h.check_contact_force("guarded_insert", dict(f_down=2., search_pattern=pattern))


def test_lower_workpiece_limit_checks_first_packet_before_motion():
    obs = dict(time_s=.01, tcp_pos_m=np.zeros(3), target_m=np.zeros(3),
               tcp_quat_wxyz=np.array([1., 0., 0., 0.]), limited=False,
               wrench_world=np.array([0., 0., 2., 0., 0., 0.]))
    c = ContactPrimitives(lambda: obs, lambda *_: pytest.fail("sent a spiral command above the limit"),
                          limits=dict(force_N=1.5))
    result = c.guarded_insert("-z", 1., {}, "spiral", 5.)
    assert result.force_trace_summary["abort"]["reason"] == "force_limit"


def test_feed_default_obeys_target_cap_without_turning_it_into_an_abort(held):
    b, arm = held
    arm.floor = 4.
    b.h.workpiece = part(max_target_force_N=1.5)
    receipt = b.send(dict(skill="act_on_contact", target_depth_mm=4.))["last_result"]
    assert receipt["status"] == "ok", receipt
    trace = b.h.insertion["force_trace_summary"]
    assert trace["axial_resistance_N"] == 1.5
    assert trace["peak_axial_n"] > 1.5 and not trace["abort"]


def test_measured_limit_stops_at_contact_with_lower_target(held):
    b, _ = held
    b.h.workpiece = part(max_target_force_N=1., contact_limits=dict(force_N=1.5))
    receipt = b.send(dict(skill="move_to_contact", max_dist_mm=3.))["last_result"]
    assert receipt["status"] == "partial", receipt
    abort = receipt["data"]["abort"]
    assert abort["reason"] == "force_limit" and abort["limit"] == 1.5
    assert abort["value"] == pytest.approx(2.)
    assert receipt["data"]["unload"]["status"] == "aborted" and not b.s.over


def test_bottom_probe_threshold_respects_target_and_measured_protection(held):
    b, _ = held
    b.h.workpiece = part(max_target_force_N=3.)
    assert b.h.check_contact_force("verify_bottom", {}) == 1.
    b.h.workpiece = part(max_target_force_N=.8)
    assert b.h.check_contact_force("verify_bottom", {}) == .8
    b.h.workpiece = part(max_target_force_N=3., contact_limits=dict(force_N=.9))
    with pytest.raises(ValueError, match="contact_limits"):
        b.h.check_contact_force("verify_bottom", {})


@pytest.mark.parametrize("index,limit", [(0, 80.), (5, 8.)])
@pytest.mark.parametrize("tared", [True, False])
@pytest.mark.parametrize("first_packet", [True, False])
def test_sim_hard_stop_precedes_local_abort(index, limit, tared, first_packet):
    wrench = np.zeros(6)
    wrench[index] = limit / 2 if tared else limit
    row = dict(time_s=.01, tcp_pos_m=np.zeros(3), tcp_quat_wxyz=np.array([1., 0., 0., 0.]),
               limited=False, wrench_world=wrench)
    start = row if first_packet else dict(row, wrench_world=np.zeros(6))
    device = SimpleNamespace(period_s=.01, engine="jaka", read=lambda: start, increment=lambda *a, **kw: row)
    port = Controller(device)
    if tared:
        port.reference = -wrench
    with pytest.raises(MotionStop, match="wrench hard stop"):
        with port.action(contact=True):
            port.increment(np.zeros(3))
    assert port.fault and port.step == int(not first_packet)
    with pytest.raises(MotionStop):
        port.require_motion()
