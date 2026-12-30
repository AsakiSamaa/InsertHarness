"""Layered exits, unloading, stop detection and the active bottom check on a numerical bore.

The bore has compliance, friction, sensor lag, noise and recorded packet jitter. These
numbers are assumptions, not measurements of the real part. No SDK or device access.
"""
import json
from pathlib import Path

import numpy as np
import pytest
from virtual_bore import Bore, BoreHost

from skills.contact_end import EndPolicy
from src.control.bottom_check import bottom_check, bottom_verdict
from src.control.primitives import Compliance, ContactAbort, MotionStop
from src.control.unload import HOLD_N
from src.planning.workpiece import Workpiece


def feed(target=None, *, seed=0, align=0.0, **bore):
    port = Bore(seed=seed, **bore)
    host = BoreHost(port)
    args = Compliance(radius=1.0, timeout_s=60.0, align_deg=align)
    result = host.contact_action(lambda c: c.guarded_insert(
        "-z", 2.0, args, "none", target, travel_limit_mm=20.0 if target is None else None), approach="-z")
    return port, host, result


def check(host, **kwargs):
    result = host.contact_action(lambda c: bottom_check(c, 2.0), approach="-z",
                                 end_policy=EndPolicy.PRELOAD, bottom=True)
    depth = result["seats"][0]["z_down_mm"] if result["seats"] else None
    return result, bottom_verdict(result, depth_mm=depth, **kwargs)


@pytest.mark.parametrize("bore", [
    dict(), dict(friction=0.8), dict(side=0.4), dict(side=1.0), dict(k=10.0), dict(k=100.0), dict(phantom=0.6),
    dict(dt=0.05, lag_s=0.0)], ids=str)
def test_true_floor_is_a_candidate_with_late_packets(bore):
    port, _, result = feed(late=True, seed=3, **bore)
    assert result["force_trace_summary"]["reason"] == "bottom_candidate"
    assert result["inserted_depth"] == pytest.approx(12.0, abs=0.05)
    assert not result["success"] and port.fault is None
    report = result["unload"]
    assert report["status"] == "position" and report["steps"] == 0
    assert report["before_tcp_base_mm"] == report["after_tcp_base_mm"]
    assert -report["after_tcp_base_mm"][2] == pytest.approx(result["inserted_depth"])
    assert result["unloaded_mm"] == report["path_mm"] == 0.


@pytest.mark.parametrize("target,reason", [(12.0, "seated"), (12.8, "bottom_candidate"), (15.0, "jam")])
def test_known_depth_separates_estimate_error_from_a_shallow_stop(target, reason):
    assert feed(target, late=True)[2]["force_trace_summary"]["reason"] == reason


def test_feed_compliance_can_yield_but_the_end_never_chases_a_phantom_load():
    port, _, result = feed(side=1.0)
    assert result["unload"]["status"] == "position" and 0 < port.x < 0.31
    assert result["unload"]["steps"] == 0
    port, _, result = feed(phantom=0.6)
    report = result["unload"]
    assert report["trigger"] == "none" and "hint" not in report
    assert report["lateral_N"] == pytest.approx(.6, abs=.1)
    assert report["before_tcp_base_mm"][0] == pytest.approx(port.x)
    np.testing.assert_array_equal(report["measured_lateral_mm"], np.zeros(3))
    np.testing.assert_array_equal(report["commanded_delta_mm"], np.zeros(3))


def test_above_residual_load_does_not_imply_an_abort_or_new_motion():
    port = Bore(phantom=HOLD_N + 0.4, start=1.0)
    host = BoreHost(port)
    result = host.contact_action(lambda c: c.guarded_insert("-z", 2.0, Compliance(radius=1.0), "none", None,
                                                            travel_limit_mm=20.0, resume=True), approach="-z")
    report = result["unload"]
    assert report["force_N"] > report["limits"]["residual_force_N"] == HOLD_N
    assert report["load_level"] == "above_limit" and not result["replan_required"]
    assert report["steps"] == 0 and report["status"] == "position" and not port.fault


def test_local_limits_return_a_reason_and_the_next_action_still_runs():
    port = Bore(start=1.0)
    port.m["contact_limits"] = dict(force_N=6.0, moment_Nm=0.75, lateral_N=0.8)
    port.side = 1.6
    host = BoreHost(port)

    def go(c):
        return c.guarded_insert("-z", 2.0, Compliance(radius=1.0), "none", None, travel_limit_mm=20.0, resume=True)

    result = host.contact_action(go, approach="-z")
    assert result["abort"]["reason"] == "lateral_limit" and result["abort"]["value"] > result["abort"]["limit"]
    assert result["force_trace_summary"]["reason"] == "lateral_limit" and port.fault is None
    assert result["replan_required"] and result["unload"]["status"] == "aborted"
    assert result["unload"]["steps"] == result["unload"]["path_mm"] == 0
    port.side = 0.0
    port.w[:] = 0  # Let the lagging sensor settle between actions.
    assert host.contact_action(go, approach="-z")["force_trace_summary"]["reason"] == "bottom_candidate"


def test_an_uncaught_local_limit_is_still_a_hard_stop():
    assert issubclass(ContactAbort, MotionStop)
    port = Bore()
    with pytest.raises(MotionStop):
        BoreHost(port).contact_action(lambda c: (_ for _ in ()).throw(ContactAbort("force_limit", 7, 6)))
    assert "force_limit" in port.fault


@pytest.mark.parametrize("bore,expected,verdict", [
    (dict(friction=0.8), 12.0, "seated_confirmed"),
    (dict(k=10.0, side=0.6), 12.0, "seated_confirmed"),
    (dict(floor=11.0), 12.0, "false_floor"),
    (dict(step_mm=8.0), 12.0, "false_floor"),
    (dict(wedge=7.0), None, "jam"),
    (dict(), None, "floor_like"),
], ids=str)
def test_bottom_check_on_known_supports(bore, expected, verdict):
    port, host, first = feed(late=True, seed=5, **bore)
    assert first["force_trace_summary"]["reason"] == "bottom_candidate"  # The passive stop looks alike.
    result, outcome = check(host, expected_mm=expected, datum="contact")
    assert outcome["verdict"] == verdict, outcome
    report = result["unload"]
    assert port.fault is None and report["trigger"] == "diagnostic_preload"
    assert report["measured_retreat_mm"] == pytest.approx(0., abs=1e-8)
    if "step_mm" in bore:
        # The step cleared during verification. There is no offset to withdraw.
        assert report["status"] == "unchanged" and report["steps"] == 0
    else:
        assert report["status"] == "preload_removed" and report["target_restored"]
        assert report["commanded_mm"] == pytest.approx(-report["target_gap_before_mm"][2])
    assert report["preload_release_verified"] is None


def test_verdict_needs_every_source():
    row = dict(stage="seat", force_N=2.0, z_down_mm=12.0, normal_N=2.0, side_N=0.1, tip_bending_Nmm=1.0)
    data = dict(seats=[row, dict(row, z_down_mm=12.02)], lift=dict(peak_tension_N=0.2), compliance_mm_N=0.05,
                reason="completed")

    def verdict(**kw):
        return bottom_verdict(dict(data, **kw.pop("data", {})), **dict(dict(depth_mm=12.0, expected_mm=12.0,
                                                                            datum="contact"), **kw))["verdict"]

    assert verdict() == "seated_confirmed"
    assert verdict(datum="visual") == verdict(expected_mm=None) == verdict(datum=None) == "floor_like"
    assert verdict(depth_mm=0.2) == "not_inserted"
    assert verdict(expected_mm=12.5) == "false_floor" and verdict(expected_mm=11.5) == "inconclusive"
    assert verdict(max_compliance_mm_N=0.02) == "jam"
    assert verdict(data=dict(reason="timeout")) == "inconclusive"
    assert verdict(data=dict(reason="gripped")) == "bound_at_depth"
    assert verdict(data=dict(reason="gripped"), datum="visual") == "jam"
    assert verdict(data=dict(seats=[row, dict(row, z_down_mm=11.8)])) == "jam"


def test_workpiece_narrows_limits_and_rejects_bad_files():
    folder = Path(__file__).resolve().parents[1] / "config/parts"
    parts = {p.stem: Workpiece.load(p) for p in folder.glob("*.json")}
    square = parts["square_peg.example"]
    assert square.yaw_period_deg == 90 and square.yaw_error_deg(1.0, 89.0) == pytest.approx(-2.0)
    assert square.outer_radius_mm == pytest.approx(5 * np.sqrt(2)) and square.limit_force(9.0) == 5.0
    assert parts["round_peg.example"].yaw_error_deg(10, 70) == 0
    good = json.loads((folder / "square_peg.example.json").read_text())
    for change in (dict(section=dict(shape="star")), dict(hole_depth_mm=-1), dict(max_force_N=True),
                   dict(unknown=1), dict(section=dict(shape="polygon", sides=2, across_flats_mm=5)),
                   dict(section=dict(shape="outline", points_mm=[[0, 0], [0, 1], [1, 0]], symmetry=1))):
        with pytest.raises(ValueError):
            Workpiece.parse(dict(good, **change))
