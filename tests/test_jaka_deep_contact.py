"""Offline VirtualPeg regressions using a simulated load plane."""

import json
from unittest.mock import patch

import numpy as np
import pytest
from src.control.primitives import MotionStop
from test_jaka import CONFIG
from test_jaka_active_contact import fixture
from test_jaka_decisions import call
from test_jaka_structured import station  # noqa: F401

from src.calibration.calibration import load_calibration
from harness.decisions import Objective
from harness.review import _parse, _preflight
from src.safety.table_guard import guard_wrench
from skills.tcp import Contact


def feed(f, state=None):
    obj = Objective(f.s, "act_on_contact" if state else "attempt_insertion", {"state": state} if state else {})
    name, params = _parse("peg_in_hole", obj.proposal())
    obj.validate(f.host, name, params)
    _preflight(f.host, name, params)
    obj.validate(f.host, name, params)
    f.host._resuming = params.pop("resume", False)
    try:
        result = f.host._guarded_insert(**params)
    finally:
        f.host._resuming = False
    f.log.record(f.host, obj.name, result)
    return result


def test_deep_jam_signed_rotation_correction_and_straight_resume():
    f = fixture()
    f.host.depth_report = dict(accepted=True, depth_mm=10.0)
    f.p.floor = 7.256
    jam = feed(f)
    assert jam["force_trace_summary"]["reason"] == "jam"
    assert jam["inserted_depth"] == pytest.approx(7.256, abs=0.02)
    result, state = f.cycle("probe_contact", axis="ry_mrad")
    assert result["reason"] == "returned" and result["unloaded_mm"] == 0.
    # The numerical peg exactly tracks its target. No extra withdrawal is justified.
    assert result["unload"]["status"] == "unchanged" and result["unload"]["steps"] == 0
    assert result["unload"]["before_tcp_base_mm"] == result["unload"]["after_tcp_base_mm"]
    assert 100 - result["tip_after_mm"][2] == pytest.approx(jam["inserted_depth"], abs=.02)
    assert f.log.brief()["probe"]["paired"]
    assert [leg["actual_H_mm_mrad"][4] for leg in state["probe_history"]] == pytest.approx([1, -1])
    assert all(leg["return_drift"]["stable"] for leg in state["probe_history"])
    assert f.cycle("apply_correction", direction="-ry")[0]["executed"]
    start = 100.0 - f.p.tcp()[2, 3] * 1000
    assert start > 7
    for choice in (None, "rim_blocked"):
        with pytest.raises(ValueError, match="start outside"):
            feed(f, choice)
    f.p.floor = 10.0  # Emulate removal of the obstruction after correction.
    result = feed(f, "entered")
    trace = result["force_trace_summary"]
    assert trace["resumed"] and not trace["search_started"] and result["success"]
    assert result["inserted_depth"] == pytest.approx(10, abs=0.02)
    assert trace["feed_after_entry_mm"] == pytest.approx(result["inserted_depth"] - start)


@pytest.mark.parametrize("depth", [2.499, 2.501, 7.256])
def test_local_cycle_at_measured_depth_and_no_new_stroke(depth):
    f = fixture()
    f.host.depth_report = None
    f.p.pose[2, 3] = (140 - depth) / 1000
    f.p.floor = depth + 0.05
    assert f.cycle("probe_contact", axis="x_mm")[0]["reason"] == "returned"
    assert f.log.brief()["tip_H_mm"][2] == pytest.approx(f.p.floor, abs=0.011)
    f.p.floor = 40
    f.host.geometry["peg"]["support_z_mm"] = 90.0  # mouth 100 - support 90 - tolerance 1
    result = feed(f, "entered")
    assert result["force_trace_summary"]["reason"] == "travel_limit"
    assert not result["success"] and result["inserted_depth"] == pytest.approx(9)


def test_unpaired_probe_does_not_select_or_restrict_correction_axis():
    f = fixture()
    read = f.p.read

    def drift():
        row = read()
        if (row["wrench_world"][2] > f.p.reference[2] and abs(row["tcp_pos_m"][0]) < 1e-8
                and any(tip[0] > 1e-5 for tip in f.p.under_load)):
            row["wrench_world"][0] += .75
        return row

    f.p.read = drift
    result, state = f.cycle("probe_contact", axis="x_mm")
    assert result["reason"] == "return_drift_exceeded" and len(state["probe_history"]) == 1
    assert not f.log.brief()["probe"]["paired"]
    assert state["local_response"]["J"] is None
    assert f.log.brief()["probe"]["legs"][0]["axis"] == "x_mm"
    f.p.read = read
    assert f.cycle("apply_correction", direction="+y")[0]["executed"]
    assert f.cycle("apply_correction", direction="-y")[0]["executed"]


def test_deep_reacquisition_preserves_force_stop_and_remaining_clearance():
    f = fixture()
    f.p.pose[2, 3] = 0.1155  # 24.5 mm into the nominal stroke
    f.p.floor = 26
    r, _ = f.cycle("probe_contact", axis="x_mm")
    assert not r["executed"] and 100 - r["tip_after_mm"][2] == pytest.approx(25)
    f.p.pose[2, 3] = 0.132
    f.p.pose[0, 3] = 0.0001  # 4 N lateral reaction under load in this fixture
    f.p.floor = 8.05
    r, state = f.cycle("probe_contact", axis="ry_mrad")
    assert not r["executed"] and r["reason"] == "lateral_limit" and r["abort"]["value"] > 2.5
    assert r["unload"]["status"] == "aborted" and f.log.brief()["consecutive_aborts"] == 1
    assert r["unload"]["steps"] == r["unload"]["path_mm"] == 0
    assert r["replan_required"] and not f.p.fault
    assert r["tip_after_mm"] == pytest.approx(f.p.under_load[-1] * 1000.)


def test_recover_contact_keeps_prior_depth_limit():
    f = fixture()
    f.p.pose[2, 3] = 0.132  # 8 mm into a stroke already limited to 8.25 mm
    f.p.floor = 10
    f.host.insertion = dict(force_trace_summary=dict(target_depth_mm=8.25))
    obj = Objective(f.s, "recover_contact", {})
    name, params = _parse("peg_in_hole", obj.proposal())
    obj.validate(f.host, name, params)
    _preflight(f.host, name, params)
    result = f.host._move_until_contact(**params)
    assert not result["contacted"] and 100 - result["tip_after_mm"][2] == pytest.approx(8.25)


def bind_virtual_peg(b, arm):
    """Use the station motion checks with VirtualPeg feedback and no live hardware."""
    h, p, v = b.h, b.p, b.v
    b.explicit_review = h.holding = v.holding = True
    b.s.peg_from_empty = False  # Virtual held start uses the verified fixture profile.
    row = p.read()
    row["hand"] = dict(row["hand"], dm_grasp=2)
    p.m = load_calibration(CONFIG.with_name("jaka.peg.local.json"), motion_profile="insertion").cfg["motion"]
    p.m["wrench_validation"] = dict(passed=True)
    p.profile, p.wrench_packets = arm.profile, arm.wrench_packets
    p.pose, p.offset, p.reference, p.action = arm.pose, arm.offset, arm.reference, arm.action
    p.read = lambda: dict(row, **dict(arm.read(), open=False))
    v.tool = v.tool[0], tuple(p.offset)
    v.grasp = dict(hand_to_tip_mm=p.offset, axis=np.array([0., 0., 1.]), status="valid")
    p.contact = True

    def advance(*args, **kwargs):
        packet = arm.increment(*args, **kwargs)
        p.check_pose(p.pose)
        guard_wrench(p.m, packet["wrench_world"], p.reference, p.contact)
        return packet

    p.increment = advance


@pytest.mark.parametrize("known", [True, False])
def test_structured_deep_jam_via_agent_and_dispatch(station, known):  # noqa: F811
    """Use the real planner and station bounds, with virtual motion and grip feedback."""
    b, f = station, fixture()
    h, p, arm = b.h, b.p, f.p
    bind_virtual_peg(b, arm)
    b.s.tip_report = f.s.tip_report
    h.geometry, h.depth_report = f.host.geometry, None
    h.geometry["peg"].pop("support_z_mm", None)

    def send(skill, **params):
        b.ep.turns += 1
        b.ep.rec.event(dict(kind="reply", calls=["run_plan"], turn=b.ep.turns))
        request = call("run_plan", action=dict(skill=skill, **params))
        request["id"] = f"contact-{b.ep.turns}"
        reply = json.loads(b.ep._answer(request))
        assert reply["event"] == "contact_feedback", reply["last_result"]
        assert not h._resuming
        return reply["contact_evidence"]

    with patch.object(h, "contact_action", Contact.contact_action.__get__(h)), patch.object(
        h, "dispatch", wraps=h.dispatch
    ) as dispatch:
        arm.floor = 7.256
        first = send("act_on_contact", target_depth_mm=10.0) if known else send("act_on_contact")
        assert first["stop_reason"] == ("advance_stall" if known else "quiet_stop")
        assert "options_by_hypothesis" not in first and "current_contact" in first
        assert send("probe_contact", axis="ry_mrad")["probe"]["paired"]
        assert send("apply_correction", direction="-ry")["executed"]
        arm.floor = 10.0
        last = send("act_on_contact", state="entered")
        assert last["controller"]["resumed"]
        assert last["stop_reason"] == ("target_window" if known else "quiet_stop")
        assert "success" not in last["controller"] and last["stop_observation"]["window_samples"] > 1
        calls = [call.args[2] for call in dispatch.call_args_list if call.args[0] == "guarded_insert"]
        assert len(calls) == 2 and all("resume" not in args for args in calls)
        assert b.ep.stop.choose_action.call_count == 0
        # Invalid contact plan: no command, no fake interruption, no erased feed.
        prior = h.insertion
        prev_step = p.step
        blocked = b.send(dict(skill="act_on_contact", target_depth_mm=100))
        assert blocked["last_result"]["status"] == "blocked", blocked
        assert blocked["last_result"]["data"]["executed"] is False
        assert h.insertion is prior and p.step == prev_step


def test_optical_depth_does_not_select_the_stroke_and_search_keeps_explicit_target(station):  # noqa: F811
    b = station
    b.h.depth_report = dict(accepted=True, depth_mm=22., conflict=False)
    proposal = Objective(b.s, "attempt_insertion", {}).proposal()
    assert proposal["travel_limit_mm"] == 25. and "z_target" not in proposal
    b.v.target_depth = 8.
    for state in ("rim_blocked", "entered"):
        assert Objective(b.s, "act_on_contact", dict(state=state)).proposal()["z_target"] == 8.
    assert Objective(b.s, "act_on_contact", dict(state="entered", target_depth_mm=9.)).proposal()["z_target"] == 9.


def test_mouth_is_kept_without_table():
    from src.safety.table_guard import region_for

    region = region_for(dict(center_mm=[0, 0, -20], radius_mm=7), {}, 1)
    assert region.mouth[2] == -20 and region.support_z is None
    assert region.contains([0, 0, -27.256], contact=True)
