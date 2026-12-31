"""Optional first-touch through run_plan, using the numerical arm and a load plane."""

from unittest.mock import patch

import numpy as np
import pytest
from test_jaka_decisions import VirtualPeg
from test_jaka_deep_contact import bind_virtual_peg
from test_jaka_structured import protect, station  # noqa: F401

from skills.tcp import Contact


@pytest.fixture
def held(station, monkeypatch):  # noqa: F811
    """A tared tip 2 mm above a known mouth. No prior contact or depth estimate."""
    protect(monkeypatch)
    b, arm = station, VirtualPeg()
    h = b.h
    arm.pose[2, 3] = 0.142
    arm.reference[:] = [0.4, -0.2, 0.6, 0, 0, 0]
    bind_virtual_peg(b, arm)
    b.s.tip_report = dict(hand_to_tip_mm=arm.offset)
    h.geometry = dict(hole=dict(center_mm=[0, 400, 100], radius_mm=6, confidence="low"))
    b.v.grasp.update(grasp_id="virtual-grasp", peg_id="virtual-peg")
    b.v.active["hole"] = dict(h.geometry["hole"], id="virtual-hole", result_id="visual-rim")
    b.store.issued.add("visual-rim")
    with patch.object(h, "contact_action", Contact.contact_action.__get__(h)):
        yield b, arm
    b.ep.stop.choose_action.assert_not_called()


def seek(b, distance, **params):
    reply = b.send(dict(skill="move_to_contact", max_dist_mm=distance, **params))
    receipt = reply["last_result"]
    assert reply["event"] == "contact_feedback" and receipt["status"] == "ok", receipt
    assert receipt["skill"] == "move_to_contact"
    photo = reply["observations"][-1]
    assert photo["after_result_id"] == receipt["result_id"] and photo["available"]
    assert {im["camera"] for im in reply["images"] if im["obs_id"] == photo["obs_id"]} == {"over_shoulder", "wrist"}
    data = receipt["data"]
    assert data["actual_tcp_mm"] == pytest.approx(reply["actual_tcp"]["xyz_mm"])
    return data


@pytest.mark.parametrize("preload", [False, True])
def test_correction_requires_live_preload_instead_of_a_previous_probe(held, preload):
    b, arm = held
    arm.pose[2, 3] = .1405
    arm.floor = 0. if preload else 3.
    assert not b.s.contact_log.state
    result = b.send(dict(skill="apply_correction", direction="+y", amount=.02))
    assert result["contact_evidence"]["executed"] is preload
    assert arm.tcp()[1, 3] * 1000 == pytest.approx(399.98 if preload else 400.)
    if not preload:
        assert result["contact_evidence"]["stop_reason"] == "insufficient_axial_preload"


def test_first_packet_limit_preserves_abort_without_fitting_a_trace(held):
    b, arm = held
    arm.pose[2, 3] = .140
    arm.pose[0, 3] = .0008
    reply = b.send(dict(skill="move_to_contact", max_dist_mm=3))
    receipt = reply["last_result"]
    assert receipt["status"] == "partial"
    assert receipt["data"]["abort"]["reason"] == "lateral_limit"
    assert receipt["data"]["abort"]["consecutive"] is None
    assert "no_new_contact_evidence" in receipt["issues"] and not b.s.over


def test_touch_retains_measured_tip_and_allows_immediate_deep_probe(held):
    b, arm = held
    arm.floor = 3.25
    data = seek(b, 6)
    assert data["result"] == "contact"
    assert data["position_frame"] == "base"
    assert data["contact_wrench"]["frame"] == "H" and data["contact_wrench"]["origin"] == "peg_tip"
    # The first sample at or beyond the ideal plane, at most one discrete command past it.
    assert 5.25 - 1e-9 <= data["travel_mm"] <= 5.25 + data["speed_mm_s"] * arm.dt + 1e-9
    tip = data["contact_pose_mm"]
    assert tip == pytest.approx([0, 400, 102 - data["travel_mm"]], abs=1e-8)
    assert tip == pytest.approx(arm.under_load[0] * 1000, abs=1e-8)
    assert data["relative_to_mouth_mm"] == pytest.approx(100 - tip[2])
    assert data["peak_axial_N"] == pytest.approx(2)
    assert data["contact_wrench"]["force_N"] == pytest.approx([0, 0, -2])
    assert data["contact_wrench"]["moment_Nmm"] == pytest.approx([0, 0, 0])
    assert data["unloaded_mm"] == 0
    assert data["actual_tcp_mm"][2] == pytest.approx(tip[2] + data["unloaded_mm"])
    assert b.h.insertion is None and not b.s.contact_log.probes
    assert b.ep.robot_calls["move_until_contact"] == 1
    assert b.h.geometry["hole"]["center_mm"] == [0, 400, 100]
    probe = b.send(dict(skill="probe_contact", axis="ry_mrad"))
    assert probe["contact_evidence"]["probe"]["paired"], probe["last_result"]
    corrected = b.send(dict(skill="apply_correction", direction="-ry"))
    assert corrected["contact_evidence"]["executed"], corrected["last_result"]


@pytest.mark.parametrize("seek_first", [False, True])
def test_direct_feed_and_travel_without_contact_both_allow_insertion(held, seek_first):
    b, arm = held
    arm.floor = 4
    if seek_first:
        data = seek(b, 0.5, direction=[0, 0, -1])
        assert data["result"] == "no_contact"
        assert data["travel_mm"] == pytest.approx(0.5)
        assert data["actual_tcp_mm"] == pytest.approx([0, 400, 101.5])
        assert data["contact_pose_mm"] is data["contact_wrench"] is data["relative_to_mouth_mm"] is None
        assert data["unloaded_mm"] == pytest.approx(0)
        assert b.h.insertion is None and not b.s.possible_contact
    reply = b.send(dict(skill="act_on_contact", target_depth_mm=4))
    assert reply["last_result"]["status"] == "ok", reply["last_result"]
    assert reply["contact_evidence"]["stop_reason"] == "target_window"
    assert b.ep.robot_calls.get("move_until_contact", 0) == int(seek_first)
    assert b.ep.robot_calls["guarded_insert"] == 1


def test_unobstructed_seek_inside_hole_can_continue_from_actual_depth(held):
    b, arm = held
    arm.floor = 6
    data = seek(b, 5.25)
    assert data["result"] == "no_contact"
    assert data["actual_tcp_mm"][2] == pytest.approx(96.75)
    reply = b.send(dict(skill="act_on_contact", state="entered", target_depth_mm=6))
    assert reply["last_result"]["status"] == "ok", reply["last_result"]
    controller = reply["contact_evidence"]["controller"]
    assert controller["resumed"] and reply["contact_evidence"]["measured_dz_mm"] == pytest.approx(2.75, abs=0.02)


def test_zero_axis_neither_moves_nor_invalidates_an_observed_probe(held):
    b, arm = held
    assert seek(b, 3)["result"] == "contact"
    probe = b.send(dict(skill="probe_contact", axis="x_mm"))
    assert probe["contact_evidence"]["probe"]["paired"], probe["last_result"]
    before = arm.pose.copy()
    time, revision = arm.t, b.s.contact_log.revision
    reply = b.send(dict(skill="move_to_contact", max_dist_mm=3, direction=[0, 0, 0]))
    assert arm.t == time and b.s.contact_log.revision == revision
    np.testing.assert_array_equal(arm.pose, before)
    assert reply["event"] == "invalid_plan" and not reply["attempted_steps"]
    corrected = b.send(dict(skill="apply_correction", direction="+x"))
    assert corrected["contact_evidence"]["executed"], corrected["last_result"]


def test_new_no_contact_motion_cannot_replay_a_previous_load_or_probe(held):
    b, arm = held
    assert seek(b, 3)["result"] == "contact"
    assert b.send(dict(skill="probe_contact", axis="x_mm"))["contact_evidence"]["probe"]["paired"]
    arm.floor = 5
    data = seek(b, 0.5)
    assert data["result"] == "no_contact" and data["contact_wrench"] is None
    assert b.s.contact_log.state is None and not b.s.contact_log.current_probe()[0]
    assert b.v.history_ref is None


def test_lateral_limit_ends_the_action_and_keeps_the_session(held):
    b, arm = held
    assert seek(b, 3)["result"] == "contact"
    arm.pose[2, 3] += .0005  # Start a fresh approach, independent of the previous retained endpoint.
    arm.pose[0, 3] = 0.0008  # VirtualPeg produces 32 N of lateral load at next touch.
    reply = b.send(dict(skill="move_to_contact", max_dist_mm=3))
    receipt = reply["last_result"]
    assert receipt["status"] == "partial" and receipt["issues"] == ["lateral_limit"]
    assert receipt["data"]["result"] == "aborted" and b.s.possible_contact and not b.s.over
    assert receipt["data"]["unload"]["status"] == "aborted"
    arm.pose[0, 3] = 0
    assert seek(b, 3)["result"] == "contact" and b.s.contact_log.aborts == 0


def test_seek_keeps_last_feed_as_history_only(held):
    b, arm = held
    arm.floor = 4
    feed = b.send(dict(skill="act_on_contact", target_depth_mm=4))
    assert feed["contact_evidence"]["stop_reason"] == "target_window"
    arm.floor = 6
    assert seek(b, 0.5)["result"] == "no_contact"
    reply = b.send(dict(skill="check_alignment", mode="verify"))
    current = reply["last_result"]["data"]
    assert current["holding"] and current["stop_reason"] is None
    assert current["insert_depth_mm"] is None and "insertion_controller_report" not in current
    depths = reply["state"]["depths"]
    assert depths["last_feed_depth_mm"] == pytest.approx(4, abs=0.02)
    assert depths["target_insert_depth_mm"] == 4


def test_timeout_is_not_no_contact(held):
    b, arm = held
    arm.floor = 30
    # Late, individually valid packets still exhaust the distance-based budget.
    advance = arm.increment

    def late(*args, **kwargs):
        arm.t += .07
        return advance(*args, **kwargs)

    arm.increment = late
    reply = b.send(dict(skill="move_to_contact", max_dist_mm=13))
    receipt = reply["last_result"]
    assert receipt["status"] == "partial" and receipt["issues"] == ["timeout"]
    assert receipt["data"]["result"] == "aborted" and b.s.possible_contact
    assert not b.s.contact_log.state and b.s.contact_log.last_seek["result"] == "aborted"
    assert b.ep.robot_calls["move_until_contact"] == 1


def test_search_drop_and_reported_depth_use_separate_origins(held):
    b, arm = held
    arm.floor = .8
    receipt = b.send(dict(skill="act_on_contact", target_depth_mm=5, search="straight"))["last_result"]
    assert receipt["status"] == "ok", receipt
    feed = b.h.insertion
    # The ideal plane can fall between samples. At either servo frequency
    # the reported depth must match the first loaded sample without further feed.
    depth = 100. - arm.under_load[0][2] * 1000
    assert arm.floor - 1e-9 <= depth <= arm.floor + b.p.m["feed_mm_s"] * b.p.dt + 1e-9
    assert feed["force_trace_summary"]["first_contact_mm"] == pytest.approx(depth, abs=1e-8)
    assert feed["inserted_depth"] == pytest.approx(depth, abs=1e-8)
    assert not feed["force_trace_summary"]["entered"]


def test_explicit_datum_reprojects_only_after_selection_and_survives_failed_touch(held):
    b, arm = held
    arm.pose[0, 3], arm.lateral_reference_mm, arm.floor = .013, 13, .6
    touch = b.send(dict(skill="move_to_contact", max_dist_mm=3, datum=True))
    rid = touch["last_result"]["result_id"]
    z = touch["last_result"]["data"]["datum"]["rim_z_mm"]
    step = touch["last_result"]["data"]["speed_mm_s"] * b.p.dt
    assert 99.4 - step - 1e-9 <= z <= 99.4 + 1e-9
    assert z == pytest.approx(arm.under_load[0][2] * 1000, abs=1e-8)
    assert touch["state"]["latest_datum_id"] == rid
    assert touch["state"]["active_datum"]["rim_z_mm"] == 100
    assert b.h.datum_height_mm() is None
    b.send(dict(skill="select_datum", measurement_id=rid))
    assert b.h.datum_height_mm() == pytest.approx(z)
    assert b.h.geometry["hole"]["center_mm"] == [0, 400, 100]
    assert b.v.current_hole["center_mm"] == pytest.approx([0, 400, z])
    assert b.h._depth_bounds(25.) == pytest.approx((z, 25. + z - 100.))
    measured = b.send(dict(skill="measure_alignment"))
    assert measured["last_result"]["data"]["signed_tip_s_mm"] == pytest.approx(z - measured["actual_tcp"]["xyz_mm"][2], abs=1e-8)
    arm.floor = 4
    missed = b.send(dict(skill="move_to_contact", max_dist_mm=.1, datum=True))
    assert missed["last_result"]["data"]["result"] == "no_contact"
    assert missed["state"]["latest_datum_id"] is None
    assert missed["state"]["active_datum"]["measurement_id"] == rid
    with pytest.raises(ValueError, match="unknown_datum_measurement"):
        b.v.query("select_datum", dict(measurement_id="latest"))
    arm.pose[0, 3], arm.lateral_reference_mm = 0, 0
    follow = seek(b, 4)
    assert follow["relative_to_mouth_mm"] == pytest.approx(z - follow["contact_pose_mm"][2])
    visual = b.send(dict(skill="select_datum", measurement_id="visual-rim"))
    assert visual["state"]["active_datum"]["source"] == "visual"
    assert b.h.datum is None and b.v.current_hole["center_mm"][2] == 100


@pytest.mark.parametrize("change", ["grasp", "hole", "tcp", "calibration"])
def test_datum_rejects_stale_binding(held, change):
    b, arm = held
    arm.pose[0, 3], arm.lateral_reference_mm = .013, 13
    seek(b, 3, datum=True)
    rid = b.v.latest_datum_id
    assert rid
    if change == "grasp":
        b.v.grasp["grasp_id"] = "different"
    elif change == "hole":
        b.v.active["hole"]["id"] = "different"
    elif change == "tcp":
        b.p.offset = b.p.offset + [0, 0, 1.]
    else:
        b.s.cameras.eyes["wrist"].sha256 = "different"
    with pytest.raises(ValueError, match="stale_datum_measurement|unknown_datum_measurement|no_selected_hole"):
        b.v.query("select_datum", dict(measurement_id=rid))
    assert b.h.datum is None


def test_selecting_a_different_hole_retires_its_predecessors_touch(held):
    b, arm = held
    replacement = b.measure("hole", "rim")["last_result"]
    arm.pose[0, 3], arm.lateral_reference_mm = .013, 13
    seek(b, 3, datum=True)
    rid = b.v.latest_datum_id
    b.send(dict(skill="select_datum", measurement_id=rid))
    assert b.h.datum_height_mm() is not None
    selected = b.send(dict(skill="select_hole", measurement_id=replacement["result_id"]))
    assert selected["state"]["active_datum"]["source"] == "visual"
    assert selected["state"]["active_datum"]["measurement_id"] == replacement["result_id"]
    assert b.h.datum is None and b.v.latest_datum_id is None and b.p.region is None
    with pytest.raises(ValueError, match="unknown_datum_measurement"):
        b.v.query("select_datum", dict(measurement_id=rid))


def test_new_contact_parameters_pass_the_plan_boundary(held):
    b, arm = held
    arm.pose[0, 3] = .013  # Over the rim plane, 13 mm beside a 6 mm radius hole.
    arm.lateral_reference_mm = 13
    data = seek(b, 3, datum=True)
    assert data["result"] == "contact" and data["datum"]["rim_z_mm"] == pytest.approx(100, abs=.06)
    assert b.h.datum is None
    selected = b.send(dict(skill="select_datum", measurement_id=b.store.last["result_id"]))
    assert selected["state"]["active_datum"]["source"] == "contact"
    assert b.h.datum_height_mm() == pytest.approx(100, abs=.06)
    reply = b.send(dict(skill="move_to_contact", max_dist_mm=3, datum="yes"))
    assert reply["event"] == "invalid_plan"
    arm.pose[0, 3], arm.lateral_reference_mm = 0, 0
    refused = b.send(dict(skill="move_to_contact", max_dist_mm=3, datum=True))["last_result"]
    assert refused["status"] == "blocked" and "datum needs" in str(refused["issues"])
    arm.floor = 4
    b.send(dict(skill="act_on_contact", target_depth_mm=4, force_N=2, search="straight", align_deg=.5))
    trace = b.h.insertion["force_trace_summary"]
    assert trace["reason"] == "seated" and trace["align_limit_deg"] == .5
    before = arm.t
    for bad in (dict(force_N=9), dict(align_deg=20), dict(search_radius_mm=50)):
        receipt = b.send(dict(skill="act_on_contact", target_depth_mm=4, **bad))["last_result"]
        assert receipt["status"] == "blocked" and arm.t == before, receipt
    checked = b.send(dict(skill="verify_bottom", expected_depth_mm=4))
    result = checked["last_result"]["data"]
    measured = result["bottom"]
    assert "verdict" not in measured and measured["expected_depth_mm"] == 4
    assert measured["datum"] == "contact" and measured["force_limit_N"] == 1.
    assert len(measured["presses"]) == len(measured["releases"]) == 2
    assert [s["direction"] for s in measured["shifts"]] == ["+jaw_y", "-jaw_y"]
    assert measured["shifts"][0]["direction_base"] == pytest.approx([0., -1., 0.])
    assert not b.s.over and result["unload"]["trigger"] == "none"
    seen = b.send(dict(skill="check_alignment", mode="verify"))["last_result"]["data"]
    assert seen["bottom_check"] == measured and seen["holding"]
