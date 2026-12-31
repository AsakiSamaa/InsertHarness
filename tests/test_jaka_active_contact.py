"""Agent-facing contact evidence over the numerical VirtualPeg. No provider or station."""

import json
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import test_jaka_decisions as fixtures
from test_jaka_structured import pair, station  # noqa: F401

from skills import decision_contact as contact
from harness.decisions import Objective, decision_tools, payload
from tools.contact.structured_feedback import compact_contact_receipt, contact_report, verification
from harness.structured_plan import parse, tools


def fixture():
    f = fixtures.ContactDecisions()
    f.setUp()
    f.s.structured = None  # Direct low-level tests use the station protocol.
    return f


def test_contact_evidence_excludes_action_suggestions():
    f = fixture()
    data = f.log.brief()
    assert data["contacted"] and data["current_contact"]["axial_force_N"] == pytest.approx(-2)
    assert data["unloaded_mm"] == 0 and "pre-unload" in data["frame"]
    for record in (data, f.ev, f.log.query("get_contact_response")):
        assert "options_by_hypothesis" not in record and "alternatives" not in record
    assert not f.log.probes and f.log.revision == 1
    f.log.clear()
    assert f.log.brief()["status"] == "unavailable"


def test_contact_actions_are_available_without_suggested_plans():
    schema = tools(decision_tools("peg_in_hole", keep_held=True))
    store = SimpleNamespace(task_id="virtual", rev=1, plans=set(), session=SimpleNamespace(structured=None))
    steps = [
        dict(skill="get_contact_response"),
        dict(skill="check_alignment", mode="verify"),
        dict(skill="verify_bottom"),
        *(dict(skill="act_on_contact", state=mode) for mode in ("rim_blocked", "entered", "unresolved_jam")),
        *(dict(skill="probe_contact", axis=axis) for axis in contact.AXES),
    ]
    for step in steps:
        call = fixtures.call("run_plan", steps=[step], plan_id=str(len(store.plans)))
        assert parse(call, schema, store)["steps"] == [step]


@pytest.mark.parametrize("axis,direction", [("x_mm", "x"), ("ry_mrad", "ry")])
def test_pair_keeps_signed_evidence_without_a_matrix_and_expires(axis, direction):
    f = fixture()
    with (
        patch.object(contact.ref, "fit_response", side_effect=np.linalg.LinAlgError),
        patch.object(contact, "rotation_evidence", side_effect=ValueError("missing_fine_window")),
    ):
        f.cycle("probe_contact", axis=axis)
    brief = f.log.brief()
    legs = brief["probe"]["legs"]
    assert brief["probe"]["matrix_status"] == "unavailable" and brief["probe"]["paired"]
    if axis.startswith("r"):
        assert f.log.query("get_contact_response")["rotation_response"]["status"] == "unavailable"
        assert f.log.rotation_trace is None
    assert legs[0]["actual"] > 0 > legs[1]["actual"]
    assert all(leg["axis"] == axis for leg in legs)
    assert "options_by_hypothesis" not in brief and "alternatives" not in f.log.state
    assert f.log.revision == 2
    f.cycle("apply_correction", direction="-" + direction)
    next_state = f.log.brief()
    assert "probe" not in next_state and "options_by_hypothesis" not in next_state
    assert f.log.current_probe() == ([], False)
    assert len(f.log.query("get_contact_response")["probe_history"]) == 2


def test_failed_reacquisition_is_not_the_previous_pair():
    f = fixture()
    f.cycle("probe_contact", axis="x_mm")
    f.p.floor = 8
    f.cycle("probe_contact", axis="ry_mrad")
    data = f.log.brief()
    assert data["stop_reason"] == "insufficient_axial_preload"
    assert not data["executed"] and not data["observation_available"]
    assert not data["probe"]["paired"] and not data["probe"]["legs"]
    assert "options_by_hypothesis" not in data


def test_compaction_leaves_signed_returns_and_full_archive():
    f = fixture()
    obj = Objective(f.s, "probe_contact", dict(axis="ry_mrad"))
    action = obj.proposal()
    c = obj.cycle
    obj.validate(f.host, *c.parse("peg_in_hole", action))
    result = c.execute(f.host)
    f.log.record(f.host, "probe_contact", result, c)
    report = contact_report(f.host, f.log, "virtual", c, result)
    full = dict(skill="probe_contact", data=report, result_id="r1")
    before = payload(full)
    sent = compact_contact_receipt(full)
    assert before == payload(full)
    assert sent["data"]["legs"][0]["return_error"] == report["legs"][0]["return_error"]
    assert "rotation_response" in report["response"]
    assert "response" not in sent["data"]
    assert compact_contact_receipt(dict(full, skill="get_contact_response"))["data"] is report
    assert len(payload(sent)) + len(json.dumps(f.log.brief())) < len(before) + len(payload(f.log.state))


def test_quiet_stop_reports_motion_measurements_and_preserves_grip():
    f = fixture()
    f.p.floor = 4.0
    f.p.pose[2, 3] = 0.141
    result = f.host._guarded_insert(search_pattern="straight", travel_limit_mm=6.0)
    f.log.record(f.host, "attempt_insertion", result)
    data = f.log.brief()
    assert data["stop_reason"] == "quiet_stop" and "success" not in data["controller"]
    v = verification(dict(holding=True, insertion=result))
    assert "goal_met" not in v and "seated" not in v
    assert v["holding"] and v["stop_observation"]["condition"] == "quiet_stop"
    assert v["insert_depth_mm"] == pytest.approx(4, abs=0.021)
    assert v["target_depth_mm"] is None and "insertion_controller_report" not in v
    for reason in ("travel_limit", "timeout"):
        trace = dict(result["force_trace_summary"], reason=reason)
        sample = verification(dict(holding=True, insertion=dict(result, force_trace_summary=trace)))
        assert "bottom_candidate" not in sample and sample["stop_reason"] == reason and sample["stop_observation"] is None
        assert sample["insert_depth_mm"] == v["insert_depth_mm"]


def test_held_verification_never_requests_opening_and_preserves_missing_evidence():
    sample = dict(holding=True, hand=dict(dm_grasp=2), insertion=dict(success=True, inserted_depth=10.0))
    result = verification(sample)
    assert result["holding"] and result["insert_depth_mm"] == 10.0
    assert result["visual_depth_mm"] is None and not result["issues"]
    assert verification(dict(sample, insertion=dict(success=True)))["insert_depth_mm"] is None
    assert verification(dict(sample, holding=None))["holding"] is None
    assert not verification(dict(sample, hand=dict(dm_grasp=3)))["holding"]
    assert not verification(dict(sample, holding=False))["holding"]


@pytest.fixture
def seated(station, monkeypatch):  # noqa: F811
    """50 mm peg, top z=80 mm, mouth z=50 mm, tip z=30 mm. Synthetic sensor readings."""
    b = station
    p, v, h = b.p, b.v, b.h
    b.measure("peg", "top_face_and_support")
    measured = b.measure("hole", "rim")["last_result"]
    b.send(dict(skill="select_hole", measurement_id=measured["result_id"]))
    hole = h.geometry["hole"]
    h.insert_geometry = hole, h.geometry["peg"]
    h.depth_report = dict(accepted=True, depth_mm=20.0)
    p.reference = np.zeros(6)
    p.region = SimpleNamespace(mouth=hole["center_mm"])
    original = p.read()
    p.offset = np.array([0.0, 0.0, 40.0])
    p.pose = np.diag([1.0, -1.0, -1.0, 1.0])
    p.pose[:3, 3] = [0.065, 0.4, 0.07]
    row = dict(
        original, holding=True, open=False, tcp_pos_m=np.array([0.065, 0.4, 0.07]),
        tcp_quat_wxyz=np.array([0.0, 1.0, 0.0, 0.0]), wrench_world=np.zeros(6), limited=False,
    )
    row["hand"] = dict(row["hand"], dm_grasp=2)
    b.held_sample = row
    monkeypatch.setattr(p, "read", lambda: row.copy())
    v.holding = h.holding = b.s.possible_contact = True
    v.tool = v.tool[0], tuple(p.offset)
    v.grasp = dict(
        grasp_id="virtual", peg_id=v.active.pop("peg")["id"], hand_to_tip_mm=p.offset,
        status="valid", axis=np.array([0.0, 0.0, 1.0]),
    )
    h.insertion = dict(
        success=True, inserted_depth=20.0, unloaded_mm=0.0, tip_after_mm=[65.0, 400.0, 30.0],
        force_trace_summary=dict(reason="seated", entered=True, target_depth_mm=20.0),
    )
    h.contact_samples = [
        dict(row, time_s=i * 0.05, wrench_world=np.array([0., 0., 2., 0., 0., 0.])) for i in range(10)
    ]
    b.s.contact_log.record(h, "attempt_insertion", h.insertion)
    v.history_ref = b.store.task_id + "-contact-1"
    b.scene = pair(shift=0.12)
    # Distinguish the cap from the plate. The original picking fixture has
    # nearly identical greys (224 vs 219) when these two surfaces coincide.
    for frame in b.scene.values():
        frame["rgb"][frame["rgb"] == 224] = 128
    return b


def test_real_verify_reads_two_current_caps_without_releasing(seated):
    b = seated
    prior = b.store.serial
    result = b.send(dict(skill="check_alignment", mode="verify"))
    receipt = result["last_result"]["data"]
    assert result["event"] == "insertion_observed", result["last_result"]
    assert receipt["holding"] and "goal_met" not in receipt and receipt["confidence"]
    assert receipt["visual_depth_mm"] == pytest.approx(20.0, abs=0.3)
    assert b.store.serial == prior + 1 and not result["images"] and not b.ep.turn_pictures
    b.scene = pair(shift=0.12, blind=True)
    occluded = b.send(dict(skill="check_alignment", mode="verify"))
    assert occluded["event"] == "insertion_observed"
    assert "entered" not in occluded["last_result"]["data"]
    assert occluded["last_result"]["data"]["holding"]


def test_unknown_depth_verification_uses_live_caps_and_never_claims_seating(seated):
    b, f = seated, fixture()
    f.p.floor, f.p.pose[2, 3] = 20.0, 0.141
    b.h.depth_report = None
    b.h.insertion = f.host._guarded_insert(search_pattern="straight", travel_limit_mm=25.)
    b.s.contact_log.record(b.h, "attempt_insertion", b.h.insertion)
    result = json.loads(b.submit("run_plan", action=dict(skill="check_alignment", mode="verify")))
    data = result["last_result"]["data"]
    assert result["event"] == "insertion_observed", data
    assert data["holding"] and data["stop_reason"] == "quiet_stop" and not data["issues"]
    assert result["state"]["depths"]["last_feed_depth_mm"] == pytest.approx(20, abs=0.021)
    assert data["visual_depth_mm"] == pytest.approx(20.0, abs=0.3)
    assert "seated" not in data and data["target_depth_mm"] is None and "insertion_controller_report" not in data
    assert b.s.report(dict(status="done"))["success"] is None
    b.scene = pair(shift=0.12, blind=True)
    assert b.send(dict(skill="check_alignment", mode="verify"))["event"] == "insertion_observed"
    assert b.s.report(dict(status="done"))["success"] is None


def test_hole_occlusion_during_contact_does_not_delete_measured_region(seated):
    b = seated
    frozen = b.h.geometry["hole"], b.h.depth_report, b.p.reference, b.v.history_ref
    b.scene = pair(empty=True)
    result = b.send(dict(skill="locate"))
    assert result["contact_evidence"]["revision"] == 1
    assert b.h.geometry["hole"] is frozen[0] and b.h.depth_report is frozen[1]
    assert b.p.reference is frozen[2] and b.v.history_ref == frozen[3]
    assert b.v.active["hole"] and not result["images"]


def test_drop_while_verifying_is_never_success(seated):
    b = seated
    capture = b.s.cameras.capture.side_effect

    def drop_during_exposure():
        b.held_sample.update(holding=False, hand=dict(b.held_sample["hand"], dm_grasp=3))
        return capture()

    b.s.cameras.capture.side_effect = drop_during_exposure
    result = b.send(dict(skill="check_alignment", mode="verify"))
    assert result["last_result"]["data"]["slip_detected"] and not result["last_result"]["data"]["holding"]
    assert not b.v.grasp and "peg" not in b.v.active and not b.s.contact_log.state


def test_result_follows_current_physical_check_and_forgets_old_binding(seated):
    b = seated
    assert b.s.report(dict(status="done"))["success"] is None
    reply = b.send(dict(skill="check_alignment", mode="verify"))
    result = b.s.report(dict(status="done"))
    assert result["success"] is None
    assert result["evaluation"]["last_observation"]["result_id"] == reply["last_result"]["result_id"]
    b.v.invalidate("hole", "position_conflict")
    assert b.h.insertion is None and not b.v.history_ref and not b.s.contact_log.state
    assert b.s.report(dict(status="done"))["success"] is None
    assert b.send(dict(skill="check_alignment", mode="verify"))["event"] == "insertion_observed"


def test_missing_stereo_at_verification_keeps_controller_facts(seated):
    from src.vision.capture import CaptureWarning

    b = seated
    b.s.cameras.capture.side_effect = lambda: CaptureWarning("sync_timeout", 2.0)
    result = b.send(dict(skill="check_alignment", mode="verify"))
    facts = result["last_result"]["data"]
    assert result["event"] == "insertion_observed"
    assert facts["holding"] and "entered" not in facts and facts["insert_depth_mm"] == 20.
    assert facts["visual_depth_mm"] is None and facts["visual_issue"] == "sync_timeout"
    assert "goal_met" not in facts and b.s.report(dict(status="done"))["success"] is None
