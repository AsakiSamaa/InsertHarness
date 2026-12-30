"""Structured plan boundaries using passive feedback and virtual contact only."""
import json
import math
from unittest.mock import Mock, patch

import pytest

from harness.decisions import CONTACT_STATES
from src.control.primitives import MotionStop
from src.control.unload import UnloadStop
from src.planning.workpiece import Workpiece
from test_jaka_four_points import motion as motion
from test_jaka_seek_v5 import held as held
from test_jaka_structured import events, isolate as isolate, station as station
from test_jaka_v7_plans import submit
from test_jaka_visual_stages import _path


def _release_record(b, receipt):
    record = json.loads((b.ep.rec.dir / f"results/{receipt['result_id']}.json").read_text())
    assert record["public"] == receipt
    assert set(receipt["data"]) == {"force_reduction_N", "force_after_N", "status"}
    return record["details"]["result"]


def test_agent_contact_labels_do_not_dispatch(station):
    b = station
    assert set(CONTACT_STATES) == {"entered", "rim_blocked", "bottomed", "unresolved_jam",
                                   "tilt_jam", "lateral_jam"}
    for label in CONTACT_STATES:
        r = b.send(dict(skill="measure_alignment"), contact_state=label)
        assert r["agent_contact_state"] == label and r["action_status"] == "idle"
        assert r["motion_permission"] == "enabled" and r["session_status"] == "active"
        assert r["last_result"]["skill"] == "measure_alignment"
    assert [e["agent_contact_state"] for e in events(b) if e["kind"] == "decision"] == list(CONTACT_STATES)
    for bad in (None, "safe", 0):
        r = b.send(dict(skill="gripper", opening="close"), contact_state=bad)
        assert r["event"] == "invalid_plan" and not r["attempted_steps"]


@pytest.mark.parametrize("skill", ["select_hole", "select_datum", "set_tcp"])
def test_no_latest_alias_in_live_protocol(station, skill):
    r = station.send(dict(skill=skill, measurement_id="latest"))
    assert r["issues"] == ["explicit_measurement_id_required"] and r["event"] == "invalid_plan"
    future = f"{station.store.task_id}-r{station.store.count+1}"
    r = submit(station, dict(skill="gripper", opening="close"), dict(skill=skill, measurement_id=future))
    assert r["issues"] == ["unissued_measurement_id"] and not r["attempted_steps"]


@pytest.mark.parametrize("mode", ["axial", "lateral", "combined"])
def test_explicit_unload_needs_no_prior_contact_and_keeps_reference(held, mode):
    b, arm = held
    reference = b.p.reference
    r = b.send(dict(skill="unload_contact", mode=mode))
    assert r["action_status"] == "completed", r.get("last_result")
    assert r["last_result"]["data"] == dict(force_reduction_N=0., force_after_N=0., status="unchanged")
    data = _release_record(b, r["last_result"])
    report = data["unload"]
    event = next(e for e in reversed(events(b)) if e["kind"] == "plan_event")
    assert event["last_result"]["data"]["unload"] == report
    assert report["mode"] == mode and data["end_policy"] == report["trigger"] == "explicit"
    assert report["force_status"] == report["moment_status"] == report["load_level"] == "low_load"
    assert report["status"] == "unchanged" and report["preload_release_verified"] is None
    assert report["steps"] == 0 and b.p.reference is reference
    b.p.grip.assert_not_called()


def test_unload_has_no_implicit_tare(held):
    b, arm = held
    b.p.reference = None
    r = b.send(dict(skill="unload_contact"))
    assert r["action_status"] == "rejected" and r["session_status"] == "active"
    assert r["last_result"]["status"] == "blocked" and "reference" in " ".join(r["last_result"]["issues"])
    assert r["last_result"]["data"] == dict(force_reduction_N=None, force_after_N=None, status="aborted")
    assert not b.ep.robot_calls.get("unload_contact") and b.p.reference is None


@pytest.mark.parametrize("status", ["completed", "partial"])
def test_unload_summary_preserves_signed_change_and_plan_gate(held, status):
    b, _ = held
    summary = dict(status=status, force_reduction_N=-.3, force_after_N=1.2)
    reason = "budget_exhausted" if status == "partial" else "stroke_executed"
    result = dict(unload=dict(summary, reason=reason, private_trace=[1, 2]), replan_required=True)
    with patch.object(b.h, "_unload_contact", return_value=result) as run:
        r = submit(b, dict(skill="unload_contact"), dict(skill="unload_contact"))
    assert run.call_count == 1 and r["discarded_steps"] == 1
    assert r["last_result"]["data"] == r["attempted_steps"][0]["data"] == summary
    assert "private_trace" not in json.dumps(r)
    assert _release_record(b, r["last_result"]) == result
    if status == "partial":
        assert r["last_result"]["status"] == "partial"
        assert r["last_result"]["issues"] == ["budget_exhausted"]
    else:
        assert r["last_result"]["status"] == "ok" and r["event"] == "contact_feedback"


def test_unload_stop_without_reading_preserves_incident(held):
    b, _ = held
    fault = UnloadStop("lost telemetry", dict(status="stopped", force_N=1.5, reason="stale_feedback"))
    with patch.object(b.h, "_unload_contact", side_effect=fault):
        r = b.send(dict(skill="unload_contact"))
    assert r["motion_permission"] == "locked" and r["session_status"] == "read_only"
    assert r["incident"]["reason"] == "lost telemetry" and "station_stop" in r["last_result"]["issues"]
    assert r["last_result"]["data"] == dict(force_reduction_N=None, force_after_N=None, status="stopped")


def test_unload_feedback_failure_before_supervision_locks_session(held):
    b, arm = held
    start = arm.t
    # The controller reads fresh feedback before entering its supervised segment.
    # A failure there need not have set the controller's fault flag.
    fault = MotionStop("no simultaneous fresh JAKA and hand feedback")
    with patch.object(b.p, "action", side_effect=fault) as action:
        r = submit(b, dict(skill="unload_contact"), dict(skill="unload_contact"))
    action.assert_called_once()
    assert arm.t == start and r["discarded_steps"] == 1
    assert r["motion_permission"] == "locked" and r["session_status"] == "read_only"
    assert r["action_status"] == "interrupted" and r["incident"]["reason"] == str(fault)
    assert r["last_result"]["data"] == dict(force_reduction_N=None, force_after_N=None, status="stopped")
    assert b.send(dict(skill="unload_contact"))["event"] == "motion_locked"


def test_local_abort_is_not_a_fault_or_finish(held):
    b, arm = held
    b.h.workpiece = Workpiece.parse(dict(name="fragile", section=dict(shape="circle", diameter_mm=10.),
                                        contact_limits=dict(lateral_N=5.)))
    arm.pose[2, 3], arm.pose[0, 3] = .140, .00015
    start = arm.t
    r = submit(b, dict(skill="move_to_contact", max_dist_mm=3), dict(skill="unload_contact"))
    assert r["action_status"] == "aborted" and r["discarded_steps"] == 1
    assert r["session_status"] == "active" and r["motion_permission"] == "enabled"
    data = r["last_result"]["data"]
    assert data["abort"]["reason"] == "lateral_limit" and data["abort"]["limit"] == 5.
    assert data["unload"]["steps"] == 0 and data["replan_required"]
    assert not b.ep.robot_calls.get("unload_contact") and arm.t == start
    # A fresh explicit request cannot drive through the same local overload.
    again = b.send(dict(skill="unload_contact"))
    assert again["action_status"] == "aborted" and again["session_status"] == "active"
    assert again["last_result"]["status"] == "partial"
    assert again["last_result"]["issues"] == ["lateral_limit"]
    assert again["last_result"]["data"] == dict(
        status="aborted", force_reduction_N=0., force_after_N=pytest.approx(math.hypot(6., 2.)))
    assert _release_record(b, again["last_result"])["unload"]["steps"] == 0 and arm.t == start
    arm.pose[0, 3] = 0.  # The fixture's external side load clears between actions.
    released = b.send(dict(skill="unload_contact"))
    assert released["action_status"] == "completed" and arm.t > start
    assert released["last_result"]["data"] == dict(status="completed", force_reduction_N=2., force_after_N=0.)


def test_unload_failure_keeps_the_receipt_and_allows_only_archive_and_finish(held):
    b, _ = held
    summary = dict(status="stopped", force_after_N=2.1, force_reduction_N=-.35)
    fault = UnloadStop("unconfirmed stop", dict(summary, force_N=2.1, moment_Nm=.03))
    fault.result["end_policy"] = "explicit"
    with patch.object(b.h, "_unload_contact", side_effect=fault):
        r = submit(b, dict(skill="unload_contact"), dict(skill="unload_contact"))
    assert r["action_status"] == "interrupted" and r["discarded_steps"] == 1
    assert r["motion_permission"] == "locked" and r["session_status"] == "read_only"
    assert r["incident"]["stop_confirmed"] is None
    assert r["last_result"]["data"] == r["attempted_steps"][0]["data"] == summary and b.s.over
    assert not b.ep._episode_over() and not b.ep._request_stop()
    rid = r["last_result"]["result_id"]
    assert _release_record(b, r["last_result"]) == fault.result
    # A hardware flag subsequently clearing cannot release the session latch.
    b.p.fault = None
    denied = Mock(side_effect=AssertionError("live access during analysis"))
    with patch.object(b.p, "read", denied), patch.object(b.v, "reconcile", denied), \
         patch.object(b.v, "capture", denied), patch.object(b.p, "tcp", denied):
        for step in (dict(skill="locate"), dict(skill="unload_contact"),
                     dict(skill="select_hole", measurement_id=rid), dict(skill="inspect", camera="wrist")):
            r = b.send(step)
            assert r["event"] == "motion_locked" and r["discarded_steps"] == 1
            assert r["actual_tcp"] is r["wrench"] is None
        r = b.send(dict(skill="inspect", result_id=rid, fields=list(summary)))
        assert r["last_result"]["data"]["data"] == summary
        assert r["action_status"] == "interrupted" and r["session_status"] == "read_only"
        for field in ("details", "unload", "moment_Nm"):
            assert b.send(dict(skill="inspect", result_id=rid, fields=[field]))["last_result"]["status"] == "failed"
        b.submit("finish", status="keep_partial")
        assert b.ep.finish["status"] == "keep_partial"
    assert sum(e["kind"] == "motion_locked" for e in events(b)) == 1


def test_fault_between_calls_does_not_dispatch_or_end_the_episode(motion):
    b = motion
    b.p.fault = "telemetry lost"
    r = b.send(_path(b))
    assert r["session_status"] == "read_only" and r["incident"]["reason"] == "telemetry lost"
    assert r["action_status"] == "idle" and not r["attempted_steps"]
    b.p.follow.assert_not_called()


def test_load_grade_alone_does_not_abort_or_require_an_agent_round_trip(held):
    b, arm = held
    read = arm.read

    def residual_moment():
        state = read()
        state["wrench_world"][3] += 2.6  # Above the residual band but below the local moment stop.
        return state

    with patch.object(arm, "read", side_effect=residual_moment), \
            patch.object(b.h, "_unload_contact", wraps=b.h._unload_contact) as run:
        reply = submit(b, dict(skill="unload_contact"), dict(skill="measure_alignment"),
                       dict(skill="unload_contact"))
    assert run.call_count == 2
    assert reply["discarded_steps"] == 0
    assert reply["action_status"] == "completed" and reply["session_status"] == "active"
    assert reply["motion_permission"] == "enabled"
    data = _release_record(b, reply["attempted_steps"][0])
    assert not data["replan_required"] and data["unload"]["status"] == "unchanged"
    assert data["unload"]["load_level"] == "above_limit" and data["unload"]["steps"] == 0
    report = _release_record(b, b.send(dict(skill="unload_contact"))["last_result"])["unload"]
    assert report["status"] == "unchanged" and report["load_level"] == "low_load"


def test_controller_fault_during_end_of_plan_wrench_read_is_not_a_measurement_error(station):
    from src.common.safety import SafetyError

    b = station
    with patch.object(b.h, "_read_wrench", side_effect=SafetyError("lost controller")):
        r = b.send(dict(skill="measure_alignment"))
    assert r["session_status"] == "read_only" and r["incident"]["reason"] == "lost controller"
    assert r["last_result"]["skill"] == "measure_alignment" and r["wrench"] is None


def test_unconfirmed_hardware_stop_stays_unconfirmed(station):
    b = station
    b.p.stop_result = dict(confirmed=False, error="fixture timeout")
    b.p.fault = "lost feedback"
    r = b.send(dict(skill="locate"))
    assert r["incident"]["stop_confirmed"] is False and r["session_status"] == "read_only"
    assert b.s.errors and b.ep.finish is None
