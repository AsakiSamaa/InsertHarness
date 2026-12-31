"""One Agent turn, ordered local tools, synthetic devices and measured virtual feedback."""
import json
from unittest.mock import patch

import numpy as np
import pytest
from src.control.primitives import MotionStop
from test_jaka import hand
from test_jaka_decisions import call
from test_jaka_four_points import motion as motion
from test_jaka_seek_v5 import held as held
from test_jaka_structured import isolate as isolate, station as station
from test_jaka_visual_stages import _path, _simulate_closure

from harness.host import angles_of, rotation_of
from harness.structured_plan import StructuredPlan, _rpy_deg


def submit(b, *steps, **kw):
    return json.loads(b.submit("run_plan", steps=list(steps), **kw))


def moved(b, plan):
    b.data["joint_actual_position"] = np.rad2deg(plan[-1][1]).tolist()
    b.p.commands += len(plan)


@pytest.mark.parametrize("pitch", [0, -43.4, 89.999999999, 90, -90, -89.999999999, 142.3])
def test_absolute_rpy_reconstructs_even_near_vertical(pitch):
    matrix = rotation_of(pitch, 135.5, -87.6)
    roll, pitch, yaw = _rpy_deg(matrix)
    np.testing.assert_allclose(rotation_of(pitch, yaw, roll), matrix, atol=1e-14, rtol=0)


def test_ordered_actions_capture_and_poses(motion):
    b = motion
    path = _path(b)
    pitch, yaw, roll = angles_of(b.start[:3, :3])
    rpy = [roll, pitch, yaw + 0.1]
    path["via_1"] = dict(xyz_mm=path["via_1"], rpy_deg=rpy)
    rotate = dict(skill="rotate", pitch=pitch, yaw=yaw, roll=roll)
    before = b.s.cameras.capture.call_count
    with patch.object(b.p, "follow", side_effect=lambda plan, *_: moved(b, plan)) as calls:
        r = submit(b, path, rotate, dict(skill="locate"), dict(skill="inspect", camera="wrist"),
                   dict(skill="inspect", camera="over_shoulder"))
    assert b.ep.turns == 1 and calls.call_count == 2, r["last_result"]
    assert b.s.cameras.capture.call_count == before + 1
    assert [i["camera"] for i in r["images"]] == ["wrist", "over_shoulder"]
    assert len(b.ep.turn_pictures) == 2
    assert r["event"] == "inspection_ready" and not r["discarded_steps"]
    assert [s["skill"] for s in r["attempted_steps"]] == ["move_path", "rotate", "locate", "inspect", "inspect"]
    first, second = [s["data"] for s in r["attempted_steps"][:2]]
    for d in (first, second):
        assert d["execution"]["trajectory_completed"] and d["actual"]["origin"] == "jaw_center"
        assert d["error"]["position_mm"] is not None and d["error"]["rotation_deg"] is not None
        a, b_deg, c = d["actual"]["rpy_deg"]
        np.testing.assert_allclose(rotation_of(b_deg, c, a), d["actual"]["rotation"], atol=1e-14, rtol=0)
    assert r["actual_tcp"]["rpy_deg"] == pytest.approx(second["actual"]["rpy_deg"])
    assert first["actual"]["xyz_mm"] == pytest.approx(path["target"], abs=.1)
    np.testing.assert_allclose(first["actual"]["rotation"], rotation_of(pitch, yaw + .1, roll), atol=.0004)
    np.testing.assert_allclose(second["actual"]["rotation"], rotation_of(pitch, yaw, roll), atol=.0004)
    assert len({s["result_id"] for s in r["attempted_steps"]}) == 5
    b.ep.stop.choose_action.assert_not_called()
    replay = submit(b, path)
    assert replay["event"] == "invalid_plan" and replay["issues"] == ["duplicate_plan"]


@pytest.mark.parametrize("bad", [
    dict(skill="python"),
    dict(skill="move_to_contact", direction=[0, 0, 0], max_dist_mm=1.0),
    dict(skill="move_path", via_1=[0]*3, via_2=[1]*3, target=dict(xyz_mm=[2]*3, rpy_deg=[1, 2])),
    dict(skill="move_path", via_1=[0]*3, via_2=[1]*3, target=dict(xyz_mm=[2]*3, rpy_deg=[float("nan")]*3)),
    dict(skill="move_path", via_1=[0]*3, via_2=[1]*3, target=dict(xyz_mm=[2]*3, rpy_deg=[0]*3, extra=True)),
])
def test_bad_suffix_prevents_prefix(station, bad):
    r = submit(station, dict(skill="gripper", opening="open"), bad)
    assert r["event"] == "invalid_plan" and r["issues"] == ["invalid_step_2"]
    assert not r["attempted_steps"] and not station.ep.robot_calls


def test_mixed_forms_rejected_before_execution(station):
    r = submit(station, dict(skill="locate"), action=_path(station))
    assert r["event"] == "invalid_plan"
    assert station.s.cameras.capture.call_count == 1


def test_close_then_lift_in_one_turn(motion):
    b = motion
    opened, closed = b.p.m["hand_raw"]
    b.virtual_grip = b.virtual_dispatch = True
    calls = []

    def close(opening):
        assert opening == 0
        calls.append("close")
        b.p.hand.snapshot = lambda: dict(
            hand(), gGTO=1, gOBJ=2, position_raw=(opened + closed) // 2, requested_position_raw=closed
        )
        return b.p.read()

    def lift(plan, lifting, watch):
        calls.append("lift")
        assert lifting and b.h.holding
        moved(b, plan)

    b.p.grip.side_effect = close
    b.p.follow.side_effect = lift
    path = _path(b)
    for n, name in enumerate(("via_1", "via_2", "target"), 1):
        path[name] = (b.start[:3, 3] * 1000 + [0, 0, n]).tolist()
    r = submit(b, dict(skill="locate", target="peg"), dict(skill="gripper", opening="close"), path)
    assert calls == ["close", "lift"] and r["event"] == "observation_ready", r["last_result"]
    assert r["attempted_steps"][1]["data"]["holding"]
    assert b.ep.turns == 1 and b.v.grasp["peg_id"] == r["attempted_steps"][0]["data"]["id"]


def test_close_without_part_cancels_lift(motion):
    b = motion
    b.virtual_grip = True
    b.p.grip.side_effect = lambda _: b.p.read()
    r = submit(b, dict(skill="gripper", opening="close"), _path(b))
    assert r["event"] == "grasp_not_confirmed" and r["discarded_steps"] == 1
    assert not r["last_result"]["data"]["holding"]


def test_changed_tcp_does_not_reinterpret_old_path(station):
    from src.vision.inhand import TipFit

    b = station
    b.measure("peg", "top_face")
    _simulate_closure(b)
    path = _path(b)
    tip = b.p.pose[:3, 3] * 1000 - [0, 0, 45]
    fit = TipFit(tip, np.array([0., 0., -1.]), .1, 22., 40, "lower_edge")
    with patch("skills.pickup.fit_shaft", return_value=fit):
        measurement = b.send(dict(skill="measure_tip"))["last_result"]
    assert measurement["data"]["candidate_id"] == measurement["result_id"]
    assert b.p.offset is None
    r = submit(b, dict(skill="set_tcp", measurement_id=measurement["result_id"]), path)
    assert r["event"] == "tcp_changed" and r["discarded_steps"] == 1
    assert r["actual_tcp"]["origin"] == "peg_tip"


def test_blocked_path_does_not_close(motion):
    r = submit(motion, dict(_path(motion), target=[1200, 0, 100]), dict(skill="gripper", opening="close"))
    assert r["event"] == "blocked" and r["discarded_steps"] == 1, r["last_result"]
    assert r["last_result"]["status"] == "blocked"


def test_stop_aborts_queue(motion):
    b = motion
    b.s.cameras.capture.side_effect = MotionStop("hardware stop")
    cmd = call("run_plan", steps=[dict(skill="locate"), _path(b), dict(skill="gripper", opening="close")])
    r = json.loads(StructuredPlan(b.ep).run(cmd))
    assert r["incident"]["reason"] == "hardware stop" and r["discarded_steps"] == 2
    assert r["session_status"] == "read_only" and r["motion_permission"] == "locked"
    b.p.follow.assert_not_called()


def test_seek_probe_and_history_in_one_reply(held):
    b, arm = held
    arm.floor = 3.25
    r = submit(b, dict(skill="move_to_contact", max_dist_mm=6),
               dict(skill="probe_contact", axis="ry_mrad"), dict(skill="get_contact_response"))
    assert r["event"] == "segment_complete" and not r["discarded_steps"], r
    assert b.ep.turns == 1
    assert r["attempted_steps"][0]["data"]["result"] == "contact"
    assert r["attempted_steps"][1]["data"]["validity"] == "paired"
    assert len(r["last_result"]["data"]["response"]["probe_history"]) == 2


def test_missing_contact_does_not_issue_next_motion(held):
    b, arm = held
    arm.floor = 3.25
    r = submit(b, dict(skill="move_to_contact", max_dist_mm=.5), dict(skill="act_on_contact"))
    assert r["event"] == "contact_feedback" and r["discarded_steps"] == 1
    assert r["last_result"]["data"]["result"] == "no_contact"
    assert b.ep.robot_calls.get("guarded_insert", 0) == 0


def test_failed_rim_read_does_not_change_explicit_binding(held):
    b, arm = held
    before = arm.t
    original = b.v.current_hole
    arm.floor = 4
    r = submit(b, dict(skill="locate", target="hole", obs_id="unknown"),
               dict(skill="act_on_contact", target_depth_mm=4))
    assert r["attempted_steps"][0]["status"] == "failed" and b.v.current_hole is original
    assert r["last_result"]["status"] == "ok" and r["discarded_steps"] == 0
    assert b.ep.robot_calls["guarded_insert"] == 1 and arm.t > before


def test_jam_allows_diagnostics_and_cancels_physical_suffix(held):
    b, arm = held
    arm.floor = 4
    r = submit(b, dict(skill="act_on_contact", target_depth_mm=10), dict(skill="get_contact_response"),
               dict(skill="act_on_contact", state="entered"))
    assert r["event"] == "contact_feedback" and r["discarded_steps"] == 1, r
    assert r["attempted_steps"][0]["data"]["stop_reason"] == "advance_stall"
    assert r["last_result"]["skill"] == "get_contact_response"
    assert b.ep.robot_calls["guarded_insert"] == 1


def test_feed_observations_in_plans_queries_and_prior_frames(held):
    from src.planning.workpiece import Workpiece

    b, arm = held
    arm.floor = 4.
    b.h.workpiece = Workpiece.parse(dict(name="short", section=dict(shape="circle", diameter_mm=10),
                                         hole_depth_mm=3.9))
    r = submit(b, dict(skill="act_on_contact", target_depth_mm=4.),
               dict(skill="check_alignment", mode="verify"), dict(skill="get_contact_response"),
               contact_state="bottomed")
    feed, check, _ = r["attempted_steps"]
    assert r["agent_contact_state"] == "bottomed"
    assert r["workpiece"]["hole_depth_mm"] == 3.9
    assert r["contact_evidence"]["controller"]["target_depth_mm"] == 4.
    obs = r["contact_evidence"]["stop_observation"]
    assert obs["condition"] == "target_window" and obs["window_s"] >= .16
    assert feed["data"]["stop_reason"] == check["data"]["stop_reason"] == obs["condition"]
    assert feed["data"]["stop_observation"] == obs
    assert r["last_result"]["data"]["response"]["motion_evidence"]["axial_trace"]["stop_observation"] == obs
    assert b.h.insertion["success"] and b.h.insertion["force_trace_summary"]["reason"] == "seated"
    b.v.archive_alignment()
    for result_id, fields in ((feed["result_id"], ["motion", "response", "stop_observation"]),
                              (b.v.previous_alignment_id, ["depths", "contact", "verification"])):
        saved = submit(b, dict(skill="inspect", result_id=result_id, fields=fields), plan_id="view-" + result_id)
        assert saved["last_result"]["status"] == "ok"
        assert "target_window" in json.dumps(saved["last_result"]["data"])
        for receipt in (saved, r):
            for private in ("bottom_evidence", "seated", "bottom_candidate", "insertion_controller_report",
                            "success", "entered"):
                assert f'"{private}"' not in json.dumps(receipt)
