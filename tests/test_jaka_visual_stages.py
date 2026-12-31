"""The Agent owns free-space decisions. The tests use synthetic sensor packets only."""

import json
import time
from unittest.mock import patch

import numpy as np
import pytest
import test_jaka_structured as scene
from test_jaka import packet_data

from src.control.controller import packet

station, isolate, pair = scene.station, scene.isolate, scene.pair


def _path(b):
    start = b.p.tcp()[:3, 3] * 1000
    pts = start + [[0, 0, 2], [2, 0, 2], [2, 2, 0]]
    return dict(skill="move_path", via_1=pts[0].tolist(), via_2=pts[1].tolist(), target=pts[2].tolist())


def _simulate(b):
    b.explicit_review = b.virtual_dispatch = True
    data = packet_data(b.p.fit)
    b.p.robot.sample = lambda: packet(data, time.monotonic())

    def follow(plan, lifting, watch):
        data["joint_actual_position"] = np.rad2deg(plan[-1][1]).tolist()
        b.p.commands += len(plan)

    b.p.follow.side_effect = follow


def test_first_observation_and_top_face_are_independent(station):
    b = station
    assert not b.h.geometry and not b.v.active and not b.ep.turn_pictures
    assert b.store.stats.fitting_s == 0 and b.s.cameras.capture.call_count == 1
    candidates = b.v.state()["objects"]
    assert candidates and all("contour_score" in i["confidence"] and "source" in i for i in candidates)
    props = b.ep.tools[0]["function"]["parameters"]["properties"]
    assert set(props) == {"reads", "action", "steps", "intent", "evidence", "contact_state"}
    skills = props["action"]["anyOf"] + props["reads"]["items"]["anyOf"]
    names = {x["properties"]["skill"]["enum"][0] for x in skills}
    assert names == {"move_path", "gripper", "rotate", "reference_wrench", "probe_contact",
                     "apply_correction", "act_on_contact", "move_to_contact", "verify_bottom", "inspect", "check_alignment",
                     "locate", "get_contact_response", "measure_tip", "set_tcp", "select_hole", "measure_alignment",
                     "select_datum", "unload_contact"}
    assert not names.intersection({"approach", "grasp", "move_to", "change_view", "observe"})
    with patch("src.vision.bbox.peg_support", side_effect=AssertionError("support requested")):
        a = b.measure("peg", "top_face")
        with patch("src.vision.circle_fit.measure_joint", side_effect=AssertionError("repeat fit")):
            assert b.measure("peg", "top_face")["last_result"]["data"] == a["last_result"]["data"]
    with patch("src.vision.circle_fit.measure_joint", side_effect=AssertionError("repeat fit")):
        s = b.measure("peg", "support")
    assert "support_z_mm" not in a["last_result"]["data"]
    assert s["last_result"]["data"]["support_z_mm"] == pytest.approx(30, abs=0.1)
    np.testing.assert_allclose(a["last_result"]["data"]["center_mm"], [-55, 400, 80], atol=0.3)
    assert "accepted" not in a["last_result"]["data"]
    assert not any(k in a["state"] for k in ("grasp_feasible", "next_step", "observation_motion_feasible"))
    assert b.s.cameras.capture.call_count == 1


def test_one_agent_action_with_local_binding_and_read_batch(station):
    b = station
    _simulate(b)
    obs = b.store.latest
    reads = [dict(skill="locate", feature=feature, target=kind, obs_id=obs.id)
             for kind, feature in [("peg", "top_face"), ("hole", "rim")]]
    result = json.loads(b.submit("run_plan", reads=reads, action=_path(b)))
    assert result["event"] == "observation_ready"
    assert [r["skill"] for r in result["attempted_steps"]] == ["locate", "locate", "move_path"]
    assert result["discarded_steps"] == 0
    assert {i["camera"] for i in result["images"]} == {"over_shoulder", "wrist"}
    assert all(i["automatic"] and i["obs_id"] == b.store.latest.id for i in result["images"])
    b.ep.stop.choose_action.assert_not_called()
    # A replay of the same provider call ID cannot run the motion twice.
    duplicate = json.loads(b.submit("run_plan", action=_path(b)))
    assert duplicate["issues"] == ["duplicate_plan"]


def test_noisy_support_is_observed_not_a_verdict(station):
    b = station
    b.scene = pair(noisy=True)
    b.send(dict(skill="locate"))
    r = b.measure("peg", "top_face_and_support")["last_result"]
    assert max(v["support_mad_mm"] for v in r["data"]["views"].values()) > 1
    assert r["status"] == "ok" and r["data"]["center_mm"] is not None
    assert "grasp_feasible" not in b.v.state()


def test_absent_target_and_no_depth_do_not_cancel_motion(station):
    b = station
    b.scene = pair(empty=True)
    for f in b.scene.values():
        f["measured_depth_m"][:] = 0
    b.send(dict(skill="locate"))
    _simulate(b)
    path = _path(b)
    before = b.store.serial
    with patch("src.vision.circle_fit.measure_joint", side_effect=AssertionError("automatic fit")):
        result = b.send(dict(skill="locate", feature="rim", target="hole", obs_id=b.store.latest.id), path)
    assert result["attempted_steps"][0]["issues"] == ["target_not_found"]
    assert result["event"] == "observation_ready", result["last_result"]
    assert b.store.serial == before + 1
    assert result["state"]["objects"] == [] and result["last_result"]["data"]["execution"]["trajectory_completed"]
    np.testing.assert_allclose(result["actual_tcp"]["xyz_mm"], path["target"], atol=0.1)
    b.ep.stop.choose_action.assert_not_called()


def test_impossible_path_is_not_retried_or_confirmed(station):
    b = station
    b.explicit_review = True
    result = b.send(dict(_path(b), target=[1200, 0, 100]))
    assert result["last_result"]["status"] == "blocked"
    assert b.store.serial == 1
    b.ep.stop.choose_action.assert_not_called()


def test_capture_failure_after_arrival_preserves_action_result(station):
    b = station
    _simulate(b)
    b.s.cameras.capture.side_effect = OSError("no RGB")
    r = b.send(_path(b))
    assert r["event"] == "observation_unavailable"
    assert r["last_result"]["data"]["execution"]["trajectory_completed"] and r["state"]["capture_error"] == "no RGB"
    assert "observation_error" not in r["last_result"]["data"]
    assert r["observations"][-1]["warning"] == "no RGB"
    assert r["observations"][-1]["after_result_id"] == r["last_result"]["result_id"]
    assert r["last_result"]["data"]["actual"]["origin"] == "jaw_center"
    assert r["last_result"]["data"]["error"]["position_mm"] < .1


def test_stale_data_is_readable_and_never_overwrites_new_selection(station):
    b = station
    first = b.store.latest
    old_id = b.measure("peg", "top_face")["last_result"]["data"]["id"]
    b.scene = pair(shift=0.012)
    b.send(dict(skill="locate"))
    current = b.measure("peg", "top_face")["last_result"]["data"]["id"]
    prev = b.send(dict(skill="locate", obs_id=first.id, id=old_id, feature="top_face"))
    assert prev["last_result"]["data"]["historical"]
    assert b.v.active["peg"]["id"] == current != old_id
    assert b.send(_path(b), based_on_rev=0)["event"] == "invalid_plan"


def _simulate_closure(b):
    from test_jaka import hand

    b.explicit_review = b.virtual_grip = True
    opened, closed = b.p.m["hand_raw"]

    def close(opening):
        assert opening == 0
        b.p.hand.snapshot = lambda: dict(
            hand(), gGTO=1, gOBJ=2, position_raw=(opened + closed) // 2, requested_position_raw=closed
        )
        return b.p.read()

    b.p.grip.side_effect = close
    return b.send(dict(skill="gripper", opening="close"))


@pytest.mark.parametrize("mode", ["coarse", "top_face", "top_face_and_support"])
def test_agent_closes_then_lifts_then_requests_tip(station, mode):
    from src.vision.inhand import TipFit

    b = station
    selected = next(i for i, c in b.store.latest.objects.items() if c["target"] == "peg")
    if mode != "coarse":
        b.measure("peg", mode)
    with patch("src.vision.bbox.peg_support", side_effect=AssertionError("unexpected support query")):
        closed = _simulate_closure(b)
        assert closed["last_result"]["data"]["holding"] and b.h.closing is not None, closed
        assert closed["state"]["gripper"]["holding"]
        assert b.p.follow.call_count == 0 and b.s.cameras.capture.call_count == 2
        assert [img["camera"] for img in closed["images"]] == ["over_shoulder", "wrist"]
        _simulate(b)
        path = _path(b)
        start = b.p.tcp()[:3, 3] * 1000
        for n, name in enumerate(("via_1", "via_2", "target"), 1):
            path[name] = (start + [0, 0, n]).tolist()
        lift = b.send(path)
        assert lift["last_result"]["data"]["execution"]["trajectory_completed"] and b.h.holding
        assert b.s.cameras.capture.call_count == 3
        assert closed["observations"][0]["obs_id"] != lift["observations"][0]["obs_id"]
        fit = TipFit(start - [0, 0, 40], np.array([0., 0., -1.]), .8, 12., 30, "lower_edge")
        with patch("skills.pickup.fit_shaft", side_effect=[fit, ValueError("occluded")]):
            measurement = b.send(dict(skill="measure_tip", peg_id=selected))
        assert measurement["event"] == "alignment_observed", measurement["last_result"]
        candidate = measurement["last_result"]["data"]
        assert candidate["candidate_id"] == measurement["last_result"]["result_id"]
        assert candidate["active_tcp"]["origin"] == "jaw_center" and b.p.offset is None
        assert candidate["fit"]["rejected"] == {"wrist": "occluded"}
        assert candidate["transform_translation_unit"] == "m"
        np.testing.assert_allclose(np.array(candidate["base_T_jaw"]) @ candidate["jaw_T_tip"], candidate["base_T_tip"])
        np.testing.assert_allclose(np.array(candidate["jaw_T_tip"])[:3, 3] * 1000, candidate["hand_to_tip_mm"])
        np.testing.assert_allclose(np.array(candidate["base_T_tip"])[:3, 3] * 1000, fit.tip_mm)
        result = b.send(dict(skill="set_tcp", measurement_id=candidate["candidate_id"]))
        assert result["state"]["grasp"]["peg_id"] == selected
        if mode == "top_face_and_support":
            assert b.h.geometry["peg"]["peg_length_mm"] == pytest.approx(50.0, abs=0.2)
        else:
            assert b.h.geometry["peg"]["length_source"] == "grasp_top_to_held_tip"
        assert b.s.cameras.capture.call_count == 4
        assert result["actual_tcp"]["origin"] == result["wrench"]["origin"] == "peg_tip"
        assert result["last_result"]["data"]["active_tcp"] == result["state"]["active_tcp"]
        np.testing.assert_allclose(result["actual_tcp"]["xyz_mm"], fit.tip_mm)
        b.p.grip.assert_called_once()


@pytest.mark.parametrize("failure", ["no_returns", "axis_only", "bad_selection", "stale_capture"])
def test_refresh_failure_keeps_current_grip_tcp_before_next_move(station, failure):
    from src.vision.inhand import TipFit

    b = station
    b.measure("peg", "top_face")
    _simulate_closure(b)
    jaw = b.p.pose[:3, 3].copy() * 1000
    axis = np.array([0., 0., -1.])
    fit = TipFit(jaw - [0, 0, 45], axis, .1, 22., 40, "lower_edge")
    refresh = dict(skill="check_alignment", mode="refresh")
    with patch("skills.pickup.fit_shaft", return_value=fit):
        tip = b.send(refresh)
    assert tip["actual_tcp"]["origin"] == "jaw_center"
    first = b.send(dict(skill="set_tcp", measurement_id=tip["last_result"]["result_id"]))
    assert first["actual_tcp"]["origin"] == "peg_tip", first["last_result"]
    key = b.v.tcp_key()
    b.p.reference, b.p.tare_info = np.zeros(6), dict(holding=True, hand_to_tip_mm=b.p.offset.copy())
    b.send(dict(skill="measure_alignment"))
    assert b.v.tcp_key() == key and b.p.reference is not None
    if failure == "bad_selection":
        refresh["peg_id"] = "missing-peg"
    if failure == "stale_capture":
        capture = b.s.cameras.capture.side_effect
        b.s.cameras.capture.side_effect = lambda: b.s.cameras.cache
    missing = TipFit(None, axis, .1, 20., 32, None)
    with patch("skills.pickup.fit_shaft", return_value=missing,
               side_effect=ValueError("occluded") if failure == "no_returns" else None):
        result = b.send(refresh)
    b.p.follow.assert_not_called()
    if failure == "stale_capture":
        b.s.cameras.capture.side_effect = capture
    assert b.v.tcp_key() == key and b.p.reference is not None and b.p.tare_info is not None
    assert result["actual_tcp"]["origin"] == result["wrench"]["origin"] == "peg_tip"
    assert result["state"]["active_tcp"] == first["state"]["active_tcp"]
    assert result["state"]["grasp"] == first["state"]["grasp"]
    assert b.h.geometry["peg"]["peg_length_mm"] > 0
    assert result["state"]["previous_alignment_id"] == first["state"]["previous_alignment_id"]
    assert result["state"]["latest_tip_id"] is None
    with pytest.raises(ValueError, match="unknown_tip_measurement"):
        b.v.query("set_tcp", {"measurement_id": "latest"})
    if failure == "axis_only":
        assert result["last_result"]["data"]["fit"]["status"] == "axis_only"
    np.testing.assert_allclose(result["actual_tcp"]["xyz_mm"], fit.tip_mm)
    _simulate(b)
    path = _path(b)
    moved = b.send(path)
    assert moved["last_result"]["data"]["execution"]["trajectory_completed"], moved["last_result"]
    np.testing.assert_allclose(b.p.tcp()[:3, 3] * 1000, path["target"], atol=.1)


def test_support_failure_does_not_cancel_top_or_move(station):
    b = station
    with patch("src.vision.bbox.peg_support", side_effect=ValueError("insufficient samples")):
        r = b.measure("peg", "top_face_and_support")
    assert r["last_result"]["status"] == "partial"
    peg = r["state"]["measurements"]["peg"]
    assert "support_z_mm" not in peg and peg["confidence"]["views"]["external"]["rms_mm"] < 1
    _simulate(b)
    assert b.send(_path(b))["last_result"]["data"]["execution"]["trajectory_completed"]


def test_contact_history_does_not_force_vertical_only(station):
    b = station
    rim = b.measure("hole", "rim")["last_result"]
    b.send(dict(skill="select_hole", measurement_id=rim["result_id"]))
    b.s.possible_contact = True
    _simulate(b)
    p = _path(b)
    r = b.send(p)
    assert r["last_result"]["data"]["execution"]["trajectory_completed"]
    np.testing.assert_allclose(r["actual_tcp"]["xyz_mm"], p["target"], atol=0.1)
    b.ep.stop.choose_action.assert_not_called()


def test_resting_reference_does_not_freeze_rim(station):
    b = station
    first = b.measure("hole", "rim")["last_result"]
    b.send(dict(skill="select_hole", measurement_id=first["result_id"]))
    b.p.reference = np.zeros(6)
    b.scene = pair(board=-0.02)
    b.send(dict(skill="locate"))
    measured = b.measure("hole", "rim")["last_result"]
    assert b.h.geometry["hole"]["center_mm"][0] == pytest.approx(65, abs=0.3)
    b.send(dict(skill="select_hole", measurement_id=measured["result_id"]))
    assert b.h.geometry["hole"]["center_mm"][0] == pytest.approx(45, abs=0.3)


def test_successful_and_failed_rim_reads_preserve_explicit_selection(station):
    b = station
    initial = b.measure("hole", "rim")["last_result"]
    assert b.v.current_hole is None and b.v.active_datum() is None
    assert "need_measured_mouth" in b.send(dict(skill="measure_alignment"))["last_result"]["issues"]
    b.scene = pair(board=-.02)
    b.send(dict(skill="locate"))
    replacement = b.measure("hole", "rim")["last_result"]
    selected = b.send(dict(skill="select_hole", measurement_id=replacement["result_id"]))
    assert selected["state"]["active_datum"]["source"] == "visual"
    b.send(dict(skill="locate", obs_id=initial["data"]["obs_id"], feature="rim", id="absent"))
    assert b.v.current_hole["id"] == replacement["data"]["id"]
    failed = b.send(dict(skill="locate", target="hole", obs_id="unknown"))
    assert failed["state"]["hole_measurement_failed"]
    assert failed["state"]["measurements"]["hole"]["result_id"] == replacement["result_id"]
    assert failed["state"]["active_datum"] == selected["state"]["active_datum"]
    assert "need_measured_mouth" not in b.send(dict(skill="measure_alignment"))["last_result"]["issues"]
    with pytest.raises(ValueError, match="unknown_hole_measurement"):
        b.v.query("select_hole", dict(measurement_id="latest"))
    with patch.object(b.v, "_feature", side_effect=AssertionError("repeated fit")):
        selected = b.send(dict(skill="select_hole", measurement_id=initial["result_id"]))
    assert selected["state"]["active_datum"]["measurement_id"] == initial["result_id"]
    with pytest.raises(ValueError, match="unknown_datum_measurement"):
        b.v.query("select_datum", dict(measurement_id=replacement["result_id"]))
    assert b.v.current_hole["center_mm"][0] == pytest.approx(65, abs=.3)
    b.s.cameras.eyes["wrist"].sha256 = "different"
    with pytest.raises(ValueError, match="stale_hole_measurement"):
        b.v.query("select_hole", dict(measurement_id=initial["result_id"]))


def test_missing_first_exposure_can_recover(station, tmp_path):
    from harness.runtime.records import Records
    from src.vision.capture import CaptureWarning
    from tools.vision.structured_scene import StructuredScene

    b = station
    c = b.s.cameras
    c.frames = {}
    del c.capture_info
    c.last_warning = CaptureWarning("sync_timeout", 2.0)
    rec = Records(tmp_path, {})
    try:
        v = StructuredScene(b.s, rec)
        state = v.state()
        assert state["obs_id"] is None and not state["objects"]
        assert state["capture_error"] == "sync_timeout"
        with pytest.raises(ValueError, match="unknown_or_foreign_observation"):
            v.query("locate", dict(target="hole"))
        fresh = v.query("locate", {})
        assert v.state()["capture_error"] is None and v.store.latest.id == fresh["data"]["obs_id"]
        rim = v.query("locate", dict(target="hole"))
        assert v.current_hole is None and not v.hole_measurement_failed
        v.query("select_hole", dict(measurement_id=rim["result_id"]))
        assert v.current_hole
    finally:
        rec.close()


def test_old_pair_loads_without_new_capture(station):
    b = station
    first = b.store.latest
    selected = next(i for i, c in first.objects.items() if c["target"] == "peg")
    for _ in range(5):
        b.send(dict(skill="locate"))
    before = b.store.serial
    result = b.send(dict(skill="locate", id=selected, obs_id=first.id, feature="top_face"))
    assert result["last_result"]["data"]["historical"]
    assert result["last_result"]["data"]["center_mm"][2] == pytest.approx(80, abs=0.1)
    assert b.store.serial == before and not b.h.geometry


def test_station_recording_replay_has_no_automatic_fit(monkeypatch):
    from offline.replay_structured import replay

    monkeypatch.setenv("ALLOW_MOTION", "0")
    with patch("src.vision.bbox.peg_support", side_effect=AssertionError("unexpected support")):
        with patch("src.vision.circle_fit.measure_joint", side_effect=AssertionError("unexpected fit")):
            coarse = replay()
        fine = replay(measure=True)
    assert len(fine["pairs"]) == len(coarse["pairs"]) == 2
    for a, b in zip(coarse["pairs"], fine["pairs"]):
        assert "fitted" not in a
        assert {v["target"] for v in a["automatic"]} == {"peg", "hole"}
        assert b["candidates"] > 8
        for v, w in zip(a["automatic"], b["automatic"]):
            np.testing.assert_allclose(v["center_mm"], w["center_mm"])
        assert all(f["center_mm"] is not None and "accepted" not in f for f in b["fitted"])


def test_stop_during_capture_is_not_converted_to_missing_measurement(station):
    from src.control.primitives import MotionStop

    b = station
    b.s.cameras.capture.side_effect = MotionStop("controller stop")
    call = scene.fake.call("run_plan", **b.plan(dict(skill="locate")))
    from harness.structured_plan import StructuredPlan

    r = json.loads(StructuredPlan(b.ep).run(call))
    assert r["event"] == "station_stop" and r["session_status"] == "read_only"
    assert r["incident"]["reason"] == "controller stop" and not r["camera_warning"]


def test_tip_capture_distinguishes_unavailable_observation_and_controller_stop(station):
    from src.control.primitives import MotionStop
    from src.vision.capture import CaptureWarning

    b = station
    b.measure("peg", "top_face")
    _simulate_closure(b)
    b.s.cameras.capture.side_effect = lambda: CaptureWarning("sync_timeout", 2.)
    failed = b.send(dict(skill="measure_tip"))["last_result"]
    assert failed["status"] == "failed" and not failed["data"]["available"]
    assert failed["data"]["reason"] == "sync_timeout" and b.v.latest_tip_id is None
    b.s.cameras.capture.side_effect = MotionStop("controller fault")
    with pytest.raises(MotionStop, match="controller fault"):
        b.v.query("measure_tip", {})
    assert b.p.offset is None and b.v.holding


def test_no_synchronized_pair_after_move_preserves_arrival(station):
    from src.vision.capture import CaptureWarning

    b = station
    _simulate(b)
    b.s.cameras.capture.side_effect = lambda: CaptureWarning("sync_timeout", 2.0)
    result = b.send(_path(b))
    assert result["event"] == "observation_unavailable"
    assert result["last_result"]["data"]["execution"]["trajectory_completed"]
    assert result["observations"][-1]["reason"] == "sync_timeout"
    assert not result["images"]
    assert b.send(dict(skill="locate"))["last_result"]["status"] == "failed"


def test_locate_quality_fields_never_gate_plain_motion(station):
    b = station
    _simulate(b)
    first = b.measure("peg", "top_face")["last_result"]["data"]
    assert first["confidence"]["model"] == "shared_horizontal_circle"
    b.v.active["peg"]["confidence"] = {"joint_rms_mm": 300, "condition": 1e20}
    b.h.geometry["peg"].update(accepted=False, support_z_mm=10000)
    b.h.geometry["hole"] = dict(center_mm=[0, 0, -50], radius_mm=1)
    b.h.depth_report = dict(conflict=True)
    with patch("harness.host.region_for", side_effect=AssertionError("visual check")):
        result = b.send(dict(skill="locate", obs_id="unavailable"), _path(b))
    assert result["attempted_steps"][0]["status"] == "failed"
    assert result["last_result"]["data"]["execution"]["trajectory_completed"]
    b.ep.stop.choose_action.assert_not_called()
