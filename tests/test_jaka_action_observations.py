"""Images belong to the action that produced them, including a locally stopped segment."""

from unittest.mock import Mock, patch

import pytest
from test_jaka import hand
from test_jaka_seek_v5 import held as held
from test_jaka_structured import events, isolate as isolate, station as station
from test_jaka_v7_plans import submit
from test_jaka_visual_stages import _simulate_closure

from src.control.primitives import MotionStop
from src.vision.capture import CaptureWarning


def assert_pair(b, reply):
    photo, = reply["observations"]
    assert photo["after_result_id"] == reply["attempted_steps"][0]["result_id"]
    assert b.store.last["result_id"] == reply["last_result"]["result_id"]
    obs = b.store.latest
    assert photo["available"] and photo["obs_id"] == photo["visual"]["obs_id"] == obs.id
    assert photo["exposure_s"] == dict(over_shoulder=obs.frames["external"]["time_s"],
                                       wrist=obs.frames["wrist"]["time_s"])
    assert len(reply["images"]) == 2
    assert {(image["camera"], image["obs_id"]) for image in reply["images"]} == {
        ("over_shoulder", obs.id), ("wrist", obs.id)}
    event = next(e for e in reversed(events(b)) if e["kind"] == "automatic_observation")
    assert {key: event[key] for key in photo} == photo
    return photo


@pytest.mark.parametrize("step", [
    dict(skill="move_to_contact", max_dist_mm=3),
    dict(skill="probe_contact", axis="x_mm"),
    dict(skill="apply_correction", direction="+y"),
    dict(skill="act_on_contact", target_depth_mm=3),
    dict(skill="verify_bottom", expected_depth_mm=3),
    dict(skill="unload_contact"),
])
def test_each_executed_contact_returns_a_new_pair(held, step):
    b, arm = held
    if step["skill"] in ("probe_contact", "apply_correction", "verify_bottom"):
        arm.pose[2, 3] = .140
    before = b.store.serial
    r = submit(b, step)
    assert r["last_result"]["status"] in ("ok", "partial"), r["last_result"]
    assert r["last_result"]["skill"] == step["skill"] and r["motion_permission"] == "enabled"
    assert b.store.serial == before + 1
    assert_pair(b, r)


def test_close_then_open_without_bottom_verification_records_both_grip_states(station):
    b = station
    closed = assert_pair(b, _simulate_closure(b))

    def release(opening):
        assert opening == 1
        b.p.hand.snapshot = hand
        return b.p.read()

    b.p.grip.side_effect = release
    r = submit(b, dict(skill="gripper", opening="open"))
    opened = assert_pair(b, r)
    assert b.store.get(closed["obs_id"]).meta["holding"]
    assert not b.store.get(opened["obs_id"]).meta["holding"]
    assert r["last_result"]["data"]["opening"] == "open" and not r["state"]["gripper"]["holding"]


def test_local_abort_keeps_observation_without_dispatching_the_next_action(held):
    b, arm = held
    arm.pose[0, 3] = .0008
    r = submit(b, dict(skill="move_to_contact", max_dist_mm=3), dict(skill="gripper", opening="open"))
    assert r["last_result"]["status"] == "partial" and r["action_status"] == "aborted"
    assert r["discarded_steps"] == 1 and r["motion_permission"] == "enabled"
    assert r["last_result"]["data"]["abort"]["reason"] == "lateral_limit"
    assert_pair(b, r)
    b.p.grip.assert_not_called()


@pytest.mark.parametrize("step", [dict(skill="probe_contact", axis="x_mm"),
                                  dict(skill="apply_correction", direction="+x")])
def test_no_probe_or_correction_execution_no_automatic_pair(held, step):
    b, arm = held
    arm.pose[2, 3] = .1405
    arm.floor = 4.
    before = b.s.cameras.capture.call_count
    r = submit(b, step)
    assert r.get("contact_evidence", {}).get("executed") is False, r["last_result"]
    assert not r["images"] and not r["observations"] and b.s.cameras.capture.call_count == before


def test_consecutive_contact_actions_keep_separate_pairs(held):
    b, _ = held
    r = submit(b, dict(skill="move_to_contact", max_dist_mm=3), dict(skill="unload_contact"))
    photos = r["observations"]
    assert len(photos) == 2 and photos[0]["obs_id"] != photos[1]["obs_id"]
    assert [photo["after_result_id"] for photo in photos] == [s["result_id"] for s in r["attempted_steps"]]
    assert [image["obs_id"] for image in r["images"]] == [p["obs_id"] for p in photos for _ in range(2)]


def test_partial_unload_keeps_the_release_receipt_separate(held):
    b, _ = held
    summary = dict(status="partial", force_after_N=1.2, force_reduction_N=-.3)
    result = dict(unload=dict(summary, reason="force_increased"), replan_required=True)
    with patch.object(b.h, "_unload_contact", return_value=result):
        r = submit(b, dict(skill="unload_contact"), dict(skill="unload_contact"))
    assert r["discarded_steps"] == 1 and r["last_result"]["data"] == summary
    assert r["last_result"]["status"] == "partial"
    assert_pair(b, r)


@pytest.mark.parametrize("case", ["disabled", "blocked", "locked"])
def test_unexecuted_locked_or_disabled_does_not_capture(held, case):
    b, _ = held
    before = b.s.cameras.capture.call_count
    if case == "disabled":
        b.ep.s.auto_capture = False
    elif case == "blocked":
        b.p.reference = None
    else:
        b.h._unload_contact = Mock(side_effect=MotionStop("lost telemetry"))
    r = submit(b, dict(skill="unload_contact"))
    assert r["last_result"]["status"] == dict(disabled="ok", blocked="blocked", locked="interrupted")[case]
    assert (r["motion_permission"] == "locked") == (case == "locked")
    assert not r["images"] and not r["observations"] and b.s.cameras.capture.call_count == before


@pytest.mark.parametrize("inspect_first", [True, False])
def test_automatic_image_shared_by_explicit_capture_and_inspections_within_one_plan(held, inspect_first):
    b, _ = held
    before = b.s.cameras.capture.call_count
    reads = [dict(skill="inspect", camera="wrist"), dict(skill="locate")]
    r = submit(b, dict(skill="unload_contact"), *(reads if inspect_first else reversed(reads)),
               dict(skill="inspect", camera="over_shoulder"))
    photo = assert_pair(b, r)
    assert b.s.cameras.capture.call_count == before + 1
    assert b.v.shared_observation is None
    assert r["last_result"]["data"]["obs_id"] == photo["obs_id"]
    fresh = submit(b, dict(skill="locate"), plan_id="new_exposure")
    assert fresh["last_result"]["data"]["obs_id"] != photo["obs_id"]
    assert b.s.cameras.capture.call_count == before + 2


def test_measurement_error_does_not_discard_images_or_change_action_status(held):
    b, _ = held
    with patch.object(b.v, "visual_evidence", side_effect=ValueError("unobservable")):
        r = submit(b, dict(skill="unload_contact"))
    assert r["action_status"] == "completed" and r["last_result"]["status"] == "ok"
    assert assert_pair(b, r)["visual"]["issues"] == ["unobservable"]


@pytest.mark.parametrize("warning", ["sync_timeout", "camera_unavailable"])
def test_failed_capture_cannot_attach_an_earlier_default_image_even_on_next_turn(held, warning):
    b, _ = held
    old = b.store.latest.id
    b.s.cameras.capture.side_effect = lambda: CaptureWarning(warning, 2.)
    read = dict(skill="inspect", camera="wrist")
    r = submit(b, dict(skill="unload_contact"), read)
    photo, = r["observations"]
    assert not photo["available"] and photo["reason"] == r["camera_warning"]["reason"] == warning
    assert r["attempted_steps"][0]["status"] == "ok" and r["action_status"] == "completed"
    assert bool(r["motion_paused"]) == (warning == "camera_unavailable")
    for result in (r, submit(b, read, plan_id="retry")):
        assert not result["images"] and result["last_result"]["status"] == "failed"
        assert result["last_result"]["issues"] == ["current_observation_unavailable"]
    archived = submit(b, dict(read, obs_id=old), plan_id="read_old")
    assert archived["images"][0]["obs_id"] == old
