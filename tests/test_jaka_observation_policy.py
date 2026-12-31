"""Synthetic callbacks and a watched mock arm. No hardware, model or wall-clock sleeps."""

import json
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from harness.structured_plan import StructuredPlan
from src.control.jaka import GeminiBuffer
from src.control.primitives import MotionStop
from src.drivers.cameras import CalibratedCameras
from src.vision import station_vision
from src.vision.capture import CaptureWarning
from test_jaka_decisions import call
from test_jaka_four_points import motion  # noqa: F401
from test_jaka_structured import isolate, station  # noqa: F401
from test_jaka_v7_plans import moved, submit
from test_jaka_visual_stages import _path, _simulate_closure


def source(monkeypatch, *, sync=2., gap=2.):
    clock = SimpleNamespace(now=10.)
    clock.monotonic = clock.time = lambda: clock.now
    clock.sleep = lambda n: setattr(clock, "now", clock.now + n)
    monkeypatch.setattr(station_vision, "time", clock)
    cfg = dict(max_view_age_s=.15, max_pair_skew_s=.025, sync_timeout_s=sync, no_new_frame_timeout_s=gap)
    buffers = {name: GeminiBuffer(None, None, None) for name in ("wrist", "external")}
    return clock, station_vision.StationCameras(buffers, cfg, None)


def test_pair_timeout_is_not_a_stream_timeout(monkeypatch):
    clock, cameras = source(monkeypatch)

    def update():
        # Two continuous streams with a constant 40 ms phase and 100 ms period.
        for role, phase in (("external", 0), ("wrist", .04)):
            t = (int((clock.now - phase) * 10) / 10) + phase
            frame = SimpleNamespace(get_global_timestamp_us=lambda t=t: round(t * 1e6))
            cameras[role].pair = (frame, frame, t + .0001)

    result = cameras.synchronized_views(update)
    assert result.reason == "sync_timeout" and not result.missing_roles
    assert result.waited_s == pytest.approx(2., abs=.004)
    assert max(result.frame_age_s.values()) < .11


def test_gap_measured_from_last_arrival_not_request(monkeypatch):
    clock, cameras = source(monkeypatch, sync=3.)
    cameras["wrist"].pair = (None, None, clock.now - 1.8)
    cameras["external"].pair = (None, None, clock.now - .1)
    result = cameras.synchronized_views(lambda: None)
    assert result.reason == "camera_unavailable" and result.missing_roles == ("wrist",)
    assert result.waited_s == pytest.approx(.2, abs=.004)
    assert result.frame_age_s["wrist"] == pytest.approx(2., abs=.004)
    with pytest.raises(MotionStop, match="robot feedback"):
        cameras.synchronized_views(Mock(side_effect=MotionStop("robot feedback")))


def test_callbacks_detect_a_completed_outage_between_actions(monkeypatch):
    clock, cameras = source(monkeypatch)
    frame = SimpleNamespace(get_index=lambda: 1, get_timestamp_us=lambda: 0)
    frames = SimpleNamespace(get_color_frame=lambda: frame, get_depth_frame=lambda: frame)
    buf = cameras["wrist"]
    buf.submit(frames, clock.now)
    buf.submit(frames, clock.now + 1.)  # duplicate does not reset the clock
    assert "wrist" in cameras.stream_status(clock.now + 2.)["missing_roles"]
    frame.get_index = lambda: 2
    buf.submit(frames, clock.now + 2.1)
    assert cameras.stream_status(clock.now + 2.1)["last_gap_at"] == clock.now + 2.1


def test_a_frozen_depth_frame_cannot_extend_rgbd_freshness(monkeypatch):
    clock, cameras = source(monkeypatch)
    rgb = SimpleNamespace(get_index=lambda: 1, get_timestamp_us=lambda: 0)
    depth = SimpleNamespace(get_index=lambda: 2, get_timestamp_us=lambda: 0)
    frames = SimpleNamespace(get_color_frame=lambda: rgb, get_depth_frame=lambda: depth)
    buf = cameras["external"]
    buf.submit(frames, clock.now)
    rgb.get_index = lambda: 3
    buf.submit(frames, clock.now + 1.8)
    assert "external" in cameras.stream_status(clock.now + 2.)["missing_roles"]


@pytest.mark.parametrize("ordered", [True, False])
def test_unrelated_missing_history_never_blocks_path(motion, ordered):
    b = motion
    b.virtual_dispatch = True
    b.p.follow.side_effect = lambda plan, *_: moved(b, plan)
    run = submit if ordered else lambda b, *steps: b.send(*steps)
    reply = run(b, dict(skill="get_contact_response"), _path(b))
    assert reply["attempted_steps"][0]["status"] == "partial"
    assert reply["last_result"]["data"]["execution"]["trajectory_completed"]
    assert [img["camera"] for img in reply["images"]] == ["over_shoulder", "wrist"]
    assert reply["observations"][0]["after_result_id"] == reply["last_result"]["result_id"]
    assert not reply["discarded_steps"] and len(b.ep.turn_pictures) == 2


def test_following_locate_shares_one_exposure_and_keeps_both_receipts(motion):
    b = motion
    b.virtual_dispatch = True
    b.p.follow.side_effect = lambda plan, *_: moved(b, plan)
    before = b.s.cameras.capture.call_count
    reply = submit(b, _path(b), dict(skill="locate"))
    move, detection = reply["attempted_steps"]
    assert b.s.cameras.capture.call_count == before + 1
    assert move["data"]["execution"]["trajectory_completed"]
    assert reply["last_result"]["result_id"] == detection["result_id"]
    obs_id = detection["data"]["obs_id"]
    photo, = reply["observations"]
    assert photo["available"] and photo["after_result_id"] == move["result_id"]
    assert photo["obs_id"] == photo["visual"]["obs_id"] == obs_id
    assert set(photo["exposure_s"]) == {"over_shoulder", "wrist"}
    assert [pic["obs_id"] for pic in reply["images"]] == [obs_id, obs_id]
    assert reply["state"]["observation_current"]


@pytest.mark.parametrize("timeout", [True, False])
def test_tip_and_auto_capture_share_the_exposure_or_warning(motion, timeout):
    b = motion
    b.measure("peg", "top_face")
    _simulate_closure(b)
    b.virtual_dispatch = True
    b.p.follow.side_effect = lambda plan, *_: moved(b, plan)
    before = b.s.cameras.capture.call_count
    if timeout:
        b.s.cameras.capture.side_effect = lambda: CaptureWarning("sync_timeout", 2.)
    path = _path(b)
    for i, name in enumerate(("via_1", "via_2", "target"), 1):
        path[name] = (b.start[:3, 3] * 1000 + [0, 0, i]).tolist()
    reply = submit(b, path, dict(skill="measure_tip"), plan_id="lift_and_measure")
    move, tip = reply["attempted_steps"]
    assert move["data"]["execution"]["trajectory_completed"]
    assert b.s.cameras.capture.call_count == before + 1
    assert tip["skill"] == "measure_tip" and b.p.offset is None
    photo, = reply["observations"]
    assert photo["after_result_id"] == move["result_id"]
    if timeout:
        assert photo["reason"] == "sync_timeout" and not photo["available"]
        assert not reply["images"] and not reply["motion_paused"]
    else:
        assert photo["available"] and photo["obs_id"] == reply["last_result"]["data"]["obs_id"]
        assert [pic["obs_id"] for pic in reply["images"]] == [photo["obs_id"]] * 2


def test_sync_warning_leaves_receipt_and_next_motion_independent(motion):
    b = motion
    b.s.cameras.capture.side_effect = lambda: CaptureWarning("sync_timeout", 2.)
    with patch.object(b.p, "follow", side_effect=lambda plan, *_: moved(b, plan)) as follow:
        reply = submit(b, _path(b), dict(skill="inspect", result_id="bad", fields=["absent"]), _path(b))
    assert follow.call_count == 2 and not reply["discarded_steps"]
    assert reply["last_result"]["status"] == "ok" and not reply["motion_paused"]
    assert reply["last_result"]["data"]["execution"]["trajectory_completed"]
    assert len(reply["observations"]) == 2 and not reply["images"]
    assert reply["camera_warning"]["reason"] == "sync_timeout"
    assert not reply["state"]["observation_current"]
    assert not b.s.over


def test_no_frame_pauses_only_future_commands_and_recovery_requires_new_plan(motion):
    b = motion
    b.virtual_dispatch = True
    b.p.follow.side_effect = lambda plan, *_: moved(b, plan)
    capture = b.s.cameras.capture.side_effect
    b.s.cameras.capture.side_effect = lambda: CaptureWarning("camera_unavailable", 2.)
    reply = submit(b, _path(b), dict(skill="gripper", opening="close"))
    assert reply["event"] == "motion_paused" and reply["discarded_steps"] == 1
    assert reply["motion_paused"] and not b.s.over and not b.p.fault
    assert reply["motion_permission"] == "paused" and reply["session_status"] == "active"
    assert reply["last_result"]["data"]["execution"]["trajectory_completed"]
    b.s.cameras.capture.side_effect = capture
    observed = submit(b, dict(skill="locate"), dict(skill="gripper", opening="close"), plan_id="recover")
    assert not observed["motion_paused"] and observed["discarded_steps"] == 1
    assert observed["camera_warning"] is None
    assert observed["motion_permission"] == "enabled" and observed["action_status"] == "completed"
    b.p.grip.assert_not_called()
    assert not b.s.over


def test_no_auto_capture_still_checks_callbacks_between_moves(motion):
    b = motion
    b.ep.s.auto_capture = False
    status = dict(frame_age_s={}, missing_roles=(), last_gap_at=0.)
    b.s.cameras.source = SimpleNamespace(stream_status=lambda: status)
    before = b.s.cameras.capture.call_count

    def run(plan, *_):
        moved(b, plan)
        status["last_gap_at"] = 4.

    b.virtual_dispatch = True
    b.p.follow.side_effect = run
    reply = submit(b, _path(b), _path(b))
    assert reply["motion_paused"] and reply["discarded_steps"] == 1
    assert not reply["images"] and not reply["observations"] and not b.s.over
    assert b.s.cameras.capture.call_count == before


def test_hardware_stop_during_observation_cannot_erase_executed_motion(motion):
    b = motion
    b.virtual_dispatch = True
    b.p.follow.side_effect = lambda plan, *_: moved(b, plan)
    b.s.cameras.capture.side_effect = MotionStop("hardware fault")
    reply = json.loads(StructuredPlan(b.ep).run(call("run_plan", steps=[_path(b)])))
    assert reply["action_status"] == "completed" and reply["incident"]["reason"] == "hardware fault"
    assert reply["session_status"] == "read_only" and reply["motion_permission"] == "locked"
    assert b.store.last["skill"] == "move_path"
    assert b.store.last["data"]["execution"]["trajectory_completed"]


def test_driver_never_relabels_cached_frame_on_timeout(station):
    b = station
    c = b.s.cameras
    seq, serial = c.seq, b.store.serial
    c.source = SimpleNamespace(synchronized_views=lambda guard: CaptureWarning("sync_timeout", 2.))
    warning = CalibratedCameras.capture(c)
    assert warning.available is False and c.last_warning is warning
    assert c.seq == seq and b.store.serial == serial
