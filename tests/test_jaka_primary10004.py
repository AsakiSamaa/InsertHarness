"""Offline primary telemetry. Do not load a vendor library or connect a socket."""
from contextlib import closing
import json
import math
from pathlib import Path
from queue import Queue
from threading import Event
from unittest.mock import Mock
import zlib

import pytest
from src.common.safety import SafetyError
from src.drivers.hardware import JakaRobot
from src.drivers.native_sdk import NativeRC
from src.drivers.status_10004 import Latest10004

from src.control.controller import PassiveRobot


REPLY = (Path(__file__).parent / "data/jaka10004.zlib").read_bytes()
CAPTURE = json.loads(zlib.decompress(REPLY))


@pytest.fixture
def wire(monkeypatch):
    incoming = Queue()
    sock = Mock()
    sock.recv.side_effect = lambda size: incoming.get(timeout=2)
    sock.shutdown.side_effect = lambda how: incoming.put(b"")
    sock.getsockopt.return_value = bytes(192)
    connect = Mock(return_value=sock)
    monkeypatch.setattr("src.drivers.status_10004.socket.create_connection", connect)
    # Skip both constructors. They would otherwise load a .so and log in.
    robot = JakaRobot.__new__(JakaRobot)
    rc = robot.rc = NativeRC.__new__(NativeRC)
    rc.ip, rc._status_stream, rc.primary_10004 = "offline", None, True
    try:
        yield robot, incoming
    finally:
        if rc._status_stream is not None:
            rc._status_stream.close()
        connect.assert_called_once_with(("offline", 10004), timeout=.2)
        assert all(c.args == (b'{"cmdName":"data_request"}',) for c in sock.sendall.call_args_list)


def test_native_pinned_sample_uses_one_real_frame_and_raw_observer(wire):
    robot, incoming = wire
    rc = robot.rc
    rc.status_hook = Mock(return_value="derived")
    rc.raw_packet_observer = Mock()
    incoming.put(REPLY[:30])
    incoming.put(REPLY[30:])
    s = robot.sample()
    assert isinstance(rc._status_stream, Latest10004)
    assert s.timestamp == rc._status_stream.latest_stamp() == s.observation["telemetry_time"]
    assert s.q == pytest.approx([math.radians(v) for v in CAPTURE["joint_actual_position"]])
    assert s.observation["tcp"] == pytest.approx(
        [v/1000 for v in CAPTURE["actual_position"][:3]] +
        [math.radians(v) for v in CAPTURE["actual_position"][3:]])
    assert s.observation["force"]["raw"] == [-2., -.7, 16.6, .1, 0., 0.]
    assert s.observation["force"]["contact"] == CAPTURE["torqsensor"][1][2]
    assert s.derived == "derived" and s.powered and not s.enabled
    assert not s.estop and not s.collision and not s.drag and not s.error
    with pytest.raises(SafetyError, match="未使能"):
        s.require_ready()
    assert rc.is_in_pos() == (0, 1)
    rc.status_hook.assert_called_once_with(CAPTURE, s.timestamp)
    batch, ns = rc.raw_packet_observer.call_args.args
    assert batch == [(CAPTURE, zlib.decompress(REPLY).decode())]
    assert abs(ns / 1e9 - s.timestamp) < 1e-8
    metrics = rc.telemetry_diagnostics()
    assert metrics["port"] == 10004 and metrics["parsed_frames"] == 1
    assert metrics["received_bytes"] == len(REPLY) and "kernel_tcp" in metrics


def test_only_published_frames_advance_the_servo_clock(wire):
    _, incoming = wire
    entered, release = Event(), Event()

    def delayed_hook(frame, stamp):
        entered.set()
        assert release.wait(2)
        return stamp

    with closing(Latest10004("offline", derive=delayed_hook)) as stream:
        assert stream.latest_stamp() == 0
        incoming.put(REPLY)
        assert entered.wait(2)
        try:
            assert stream.latest_stamp() == 0
        finally:
            release.set()
        sample = PassiveRobot(stream).sample()
        assert sample.timestamp == stream.latest_stamp() == stream.last_read_derived
        assert sample.observation["force"]["raw"] == CAPTURE["torqsensor"][1][3]
        assert stream.read()[1] == sample.timestamp
    with pytest.raises(RuntimeError, match="closed"):
        stream.check_health()


def test_coalesced_packets_share_timestamp_and_alarm_reaches_consumer(wire):
    robot, incoming = wire
    hook = robot.rc.status_hook = Mock()
    alarm = dict(CAPTURE, errcode="0x1", protective_stop=1, emergency_stop=1, drag_status=True)
    payload = json.dumps(alarm).encode()
    alarm["len"] = len(payload)
    incoming.put(REPLY + zlib.compress(json.dumps(alarm).encode()))
    s = robot.sample()
    assert s.collision and s.estop and s.drag and s.error == 1
    with pytest.raises(SafetyError, match="0x000001"):
        s.require_ready()
    assert [call.args for call in hook.call_args_list] == [(CAPTURE, s.timestamp), (alarm, s.timestamp)]


@pytest.mark.parametrize("fault", ["eof", "bad_zlib", "hook"])
def test_primary_failure_latches_no_retry_or_stale_cache(wire, fault):
    robot, incoming = wire
    rc = robot.rc
    rc.status_hook = Mock(side_effect=[None, RuntimeError("invalid force telemetry")])
    incoming.put(REPLY)
    robot.sample()
    stream = rc._status_stream
    incoming.put(dict(eof=b"", bad_zlib=b"not zlib", hook=REPLY)[fault])
    stream.thread.join(2)
    assert not stream.thread.is_alive()
    for check in (stream.latest_stamp, stream.check_health, robot.sample):
        with pytest.raises(RuntimeError) as error:
            check()
        assert error.value is stream.error


def test_primary_station_hook_advances_pose_and_force_on_the_same_frame(wire, monkeypatch):
    from test_jaka import CONFIG
    from src.calibration.calibration import load_calibration
    from src.control.controller import JakaController

    robot, incoming = wire
    monkeypatch.setenv("JAKA_SERVO_HZ", "125")
    calibration = load_calibration(CONFIG.with_name("jaka.peg.local.json"))
    port = JakaController(calibration, robot, None, Mock(), None, None, live=False)
    robot.rc.primary_10004 = port.fast
    robot.rc.status_hook = port.receive
    incoming.put(REPLY)
    sample = robot.sample()
    assert port.dt == .008 and port.fast and not port.m["status_10004"]
    assert port.wrench_packets == 1 and port.raw_stamp == sample.timestamp == port.history[-1][0]
    assert sample.q == pytest.approx(port.history[-1][1])
    assert port.wrench_of(sample) == pytest.approx(
        [.313962, -.300167, .262433, -.015533, .023874, -.019738], abs=1e-6)


def test_idle_contact_keeps_checking_frozen_reference_after_servo_off(monkeypatch):
    import numpy as np
    from test_jaka import CONFIG
    from src.calibration.calibration import load_calibration
    from src.control.controller import JakaController

    robot = Mock()
    monkeypatch.setenv("JAKA_SERVO_HZ", "125")
    cal = load_calibration(CONFIG.with_name("jaka.peg.local.json"), motion_profile="insertion")
    port = JakaController(cal, robot, None, Mock(), None, None, live=False)
    # Exercise the packet callback, never start a driver or the command loop.
    port.link = Mock()
    port.link.armed.value = port.link.cancel.value = 0
    port.link.snapshot.return_value = None
    port.live = True
    port._resting_contact = (np.array([0., 0., -1., 0., 0., 0.]), False)
    port.wrench_of = Mock(return_value=np.array([0., 0., 78., 0., 0., 0.]))
    port.receive(CAPTURE, 1.)
    assert port.fault is None
    port.wrench_of.return_value[2] = 79.
    port.receive(CAPTURE, 1.008)
    assert "wrench hard stop" in port.fault
    assert not port.link.armed.value and not port.write_calls
