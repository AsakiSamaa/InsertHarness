"""Numerical servo tests. No physical SDK, network or device access."""
from types import SimpleNamespace
from unittest.mock import Mock
import numpy as np
import pytest
from src.control import motion
from src.control.primitives import MotionStop
from test_jaka import CONFIG
from test_jaka_primary10004 import CAPTURE

from src.calibration.calibration import load_calibration
from src.control.controller import JakaController, packet
from src.planning.tcp_path import path


@pytest.fixture
def port(monkeypatch):
    monkeypatch.setenv("JAKA_SERVO_HZ", "125")
    cal = load_calibration(CONFIG.with_name("jaka.peg.local.json"))
    robot = SimpleNamespace(send=Mock(), rc=SimpleNamespace(_status_stream=Mock()))
    p = JakaController(cal, robot, None, Mock(), None, None, live=False)
    p.q = np.array(packet(CAPTURE, 1.).q)
    p.pose = p.chain.flange_pose(p.q) @ p.tip
    p.target = p.pose.copy()
    return p


def test_switch_sets_one_feedback_owner_and_preserves_duration(port):
    p = port
    assert p.dt == .008 and p.fast and not p.m['status_10004']
    assert p.step_limit == 225000 and p.step_limit * p.dt == pytest.approx(36000 * .05)
    assert p.m["speed_mm_s"] == 20 and p.m["rotation_speed_deg_s"] == 1.5
    assert p.m["seek_mm_s"] == p.m["feed_mm_s"] == 1.
    p.history.append((1., p.q))
    p.history.append((1.014, p.q + .01))
    np.testing.assert_allclose(p.joints_at(1.007), p.q + .005)
    p.history.append((1.070, p.q))
    with pytest.raises(MotionStop, match="bracketing"):
        p.joints_at(1.060)


def test_four_point_path_at_new_period(port):
    p = port
    a = p.tcp()
    corners = [a.copy() for _ in range(3)]
    for i, t in enumerate(corners):
        t[2, 3] += .001 * (i + 1)
    plan, _ = path(p, a, corners[-1], via=corners[:2])
    assert len(plan) >= 3 * 7
    q = np.array([p.q] + [point[1] for point in plan])
    assert abs(np.diff(q, axis=0)).max() <= .35 * p.dt / 3 + 1.e-10
    assert max(abs(np.diff([p.pose[2, 3]] + [t[2, 3] for t, _ in plan]))) <= .020 * p.dt + 1.e-10


def test_real_exchange_schedules_single_steps_with_no_extra_sleep(port, monkeypatch):
    # Use the production step calculation, a virtual clock and a test double
    # for the send endpoint. No NativeRC or actual actuator exists here.
    p = port
    clock = [1.]
    p.now = lambda: clock[0]
    p.stamp = p.now()
    p.active = True

    def advance(dt):
        clock[0] += dt

    monkeypatch.setattr("src.control.controller.time", SimpleNamespace(sleep=advance))
    monkeypatch.setattr(motion, "allowed", lambda: True)
    sent = []
    latest = p.robot.rc._status_stream.latest_stamp
    latest.side_effect = p.now

    def fake_send(q, steps):
        assert steps == 1
        sent.append(p.now())
        p.q = q
        advance(.003)  # Synthetic synchronous send cost.

    def observe():
        p.stamp = p.now()
        advance(.001)
        return dict(time_s=p.stamp)

    p.robot.send = fake_send
    p.read = observe
    for _ in range(125):
        assert p.exchange([0., 0., -.008], [0., 0., 0.], None)["time_s"] > sent[-1]
    np.testing.assert_allclose(np.diff(sent), .008, atol=1e-10)
    assert p.commands == 125
    p.supervisor.report()
    event = p.rec.event.call_args.args[0]
    assert event["command_hz"] == pytest.approx(125.) and event["p99_send_ms"] == pytest.approx(3.)
    # A 30 ms stall skips slots. The next command uses a new packet and stays one period long.
    before = p.target[2, 3]
    advance(.03)
    p.exchange([0., 0., -.008], [0., 0., 0.], None)
    assert len(sent) == 126 and p.late_packets == 1
    assert p.target[2, 3] - before == pytest.approx(-8e-6)
    # No newer packet inside the hard gap still ends the session without a command.
    advance(.03)
    held = p.stamp
    latest.side_effect = lambda: held
    with pytest.raises(MotionStop, match="feedback gap"):
        p.exchange([0., 0., -.008], [0., 0., 0.], None)
    assert len(sent) == 126 and p.now() - held <= .102
    advance(.03)
    with pytest.raises(MotionStop, match="fresh"):
        p.exchange([0., 0., -.008], [0., 0., 0.], None)


def test_late_slot_rebases_without_a_catch_up_burst(port, monkeypatch):
    p = port
    clock = [0.]
    p.now = lambda: clock[0]

    def advance(dt):
        clock[0] += dt

    monkeypatch.setattr("src.control.controller.time", SimpleNamespace(sleep=advance))
    for dt in (0., .014, .001):
        advance(dt)
        p.supervisor.pace()
        p.supervisor.sent(p.now(), p.now())
    assert [s[0] for s in p.supervisor.timing] == pytest.approx([0., .014, .022])


def test_unpublished_data_cannot_release_a_wait(port):
    p = port
    p.history.append((4., p.q))
    p.robot.rc._status_stream.latest_stamp.side_effect = [1., RuntimeError("stream lost")]
    with pytest.raises(RuntimeError, match="stream lost"):
        p.supervisor.wait_next(2., 0.)


def test_intermediate_fault_is_latched_and_cached_force_belongs_to_one_sample(port):
    p = port
    with_ready = dict(CAPTURE, enabled=True, emergency_stop=0, protective_stop=0, drag_status=0, errcode=0)
    p.streaming = True
    p.receive(dict(with_ready, protective_stop=1), 1.)
    assert "readiness" in p.fault
    s = packet(with_ready, 1.01)
    s.derived = p.receive(with_ready, 1.01)
    assert "readiness" in p.fault
    p.streaming = False
    p._feedback = lambda r: (r, dict(dm_grasp=1, position_raw=0, requested_position_raw=0, dm_init=0, status_time=r.timestamp), False)
    p.wrench_of = Mock(wraps=p.wrench_of)
    assert np.allclose(p.read(s)["wrench_world"], s.derived[2])
    p.wrench_of.assert_not_called()
    other = packet(with_ready, 1.02)
    other.derived = s.derived
    p.read(other)
    p.wrench_of.assert_called_once()


def test_cached_ik_is_single_use_and_requires_the_exact_goal(port, monkeypatch):
    p = port
    p.stamp = 10.
    original = p.solve_servo_step
    with_current = p.pose.copy()
    calculated = original(with_current)
    from src.control import jaka
    ik = Mock(wraps=jaka.step_ik)
    monkeypatch.setattr(jaka, "step_ik", ik)
    p.supervisor.await_joint_step(p.q, with_current)
    assert ik.call_count == 1
    assert np.allclose(p.solve_servo_step(with_current), calculated) and ik.call_count == 1
    p.solve_servo_step(with_current)
    assert ik.call_count == 2
    p.supervisor.await_joint_step(p.q, with_current)
    changed = with_current.copy()
    changed[0, 3] += .000001
    p.solve_servo_step(changed)
    assert ik.call_count == 4


def test_read_only_benchmark_explicit_mode_uses_only_mocked_status(monkeypatch):
    from offline import bench125
    sock = bench125.FakeSocket(212.)
    connect = Mock(return_value=sock)
    monkeypatch.setattr("socket.create_connection", connect)
    monkeypatch.setattr(bench125, "require_route", Mock())
    result = bench125.run(5, 212., station_read_only=True)
    assert connect.call_count == 1 and connect.call_args.args[0][1] == 10004
    assert result["actual_commands"] == result["raw_change_hz"] == result["joint_change_hz"] == 0
    assert result["virtual_issues"] == 5 and result["nominal_reply_hz"] is None
