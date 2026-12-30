"""Numerical planning, controller and startup tests. No SDK, device, or live actuator."""
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest
import test_jaka as fake
from scipy.spatial.transform import Rotation
from test_jaka_auto_tare_v6 import untared as untared
from test_jaka_seek_v5 import held as held, seek
from test_jaka_four_points import motion as motion
from test_jaka_structured import isolate as isolate, station as station

from src.control.jaka import JointStepTooLarge
from src.control.primitives import ContactAbort, ContactPrimitives, MotionStop
from harness import session
from harness.review import review_action
from src.planning import tcp_path
from src.calibration.calibration import load_calibration
from src.control.controller import JakaController
from src.drivers.dm_tac_g import FEEDBACK, decode_status
from src.vision.capture import CaptureWarning, ObservationUnavailable


CONFIG = Path(__file__).resolve().parents[1] / 'config/jaka.peg.local.json'


def test_insertion_default_tare_uses_full_second(untared):
    b, arm, tare = untared
    b.p.m["tare_duration_s"] = load_calibration(CONFIG, motion_profile="insertion").cfg["motion"]["tare_duration_s"]
    assert seek(b, 3)["auto_tare"]
    assert (b.p.tare_info["samples"] - 1) * arm.dt >= 1. - 1e-9
    tare.assert_called_once()


def test_local_wrench_limits_are_shared_and_applied():
    limits = load_calibration(CONFIG, motion_profile="insertion").cfg["motion"]["contact_limits"]
    assert limits == {"force_N": 50., "moment_Nm": 5., "lateral_N": 30.}
    obs = dict(wrench_world=np.array([0., 0., 1., 0., .2, 0.]), limited=False,
               time_s=0., tcp_pos_m=np.zeros(3), target_m=np.zeros(3), tcp_quat_wxyz=np.array([1., 0., 0., 0.]))
    def controller(**overrides):
        return ContactPrimitives(lambda: obs, None, limits=dict(limits, **overrides))
    np.testing.assert_allclose(controller()._reaction(obs), obs["wrench_world"])
    for override in (dict(force_N=.8), dict(moment_Nm=.1)):
        with pytest.raises(ContactAbort, match="_limit"):
            controller(**override)._reaction(obs)
    obs["wrench_world"][0] = 1.
    seek = controller(lateral_N=.8).move_until_contact("-z", 1., 1., 3.)
    assert not seek.contacted and seek.reason == "lateral_limit" and seek.abort["limit"] == .8


@pytest.mark.parametrize('init', [0, 1])
def test_startup_prepares_dm_once_without_releasing_or_moving_arm(init):
    case = fake.HandStartupTests()
    case.setUp()
    try:
        p = case.start_dm(decode_status(init, 1, 1000, 1000), clearance=True)
        p.profile, p.wrench_packets = 'jaka_static', 3

        def home(guard):
            guard()
            case.initial = decode_status(1, 1, 1000, 1000)
        case.device.home_open.side_effect = home
        case.device.register.side_effect = lambda address: 1 if address == FEEDBACK else 0
        with patch.object(session, 'peg_model_loaded', return_value=True):
            before = p.read()
            assert session.prepare_peg_gripper(p, before)
            session.check_empty_peg_start(p)
            assert not session.prepare_peg_gripper(p, p.read())
        assert case.stop.confirm_hand_clear.call_count == int(not init)
        assert case.device.home_open.call_count == int(not init)
        case.device.move.assert_not_called()
        assert p.commands == 0
    finally:
        case.doCleanups()


@pytest.mark.parametrize('live,held,grasp', [(False, False, 1), (True, True, 2), (True, False, 3)])
def test_no_auto_prepare_for_readonly_or_nonempty(live, held, grasp):
    p = SimpleNamespace(live=live, resumed_hold=False, prepare_hand=Mock())
    state = dict(holding=held, hand=decode_status(1, grasp, 1000, 1000))
    assert not session.prepare_peg_gripper(p, state)
    p.prepare_hand.assert_not_called()


@pytest.mark.parametrize('hz', [20, 125])
def test_insertion_profile_and_joint_check(hz, monkeypatch):
    monkeypatch.setenv('JAKA_SERVO_HZ', str(hz))
    cal = load_calibration(CONFIG, motion_profile="insertion")
    m = cal.cfg['motion']
    assert m['rotation_speed_deg_s'] == 10 and m['free_joint_rad_s'] == .3
    assert m['tare_duration_s'] == 1.
    p = JakaController(cal, None, None, Mock(), None, None, live=False)
    p.q = np.zeros(6)
    # Isolate the active rate check from the shared JAKA IK solver.
    with patch("src.control.jaka.JakaPort.solve_servo_step", return_value=p.q + .301 * p.dt):
        with pytest.raises(JointStepTooLarge):
            p.solve_servo_step(np.eye(4))
    assert not p.commands


def test_terminal_residuals_remain_observations(motion):
    b = motion
    b.virtual_dispatch = True
    # This fake follows no steps. A 2.83 mm residual is kept in the result
    # even though no tracking fault or interruption was reported.
    b.p.follow.side_effect = lambda *_: None
    reply = b.move()
    result = reply['last_result']['data']
    assert reply['event'] == 'observation_ready' and result['error']['position_mm'] > 1
    assert result['execution']['trajectory_completed'] and not b.ep.objective.completed.reached
    np.testing.assert_allclose(result['actual']['xyz_mm'], b.start[:3, 3] * 1000)


def test_real_and_simulated_insertion_use_the_same_limits():
    from simulation.controller import Controller

    real = load_calibration(CONFIG, motion_profile="insertion").cfg["motion"]
    sim = Controller(SimpleNamespace(period_s=.008, engine="jaka"))
    for name in ("motion_profile", "speed_mm_s", "rotation_speed_deg_s", "free_joint_rad_s",
                 "force_stop_N", "moment_stop_Nm", "contact_stop_N", "free_stop_N", "unload_limits",
                 "contact_limits", "probe_rcm", "tare_duration_s", "seek_mm_s", "feed_mm_s"):
        assert sim.m[name] == real[name]
    with pytest.raises(ValueError, match="motion_profile"):
        load_calibration(CONFIG, motion_profile="unknown")


def test_long_rotation_requires_both_the_insertion_profile_and_a_trajectory_action():
    origin = np.eye(4)
    end = origin.copy()
    end[:3, :3] = Rotation.from_euler("z", 12, degrees=True).as_matrix()
    port = SimpleNamespace(dt=.008, offset=None, m=load_calibration(CONFIG).cfg["motion"])
    for action in ("goto", "rotate", "move_path"):
        with pytest.raises(ValueError, match="single-step"):
            tcp_path.interpolation(port, origin, end, action=action)
    port.m = load_calibration(CONFIG, motion_profile="insertion").cfg["motion"]
    with pytest.raises(ValueError, match="single-step"):
        tcp_path.interpolation(port, origin, end, action="goto")
    ticks, _ = tcp_path.interpolation(port, origin, end, action="rotate")
    assert ticks * port.dt >= 12 / port.m["rotation_speed_deg_s"]


def test_simulation_reports_measured_endpoint_after_last_command():
    from simulation.controller import Controller

    device = SimpleNamespace(period_s=.008, engine="jaka", tcp=lambda: np.eye(4),
                             read=lambda: dict(limited=False, wrench_world=np.zeros(6)))
    port = Controller(device)
    port.read = lambda: dict(target_m=np.zeros(3), target_rotation=np.eye(3))
    # Simulate a device accepting every tick with no measured response.
    port.increment = Mock()
    target = port.tcp()
    target[0, 3] += .002
    move = port.follow([target])
    assert port.increment.called and move.trajectory_completed and not move.reached
    assert move.err_mm == pytest.approx(2.) and move.err_deg == pytest.approx(0.)


def test_free_path_cannot_erase_a_contact_overload_before_checking_it():
    from simulation.controller import Controller

    w = np.array([0., 0., 5., 0., 0., 0.])
    device = SimpleNamespace(period_s=.008, engine="jaka", tcp=lambda: np.eye(4),
                             read=lambda: dict(limited=False, wrench_world=w))
    port = Controller(device)
    port.reference = -w
    port.increment = Mock()
    goal = port.tcp()
    goal[0, 3] += .002
    with pytest.raises(MotionStop, match="10 N"):
        port.follow([goal])
    assert port.fault and port.step == 0
    port.increment.assert_not_called()


def test_free_motion_and_probe_use_the_station_profile_without_cameras(held):
    b, _ = held
    host, port = b.h, b.p
    host.cameras = None
    previous = port.region
    with patch("harness.host.path", return_value=([], False)) as planner, \
         patch("harness.host.region_for", side_effect=AssertionError("used a visual aperture")):
        move = host._move_path(via_1=[0, 400, 102], via_2=[0, 400, 103], target=[0, 400, 104], dry_run=True)
        assert planner.call_args.kwargs["action"] == "move_path"
        assert move.ok and not move.trajectory_completed and port.region is previous
    assert host.check_probe(axis=[1, 0, 0]) == 3.
    port.m["motion_profile"] = "legacy"
    host.cameras = b.s.cameras
    with pytest.raises(ValueError, match="direction"):
        host.check_probe(axis=[1, 0, 0])


@pytest.mark.parametrize("method", ["look", "measure_insert_depth", "estimate_tip"])
def test_observation_failure_is_not_replaced_by_cached_frames(held, method):
    b, arm = held
    camera = b.s.cameras
    warning = CaptureWarning("sync_timeout", 2.)
    camera.capture.side_effect = lambda: warning
    b.h.geometry["peg"] = dict(radius_mm=6.)
    b.h.prior = arm.offset
    assert camera.frames and camera.cache
    with pytest.raises(ObservationUnavailable) as info:
        b.h.dispatch(method, (), {})
    assert info.value.result is warning


@pytest.mark.parametrize("method", ["look", "measure_insert_depth", "estimate_tip", "verify"])
def test_camera_guard_stop_propagates_through_host_dispatch(held, method):
    b, arm = held
    b.s.cameras.capture.side_effect = MotionStop("controller fault")
    b.h.geometry["peg"] = dict(radius_mm=6., peg_length_mm=35.)
    b.h.prior = arm.offset
    b.h.insert_geometry = b.h.geometry["hole"], b.h.geometry["peg"]
    b.h.insertion = dict(inserted_depth=10.)
    with pytest.raises(MotionStop, match="controller fault"):
        b.h.dispatch(method, (), dict(evidence_only=True) if method == "verify" else {})


def test_review_does_not_present_a_previous_pair_as_current(station):
    b = station
    b.explicit_review = True
    b.s.execution_mode = "review"
    action = dict(method="goto", by=[0., 0., .001])
    b.s.cameras.capture.side_effect = lambda: CaptureWarning("sync_timeout", 2.)
    b.ep.stop.choose_action.return_value = "n"
    review_action(b.ep, "test", action, None)
    prompt = b.ep.stop.choose_action.call_args.args[0]
    assert "sync_timeout" in prompt and "双机图像 #" not in prompt
    b.s.cameras.capture.side_effect = lambda: CaptureWarning("camera_unavailable", 2.)
    assert "camera_unavailable" in review_action(b.ep, "test", action, None)
    b.ep.stop.choose_action.assert_called_once()
    b.p.follow.assert_not_called()
    assert not b.s.over


@pytest.mark.parametrize('hz', [20, 125])
def test_long_mixed_pose_with_offset_has_no_artificial_goal_limit(hz, monkeypatch):
    monkeypatch.setenv('JAKA_SERVO_HZ', str(hz))
    cal = load_calibration(CONFIG, motion_profile="insertion")
    m = cal.cfg['motion']
    folder = CONFIG.parents[1] / 'tests/data/shadow'
    with (folder / 'events.jsonl').open() as stream:
        row = next(r for r in map(json.loads, stream) if r['kind'] == 'camera_alignment')
    q = np.asarray(row['observation_q_rad'])
    tip = np.asarray(m['flange_T_hand'])
    p = SimpleNamespace(chain=cal.chain, m=m, tip=tip, q=q, step=0, step_limit=cal.cfg['step_limit'],
                        dt=m['period_s'], guard=lambda: None, offset=np.array([1., -1., 30.]), region=None)
    start = tcp_path.active_pose(cal.chain.flange_pose(q) @ tip, p.offset)
    target = start.copy()
    target[:3, 3] += [.12, -.17, .02]
    target[:3, :3] = Rotation.from_rotvec([0., 0., 14.], degrees=True).as_matrix() @ start[:3, :3]
    with pytest.raises(ValueError, match='single-step'):
        tcp_path.path(p, start, target)
    with patch.object(tcp_path, "step_ik", wraps=tcp_path.step_ik) as ik:
        plan, _ = tcp_path.path(p, start, target, action="move_path")
        assert ik.call_count < len(plan)
    np.testing.assert_allclose(tcp_path.active_pose(plan[-1][0], p.offset), target, atol=1.e-12)
    assert np.max(np.abs(np.diff([q] + [x[1] for x in plan], axis=0))) <= .30 * p.dt + 1e-12
    assert len(plan) * p.dt >= 14 / 10
    # Replay every command numerically with ideal tracking. The live servo
    # never sends the joints interpolated between two planning samples.
    for hand, _ in plan:
        command = tcp_path.step_ik(p.chain, q, p.tip, hand, min(p.dt, tcp_path.IK_DT_S), m["joint_limits_rad"])
        assert np.max(abs(command - q)) <= m["free_joint_rad_s"] * p.dt
        q = command
