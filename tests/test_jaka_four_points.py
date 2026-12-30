"""Real FK/IK and the structured entrypoint. No devices, provider requests or live images."""

import json
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
from test_jaka import packet_data
from test_jaka_structured import isolate as isolate, station as station

from src.control.primitives import MotionStop
from src.planning import tcp_path
from src.calibration.calibration import load_calibration
from src.control.controller import MotionDisabled, packet
from src.safety.motion_events import MotionWatch
from src.safety.table_guard import guard_pose

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def motion(station):
    b = station
    b.explicit_review = True  # Allow the fake port's require_motion() spy to be called.
    b.start = b.p.tcp().copy()
    points = b.start[:3, 3] * 1000 + [[0, 0, 2], [2, 0, 2], [2, 2, 0]]
    b.points = dict(zip(("via_1", "via_2", "target"), points.tolist()))
    b.data = packet_data(b.p.fit)
    b.p.robot.sample = lambda: packet(b.data, time.monotonic())
    b.move = lambda: json.loads(b.submit("run_plan", action=dict(skill="move_path", **b.points)))
    return b


def test_structured_plan_runs_once_from_live_tcp(motion):
    b = motion
    b.virtual_dispatch = True

    def follow(plan, lifting, watch):
        assert not lifting
        assert isinstance(watch, MotionWatch)
        b.data["joint_actual_position"] = np.rad2deg(plan[-1][1]).tolist()
        b.p.commands += len(plan)

    b.p.follow.side_effect = follow
    # Actual feedback can differ from the preceding observation.
    b.data["joint_actual_position"][0] += 0.1
    q0 = np.deg2rad(b.data["joint_actual_position"])
    start = tcp_path.active_pose(b.p.chain.flange_pose(q0) @ b.p.tip, None)
    captures = b.s.cameras.capture.call_count
    with patch("src.planning.joint_motion.plan_line", side_effect=AssertionError("unexecuted joint route")), \
         patch.object(tcp_path, "step_ik", wraps=tcp_path.step_ik) as ik:
        result = b.move()
    assert result["event"] == "observation_ready", result["last_result"]
    assert result["last_result"]["data"]["execution"]["trajectory_completed"]
    b.ep.stop.choose_action.assert_not_called()
    b.p.follow.assert_called_once()
    assert b.s.cameras.capture.call_count == captures + 1
    plan = b.p.follow.call_args.args[0]
    assert 3 <= ik.call_count < len(plan)
    np.testing.assert_allclose(ik.call_args_list[0].args[1], q0)
    for point in b.points.values():
        assert any(np.allclose(call.args[3][:3, 3] * 1000, point) for call in ik.call_args_list)
    for call in ik.call_args_list[1:]:
        assert any(np.allclose(call.args[1], previous_q) for _, previous_q in plan)
    poses = [start] + [tcp_path.active_pose(hand, None) for hand, _ in plan]
    xyz = np.array([p[:3, 3] for p in poses]) * 1000
    corners = [np.linalg.norm(xyz - point, axis=1).argmin() for point in b.points.values()]
    assert 0 < corners[0] < corners[1] < corners[2] == len(plan)
    np.testing.assert_allclose(xyz[corners], list(b.points.values()))
    assert np.linalg.norm(np.diff(xyz, axis=0), axis=1).max() <= b.p.m["speed_mm_s"] * b.p.dt + 1e-8
    for pose in poses:
        np.testing.assert_allclose(pose[:3, :3], start[:3, :3], atol=1e-10)
    assert b.h.motion_watch is None


def test_unreachable_final_leg_sends_no_prefix(motion):
    b = motion
    solve = tcp_path.step_ik

    def solve_except_target(chain, q, tip, hand, dt, limits):
        if np.allclose(hand[:3, 3] * 1000, b.points["target"]):
            raise ValueError("last leg unreachable")
        return solve(chain, q, tip, hand, dt, limits)

    with patch.object(tcp_path, "step_ik", side_effect=solve_except_target):
        result = b.move()
    assert "last leg unreachable" in str(result["last_result"])
    assert result["last_result"]["status"] == "blocked"
    b.p.follow.assert_not_called()


def test_held_lift_needs_no_tip_fit(motion):
    b = motion
    b.virtual_dispatch = True
    read = b.p.read
    b.p.read = lambda: dict(read(), holding=True)
    assert b.p.offset is None
    for i, name in enumerate(b.points, 1):
        b.points[name] = (b.start[:3, 3] * 1000 + [0, 0, i]).tolist()
    b.move()
    assert b.p.follow.call_args.args[1]


def test_partial_send_is_not_reported_as_unstarted(motion):
    b = motion
    b.virtual_dispatch = True

    def interrupted(plan, lifting, watch):
        b.p.commands += 1
        raise MotionDisabled("interrupted")

    b.p.follow.side_effect = interrupted
    result = b.move()
    assert result["last_result"]["status"] == "interrupted"
    assert b.ep.objective.started
    assert b.ep.objective.completed is None
    assert b.h.motion_watch is None


def test_shared_step_budget(motion):
    b = motion
    tick = b.p.dt * b.p.m["speed_mm_s"]
    b.p.step_limit = 1 + 2 * int(np.ceil(2 / tick))
    assert "insufficient steps" in str(b.move()["last_result"])
    b.p.follow.assert_not_called()


@pytest.fixture(scope="module")
def peg_calibration():
    return load_calibration(ROOT / "config/jaka.peg.local.json")


def test_recorded_peg_starts_and_installed_mounts(peg_calibration):
    cal = peg_calibration
    m = cal.cfg["motion"]
    assert m["workspace_axes"] == "xyz"
    tip = np.asarray(m["flange_T_hand"])
    folder = ROOT / "tests/data/shadow"
    pairs = []
    with (folder / "events.jsonl").open() as stream:
        for row in map(json.loads, stream):
            if row["kind"] != "camera_alignment":
                continue
            pairs.append(row["frame"])
            q = np.array(row["observation_q_rad"])
            flange = cal.chain.flange_pose(q)
            hand = flange @ tip
            anchors = dict(zip(m["tool_anchor_names"], hand[:3, 3] * 1000 + m["tool_anchors_mm"] @ hand[:3, :3].T))
            np.testing.assert_allclose(anchors["flange"], flange[:3, 3] * 1000)
            np.testing.assert_allclose(anchors["wrist"], (flange @ cal.eyes["wrist"].pose)[:3, 3] * 1000)
            guard_pose(m, hand, None, None)
            port = SimpleNamespace(q=q, m=m, tip=tip, chain=cal.chain, region=None, offset=None,
                                   step=0, step_limit=cal.cfg["step_limit"], dt=m["period_s"], guard=lambda: None)
            start = tcp_path.active_pose(hand, None)
            targets = [start.copy() for _ in range(3)]
            for i, pose in enumerate(targets, 1):
                pose[:3, 3] += np.array([-.012, .006, 0]) * i
            plan, _ = tcp_path.path(port, start, targets[-1], via=targets[:-1])
            np.testing.assert_allclose(plan[-1][0][:3, 3], targets[-1][:3, 3])
    assert set(pairs) == {"previous", "current"}


@pytest.mark.parametrize("xyz, offending", [
    ([0., .4, -.05], "jaw"),
    ([0., .4, 1.2], "flange"),
    ([.55, .4, .1], "wrist"),
    ([0., .68, .1], "finger_minus"),
])
def test_peg_workspace_checks_individual_anchors(peg_calibration, xyz, offending):
    hand = np.diag([1., -1., -1., 1.])
    hand[:3, 3] = xyz
    with pytest.raises(MotionStop, match=offending):
        guard_pose(peg_calibration.cfg["motion"], hand, None, None)


def test_inserted_tip_can_start_below_jaw_workspace_and_withdraw(peg_calibration):
    from src.safety.table_guard import region_for

    motion = peg_calibration.cfg["motion"]
    hand = np.diag([1., -1., -1., 1.])
    hand[:3, 3] = [0., 0.4, -0.020]
    tip = [0., 0., 40.]
    hole = dict(center_mm=[0., 400., -45.], radius_mm=6.)
    region = region_for(hole, dict(support_z_mm=-65.), 1.)
    guard_pose(motion, hand, tip, region, contact=True)
    guard_pose(motion, hand, tip, None, lifting=True)
    with pytest.raises(MotionStop):
        guard_pose(dict(motion, workspace_reference="jaw_and_tip"), hand, tip, None, lifting=True)
    with pytest.raises(MotionStop):
        guard_pose(motion, hand, [700., 0., 40.], None)
