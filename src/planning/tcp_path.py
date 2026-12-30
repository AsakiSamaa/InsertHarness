"""Build the Cartesian servo sequence from the measured TCP and requested waypoints."""
import math

import numpy as np
from src.control.jaka import JOINT_SPEED_RAD_S, JointStepTooLarge, checked_jacobian, step_ik
from src.control.jaka import MAX_IK_DT_S as IK_DT_S
from src.calibration.rig import transform
from scipy.spatial.transform import Rotation

from src.safety.table_guard import guard_pose

# RUA +X points out of the jaws, +Y is the closing axis. The station uses +Z, +Y.
HAND_R_RUA = np.array([[0., 0., -1.], [0., 1., 0.], [1., 0., 0.]])

# Reserve two nominal increments for lag. Execution still checks each
# measured IK step against the full, unchanged station limit.
JOINT_STEP_RAD = JOINT_SPEED_RAD_S * IK_DT_S
PLANNING_STEP_RAD = JOINT_STEP_RAD / 3
MAX_SPLIT_DEPTH = 8


def active_pose(hand, offset):
    tcp = hand.copy()
    if offset is not None:
        tcp[:3, 3] += hand[:3, :3] @ offset / 1000
    tcp[:3, :3] = hand[:3, :3] @ HAND_R_RUA
    return tcp


def jaw_pose(tcp, offset):
    hand = tcp.copy()
    hand[:3, :3] = tcp[:3, :3] @ HAND_R_RUA.T
    if offset is not None:
        hand[:3, 3] -= hand[:3, :3] @ offset / 1000
    return hand


def rising_vertical(xyz_m):
    """The station's existing lift mode is for an upward, axial translation only."""
    delta = np.diff(xyz_m, axis=0)
    return np.all(np.linalg.norm(delta[:, :2], axis=1) < 1e-8) and np.all(delta[:, 2] > 0)


def _free_path(motion, action):
    """Only the insertion station's path and rotation primitives get full trajectories."""
    if action not in ("goto", "arc", "rotate", "move_path"):
        raise ValueError("unknown Cartesian action")
    return motion.get("motion_profile") == "insertion" and action in ("move_path", "rotate")


def path(port, start, end, speed=None, *, center=None, home=False, via=(), action="goto"):
    """Build one complete command sequence. Carry planned joints and budget across corners."""
    poses = [transform(t) for t in (start, *via, end)]
    plan = []
    q = port.q.copy()
    # follow() uses one mode throughout. A mixed path is never a vertical lift.
    lifting = rising_vertical([t[:3, 3] for t in poses]) and all(
        Rotation.from_matrix(b[:3, :3] @ a[:3, :3].T).magnitude() < 1e-8
        for a, b in zip(poses, poses[1:])
    )
    guard_pose(port.m, jaw_pose(poses[0], port.offset), port.offset, port.region, lifting=lifting)
    for a, b in zip(poses, poses[1:]):
        q = _leg(port, a, b, speed, center, home, plan, q, lifting, action)
    return plan, lifting


def interpolation(port, start, end, speed=None, center=None, *, action="goto", home=False):
    """Shared Cartesian timing and SO(3) interpolation, before device-specific IK."""
    m = port.m
    rv = Rotation.from_matrix(end[:3, :3] @ start[:3, :3].T).as_rotvec()
    angle = np.linalg.norm(rv)
    delta = end[:3, 3] - start[:3, 3]
    distance = np.linalg.norm(delta)
    if center is not None and angle:
        distance = np.linalg.norm(np.cross(rv, start[:3, 3] - center))
    if not _free_path(m, action) and not home and (distance * 1000 > m["max_step_mm"] + 1e-8 or
                     np.rad2deg(angle) > m["max_turn_deg"] + 1e-8):
        raise ValueError("move exceeds the JAKA single-step translation or rotation limit")
    if speed is not None and not 0 < speed <= .30:
        raise ValueError("speed must be positive m/s, at most 0.30")
    limit = m["speed_mm_s"] / 1000
    speed = limit if speed is None else min(speed, limit)
    offset = port.offset
    radius = 0 if offset is None else np.linalg.norm(offset) / 1000
    # Respect the installed per-packet rotation bound even at the 50 ms period.
    # Leave room for roundoff when SO(3) interpolation is converted back to
    # per-tick rotation vectors at the sender's strict 0.3 degree boundary.
    turn_per_tick = min(.3 - 1e-10, m["rotation_speed_deg_s"] * port.dt)
    n = max(1, math.ceil((distance + radius * angle) / (speed * port.dt)),
            math.ceil(angle / np.deg2rad(turn_per_tick)))

    def desired(fraction):
        turn = Rotation.from_rotvec(rv * fraction).as_matrix()
        tcp = start.copy()
        tcp[:3, :3] = turn @ start[:3, :3]
        tcp[:3, 3] = (start[:3, 3] + delta * fraction if center is None
                      else center + turn @ (start[:3, 3] - center))
        hand = jaw_pose(tcp, offset)
        return hand

    return n, desired


def _leg(port, start, end, speed, center, home, plan, q, lifting, action):
    m, offset = port.m, port.offset
    n, interpolate = interpolation(port, start, end, speed, center, action=action, home=home)
    budget = port.step_limit - port.step - 1
    free_path = _free_path(m, action)
    if free_path:
        planning_step = min(JOINT_STEP_RAD, m.get("free_joint_rad_s", .30) * port.dt)
    else:
        planning_step = min(PLANNING_STEP_RAD, JOINT_SPEED_RAD_S * port.dt / 3)
    if len(plan) + n > budget:
        raise ValueError("insufficient steps for the path")
    low, high = m["joint_limits_rad"]
    if not np.all((low < q) & (q < high)):
        raise ValueError("measured JAKA joint outside position limits")

    def desired(fraction):
        hand = interpolate(fraction)
        guard_pose(m, hand, offset, port.region, lifting=lifting)
        return hand

    def segment(q, left, right, ticks=1, depth=0):
        # Split in the original path parameter so arcs keep their centre
        # and a held tip keeps its calibrated offset at every new point.
        if len(plan) + ticks > budget:
            raise ValueError("insufficient steps for the subdivided path")
        if depth or len(plan) % 16 == 0:
            port.guard()
        hand = desired(right)
        try:
            # This estimate spans multiple ticks. Accumulate the existing
            # single-tick budget once per tick, then check each interpolant.
            next_q = step_ik(port.chain, q, port.tip, hand, ticks * min(port.dt, IK_DT_S),
                             m["joint_limits_rad"])
        except JointStepTooLarge:
            next_q = None
        if next_q is None or np.max(abs(next_q - q)) > ticks * planning_step:
            if ticks > 1:
                first = ticks // 2
                mid = left + (right - left) * first / ticks
                mid_q = segment(q, left, mid, first)
                return segment(mid_q, mid, right, ticks - first)
            if depth >= MAX_SPLIT_DEPTH:
                raise ValueError("cannot bound JAKA joint increments by subdivision")
            mid = (left + right) / 2
            mid_q = segment(q, left, mid, depth=depth + 1)
            return segment(mid_q, mid, right, depth=depth + 1)
        # Interpolated joints are planning estimates only. The sender solves
        # and checks the exact command against fresh measurements every tick.
        for k in range(1, ticks):
            sample = desired(left + (right - left) * k / ticks)
            estimate = q + (next_q - q) * (k / ticks)
            guard_pose(m, port.chain.flange_pose(estimate) @ port.tip, offset, port.region, lifting=lifting)
            plan.append((sample, estimate))
        guard_pose(m, port.chain.flange_pose(next_q) @ port.tip, offset, port.region, lifting=lifting)
        plan.append((hand, next_q))
        return next_q

    # Group up to three servo points. Always include the exact corner.
    # Subdivide locally where the joint step needs it.
    stride = 3 if free_path else 1
    for i in range(0, n, stride):
        ticks = min(stride, n - i)
        q = segment(q, i / n, (i + ticks) / n, ticks)
    # Each solve checks its starting Jacobian. Also cover the terminal pose.
    checked_jacobian(port.chain, q, port.tip)
    return q


def waypoints(tcp, via_1, via_2, target):
    """Decode the same absolute three goals for every backend. P0 is measured."""
    from harness.core.pose import rotation_of

    tcp = tcp.copy()
    poses = []
    for point in (via_1, via_2, target):
        if isinstance(point, dict):
            roll, pitch, yaw = point["rpy_deg"]
            tcp[:3, :3] = rotation_of(pitch, yaw, roll)
            point = point["xyz_mm"]
        # A position-only waypoint inherits the preceding orientation.
        tcp[:3, 3] = np.asarray(point, dtype=float) / 1000
        poses.append(tcp.copy())
    return poses
