"""Fixed-orientation free-space moves on the existing, supervised station owner.

Only trusted local skills can supply a translation. They cannot send joint
angles, change speed override, open another SDK session or enable the drives.
The operator and independent owner still supervise every segment.
"""

from dataclasses import dataclass, replace

import numpy as np

from src.control import motion
from src.control.primitives import MotionStop
from src.calibration.rig import array, transform
from src.planning.workspace import tip_allowed, workspace_bounds


MAX_FREE_SPEED_MM_S = 20.0


def joint_first(motion):
    return motion.get("free_space_backend") == "joint_move"


class PathUnavailable(MotionStop):
    """A proposed path failed a geometric check, before the command was issued."""


@dataclass(frozen=True)
class Leg:
    start: np.ndarray
    end: np.ndarray
    pose: np.ndarray
    target: np.ndarray
    speed: float

    def expected(self, q):
        """Compare measured joints and Cartesian position to the same interpolant."""
        delta = self.end - self.start
        u = np.clip((q - self.start) @ delta / max(delta @ delta, 1e-16), 0, 1)
        if np.max(abs(q - (self.start + u * delta))) > 0.002:
            raise MotionStop("joint path tracking error")
        return self.pose[:3, 3] + u * (self.target[:3, 3] - self.pose[:3, 3])


def plan_line(
    chain,
    station,
    motion,
    start_q,
    start_pose,
    goal_mm,
    speed_mm_s,
    *,
    held_offset=None,
    tip_region=None,
    view=False,
    guard=lambda: None,
):
    """Plan every leg before dispatch. Shorten the internal chords when FK curves."""
    from src.common.safety import SafetyError
    from src.planning.inverse_kinematics import solve_ik

    if not (0 < speed_mm_s <= MAX_FREE_SPEED_MM_S and 0 < station.return_rate <= 0.10):
        raise MotionStop("invalid supervised speed")
    mount = transform(motion["flange_T_hand"])
    qlo, qhi = array(motion["joint_limits_rad"], (2, 6))
    lo, hi = workspace_bounds(motion)
    if view:
        lower, upper = workspace_bounds(motion, "view_workspace_mm")
        lo, hi = np.maximum(lo, lower), np.minimum(hi, upper)
    offset = None if held_offset is None else array(held_offset, (3,))
    first = transform(start_pose)
    goal = array(goal_mm, (3,)) * 0.001

    def limits(q):
        if not (np.all(q > qlo) and np.all(q < qhi)):
            raise PathUnavailable("joint path outside station limits")

    def check_pose(pose):
        xyz = pose[:3, 3] * 1000
        bounded = xyz[:lo.size]
        if not (np.isfinite(xyz).all() and np.all(lo <= bounded) and np.all(bounded <= hi)):
            raise PathUnavailable("joint path outside verified volume")
        if offset is not None and (
            view or not tip_allowed(motion, xyz + pose[:3, :3] @ offset, tip_region)
        ):
            raise PathUnavailable("held tip outside measured free volume")

    def segment(q, source, dest, level=0):
        guard()
        limits(q)
        check_pose(source)
        check_pose(dest)
        try:
            target_q = array(solve_ik(chain, mount, q.copy(), dest, limits), (6,))
        except (SafetyError, np.linalg.LinAlgError) as exc:
            raise PathUnavailable(f"joint path not reachable: {exc}") from exc
        dq = float(np.max(abs(target_q - q)))
        length = float(np.linalg.norm(dest[:3, 3] - source[:3, 3]) * 1000)
        needs_split = dq > min(0.21, station.return_max_distance or 0.21)
        previous = None
        max_scale = 0.0
        # Reuse the joint-route interpolation checks, including the estimated tip.
        for i, t in enumerate(np.linspace(0, 1, 65)):
            if not i % 16:
                guard()
            x = q + t * (target_q - q)
            limits(x)
            pose = chain.flange_pose(x) @ mount
            check_pose(pose)
            if np.linalg.svd(chain.flange_jacobian(x), compute_uv=False)[-1] < 0.10:
                raise PathUnavailable("singularity on joint path")
            expected = source[:3, 3] + t * (dest[:3, 3] - source[:3, 3])
            deviation = 1000 * np.linalg.norm(pose[:3, 3] - expected)
            expected_rotation = (1 - t) * source[:3, :3] + t * dest[:3, :3]
            if deviation > 0.30 or np.linalg.norm(pose[:3, :3] - expected_rotation) > 0.001:
                needs_split = True
            if previous is not None and dq > 1e-9:
                max_scale = max(max_scale, 64000 * np.linalg.norm(pose[:3, 3] - previous) / dq)
            previous = pose[:3, 3]
        if needs_split:
            if level >= 10 or length < 0.1:
                raise PathUnavailable("cannot bound the joint interpolation for this translation")
            middle = source.copy()
            middle[:3, :3] = dest[:3, :3]
            middle[:3, 3] = (source[:3, 3] + dest[:3, 3]) / 2
            left = segment(q, source, middle, level + 1)
            return left + segment(left[-1].end, middle, dest, level + 1)
        speed = min(0.20, speed_mm_s / (max(1, max_scale) * station.return_rate))
        return [Leg(q.copy(), target_q.copy(), source.copy(), dest.copy(), speed)]

    dest = first.copy()
    dest[:3, 3] = goal
    q = array(start_q, (6,))
    measured = transform(chain.flange_pose(q) @ mount)
    # A residual at the previous arrival cannot be eliminated by subdividing
    # the following translation. Keep the goal fixed and start at measured FK.
    if np.linalg.norm(measured[:3, 3] - first[:3, 3]) > 0.001 or np.trace(
        measured[:3, :3] @ first[:3, :3].T
    ) < 1 + 2 * np.cos(np.deg2rad(0.6)):
        raise MotionStop("joint start inconsistent with tracked hand")
    return segment(q, measured, dest)


@motion.actuator
def run_leg(port, leg, observe):
    """Use the same controller-planned joint_move, watchdog and arrival checks as homing."""
    from src.control.homing import return_home

    host = port.supervisor
    station = host.station
    guard = port.joint_guard
    events = {}
    distance = float(np.max(abs(leg.start - leg.end)))
    cfg = replace(
        station,
        calibration_tolerance=0.0003,
        return_max_distance=min(station.return_max_distance or 0.30, 0.30),
        return_speed=leg.speed,
        return_acceleration=0.10,
        return_timeout=min(
            station.return_timeout, max(15, 5 + 2 * distance / (station.return_rate * leg.speed))
        ),
    ).validate()

    def check(sample):
        guard()
        q = array(sample.q, (6,))
        if not events and np.max(abs(q - leg.start)) > 0.0005:
            raise MotionStop("start changed before joint dispatch")
        state = port.read(sample)
        state["target_m"] = leg.expected(q)
        observe(state)

    def emit(name, **data):
        if name == "return_command_accepted":
            port.commands += 1
            events["acknowledged"] = True
        elif name == "home_completed":
            events["arrival"] = data
        guard()

    guard()
    ref = dict(host.reference, jaka=leg.end.tolist())
    motion.require_motion()
    return_home(port.robot, cfg, ref, guard, emit, port.wait_joint, sample_check=check)
    guard()
    try:
        arrival = events["arrival"]
        reported = array(arrival["target"], (6,))
    except (KeyError, TypeError, ValueError) as exc:
        raise MotionStop("missing or invalid joint arrival receipt") from exc
    if not (arrival.get("skipped") or events.get("acknowledged")) or not np.array_equal(
        reported, leg.end
    ):
        raise MotionStop("joint command or arrival unconfirmed")
    # Do not adopt the requested pose until fresh feedback confirms it.
    sample = host.await_sample(port.now())
    guard()
    if np.max(abs(array(sample.q, (6,)) - leg.end)) > 0.0005:
        raise MotionStop("joint endpoint not reached")
    port.target = leg.target.copy()
    observe(port.read(sample))
    guard()
