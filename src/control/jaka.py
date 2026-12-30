"""Adapters for already commissioned, independently supervised GelloJaka devices.

This module never logs in, sets a robot mode or creates an SDK connection.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path

import cv2
import mujoco
import numpy as np
import yaml

from src.control import motion
from src.drivers.hand_adapter import raw_target
from src.planning.joint_motion import joint_first, plan_line, run_leg
from src.control.primitives import MAX_FEEDBACK_GAP_S, SLOW_PERIOD_S, MotionStop
from tools.contact.recording import base_wrench
from src.calibration.reference import fixed_reference, identity
from src.calibration.rig import View, array, transform


class PoseHistoryUnavailable(MotionStop):
    """No bracket for an interpolated pose in the current telemetry history."""


class GeminiBuffer:
    """Capture.record_sink for a dedicated Gemini stream. Keep inference off USB callbacks."""

    def __init__(self, meta, exposure_time, pose_at):
        self.meta = meta
        self.exposure_time = exposure_time
        self.pose_at = pose_at
        self.lock = threading.Lock()
        self.pair = None
        self.frame_ids = None
        self.last_gap_at = None
        self.gap_timeout_s = None

    def submit(self, frames, received):
        color = frames.get_color_frame()
        depth = frames.get_depth_frame()
        if color is not None and depth is not None:
            ids = tuple((f.get_index(), f.get_timestamp_us()) for f in (color, depth))
            with self.lock:
                # Reusing a frozen color or depth frame must not reset the RGB-D clock.
                if self.frame_ids is not None and any(a == b for a, b in zip(ids, self.frame_ids)):
                    return
                if (self.gap_timeout_s and self.pair is not None
                        and received - self.pair[2] >= self.gap_timeout_s):
                    # Preserve a completed outage even if it ended during a long action.
                    self.last_gap_at = received
                self.frame_ids = ids
                self.pair = (color, depth, received)

    def view(self):
        from src.drivers.camera.check_cameras import color_to_bgr

        with self.lock:
            pair = self.pair
        if pair is None:
            raise MotionStop("missing Gemini frame pair")
        color, depth, received = pair
        rgb_t, z_t = [self.exposure_time(f, received) for f in (color, depth)]
        pose_t, pose = self.pose_at(rgb_t)
        rgb = cv2.cvtColor(color_to_bgr(color), cv2.COLOR_BGR2RGB)
        raw = np.frombuffer(depth.get_data(), np.uint16).reshape(
            depth.get_height(), depth.get_width()
        )
        return View(
            self.meta, rgb, raw.copy(), depth.get_depth_scale(), rgb_t, z_t, pose_t, transform(pose)
        )


def wrench_profile(path):
    data = yaml.safe_load(Path(path).read_text())
    #if any(
    #    data.get(k) is not True
    #    for k in (
    #        "independent_validation_passed",
    #        "geometry_origin_verified",
    #        "active_feedback_ready",
    #    )
    #):
    #    raise ValueError("wrench calibration has not passed independent checks")
    if "flange_T_reference" not in data and "flange_from_sensor_used_for_rotation" in data:
        data["flange_T_reference"] = data["flange_from_sensor_used_for_rotation"]
    transform(data["flange_T_reference"])
    if not data.get("force_setup"):
        raise ValueError("missing force setup identity")
    for k, n in (
        ("bias_reported_si", 6),
        ("raw_unit_scale", 6),
        ("com_wrench_reference_m", 3),
        ("gravity_base_m_s2", 3),
    ):
        array(data[k], (n,))
    if not (0 < data["mass_kg"] < 10 and data["environment_sign"] in (-1, 1)):
        raise ValueError("invalid payload mass or wrench sign")
    if "force_gravity_gain_kg" in data:
        gain = array(data["force_gravity_gain_kg"], (3, 3))
        if np.linalg.norm(gain, 2) > 0.25 * data["mass_kg"]:
            raise ValueError("gravity gain too large to be a payload correction")
    return data


MAX_IK_DT_S = 0.024
JOINT_SPEED_RAD_S = 0.35


class JointStepTooLarge(MotionStop):
    """An oversized IK increment with an otherwise valid joint position."""

    def __init__(self, dq, limit_rad):
        self.axis = int(np.argmax(abs(dq)))
        self.delta_rad = float(abs(dq[self.axis]))
        self.limit_rad = float(limit_rad)
        super().__init__(
            f"JAKA J{self.axis + 1} joint step {np.rad2deg(self.delta_rad):.6f} deg "
            f"exceeds {np.rad2deg(self.limit_rad):.6f} deg"
        )


def servo_goal(target, delta_mm, rotvec_deg):
    """Compose the exact Cartesian target used by both preview and exchange."""
    goal = target.copy()
    goal[:3, 3] += array(delta_mm, (3,)) / 1000
    goal[:3, :3] = cv2.Rodrigues(np.deg2rad(array(rotvec_deg, (3,))))[0] @ goal[:3, :3]
    return goal


def checked_jacobian(chain, q, flange_T_tip):
    J = array(chain.sensor_jacobian(q, flange_T_tip), (6, 6))
    if np.linalg.cond(J) > 150:
        raise MotionStop("poorly conditioned JAKA Jacobian")
    return J


def step_ik(chain, q, flange_T_tip, desired, dt, joint_limits):
    """Damped differential IK in base axes, over one already paced servo interval."""
    pose = chain.flange_pose(q) @ flange_T_tip
    twist = np.r_[
        desired[:3, 3] - pose[:3, 3], cv2.Rodrigues(desired[:3, :3] @ pose[:3, :3].T)[0].ravel()
    ]
    J = checked_jacobian(chain, q, flange_T_tip)
    dq = J.T @ np.linalg.solve(J @ J.T + 1e-6 * np.eye(6), twist)
    goal = q + dq
    low, high = array(joint_limits, (2, 6))
    # Position violations take precedence, even for an oversized step.
    inside = (low < goal) & (goal < high)
    if not np.all(inside):
        raise MotionStop(f"JAKA J{np.flatnonzero(~inside)[0] + 1} joint position limit")
    if np.max(abs(dq)) > JOINT_SPEED_RAD_S * dt:
        raise JointStepTooLarge(dq, JOINT_SPEED_RAD_S * dt)
    return goal


def hand_is_open(hand, opened):
    # With gGTO cleared the HAND-E object bits are undefined. While a go-to
    # request is active require completion of this particular opening request.
    return bool(
        hand["gACT"] == 1
        and hand["gSTA"] == 3
        and hand["gFLT"] == 0
        and abs(hand["position_raw"] - opened) <= 3
        and (
            hand["gGTO"] == 0
            or (
                hand["gGTO"] == 1 and hand["gOBJ"] == 3 and hand["requested_position_raw"] == opened
            )
        )
    )


class JakaPort:
    """Port over JakaRobot, SerialChain, asynchronously sampled gripper and host interlocks."""

    now = staticmethod(time.monotonic)
    joint_active = False

    def __init__(self, cfg, *, robot, hand, chain, buffers, supervisor):
        from src.calibration.reflection import WrenchModel

        self.robot, self.hand, self.chain = robot, hand, chain
        self.buffers, self.supervisor = buffers, supervisor
        self.m = cfg["motion"]
        self.dt = self.m.get("period_s")
        self.joint_active = False
        self.adaptive = self.m.get("grasp_mode") == "estimate"
        self.home = None
        # Use the same saved-pose tolerance as the verified station. The
        # reference window still independently requires a stationary arm.
        self.start_tolerance_rad = getattr(
            getattr(supervisor, "station", None), "calibration_tolerance", 0.002
        )
        self.tip = transform(self.m["flange_T_hand" if self.adaptive else "flange_T_tip"])
        self.target = None
        self.active = False
        self.commands = 0
        self.late_packets = 0
        self.stopped = False
        self.command_guard = lambda: None
        if self.m.get("raw_sensor") and not self.m["wrench_profile"]:
            # Diagnostic status only. Never fall back to another tool's load.
            self.fit = self.m["raw_sensor"]
            self.sensor = transform(self.fit["flange_T_reference"])
            self.wrench = None
            return
        self.fit = fit = wrench_profile(self.m["wrench_profile"])
        self.sensor = transform(fit["flange_T_reference"])
        self.wrench = WrenchModel(
            flange_from_sensor=self.sensor,
            channel="raw",
            unit_scale=fit["raw_unit_scale"],
            environment_sign=fit["environment_sign"],
            bias=fit["bias_reported_si"],
            payload_mass_kg=fit["mass_kg"],
            payload_com_sensor_m=fit["com_wrench_reference_m"],
            gravity_base_m_s2=fit["gravity_base_m_s2"],
            force_gravity_gain_kg=fit.get("force_gravity_gain_kg"),
        )

    def views(self):
        if hasattr(self.buffers, "synchronized_views"):
            return self.buffers.synchronized_views(self.command_guard)
        return {name: b.view() for name, b in self.buffers.items()}

    def _check(self):
        if self.stopped or self.supervisor.ready() is not True:
            raise MotionStop("station not under independent supervision")

    @property
    def max_sample_age(self):
        if joint_first(self.m) and not (self.active and not self.joint_active):
            return self.supervisor.station.input_timeout
        return 2 * self.dt

    def capture_home(self):
        """Read distinct packets in supervised standstill, without servo commands."""
        if self.active or self.home is not None or not self.adaptive:
            raise MotionStop("home reference cannot be overwritten")

        def rows():
            deadline = self.now() + 2.0
            while self.now() < deadline:
                self._check()
                sample = self.robot.sample()
                sample.require_ready()
                if not 0 <= self.now() - sample.timestamp <= self.max_sample_age:
                    raise MotionStop("stale JAKA packet at home")
                yield {
                    "actual": sample.q,
                    "observation": sample.observation,
                    "state_sample_time": sample.timestamp,
                    "gripper": self.hand.snapshot(),
                }
                period = (
                    self.supervisor.station.observation_period if joint_first(self.m) else self.dt
                )
                time.sleep(period * 0.5)

        self.home = fixed_reference(
            rows(),
            self.m["overview_q_rad"],
            open_raw=self.m["hand_raw"][0],
            home_tolerance_rad=self.start_tolerance_rad,
        )
        return self.home.mean.copy()

    def compensated(self, sample):
        if self.wrench is None:
            raise MotionStop("missing installed tool payload_fit")
        force = sample.observation["force"]
        if (
            not force
            or force["setup"] != self.fit["force_setup"]
            or not np.any(array(force["raw"], (6,)))
        ):
            raise MotionStop("force configuration changed or invalid sensor signal")
        flange = transform(self.chain.flange_pose(array(sample.q, (6,))))
        pose = flange @ self.sensor
        corrected = self.wrench.correct(force, pose)[0]
        return base_wrench(corrected, pose, (flange @ self.tip)[:3, 3])

    def read(self, sample=None):
        self._check()
        if sample is None:
            sample = self.robot.sample()
        sample.require_ready()
        hand = self.hand.snapshot()
        if (
            not hand
            or not 0 <= self.now() - hand["status_time"] <= 0.1
            or hand["gACT"] != 1
            or hand["gSTA"] != 3
            or hand["gFLT"] != 0
        ):
            raise MotionStop("HAND-E status unavailable or unhealthy")
        self.q = array(sample.q, (6,))
        self.stamp = sample.timestamp
        flange = transform(self.chain.flange_pose(self.q))
        tcp = flange @ self.tip
        if self.target is None:
            self.target = tcp.copy()
        quat = np.empty(4)
        mujoco.mju_mat2Quat(quat, tcp[:3, :3].flatten())
        force = sample.observation["force"]
        wrench = self.compensated(sample)
        if self.adaptive and (self.home is None or identity(force["setup"]) != self.home.setup_id):
            raise MotionStop("missing home reference or changed signal")
        opened, closed = self.m["hand_raw"]
        raw = hand["position_raw"]
        holding = bool(
            hand["gGTO"] == 1
            and hand["gOBJ"] == 2
            and hand["requested_position_raw"] == closed
            and opened < raw < closed
        )
        return {
            "time_s": self.stamp,
            "tcp_pos_m": tcp[:3, 3].copy(),
            "target_m": self.target[:3, 3].copy(),
            "qpos_rad": self.q.copy(),
            "tcp_quat_wxyz": quat,
            "supervised": True,
            "limited": bool(
                np.trace(self.target[:3, :3] @ tcp[:3, :3].T) < 1 + 2 * np.cos(np.deg2rad(0.6))
            ),
            "wrench_world": wrench,
            "wrench_reference": "jaw_center" if self.adaptive else "peg_tip",
            **(
                {
                    "tcp_reference": "jaw_center",
                    "target_rotation": self.target[:3, :3].copy(),
                    "contact_delta_home_native": array(force["contact"], (6,)) - self.home.mean,
                }
                if self.adaptive
                else {}
            ),
            "open": hand_is_open(hand, opened),
            "holding": holding,
            "position_raw": raw,
            "requested_position_raw": hand["requested_position_raw"],
            "gripper_object_status": hand["gOBJ"] if hand["gGTO"] else None,
            "hand_stamp": hand["status_time"],
        }

    @motion.actuator
    def begin_joint(self):
        self._check()
        self.command_guard()
        if self.active or not joint_first(self.m) or not self.adaptive:
            raise MotionStop("invalid joint route")
        self.supervisor.begin_joint()
        self.joint_active = self.active = True

    def joint_guard(self):
        motion.require_motion()
        self._check()
        self.command_guard()
        if not self.active or not self.joint_active:
            raise MotionStop("joint command outside supervised action")
        self.supervisor.joint_progress()

    def wait_joint(self, seconds):
        end = self.now() + seconds
        while self.now() < end:
            self.joint_guard()
            time.sleep(max(0, min(0.01, end - self.now())))

    def joint_sample(self):
        self.joint_guard()
        sample = self.supervisor.await_sample(self.stamp)
        self.joint_guard()
        return self.read(sample)

    def preview_joint(self, route, *, offset=None, tip_region=None, view=False):
        """Check the whole proposed route before the first hand or arm command."""
        if self.active or not joint_first(self.m):
            raise MotionStop("joint proposal requires a stationary handoff")

        def guard():
            self.command_guard()
            self._check()

        guard()
        q, source = self.q.copy(), self.target.copy()
        for point, speed in route:
            legs = plan_line(
                self.chain,
                self.supervisor.station,
                self.m,
                q,
                source,
                point,
                speed,
                held_offset=offset,
                tip_region=tip_region,
                view=view,
                guard=guard,
            )
            q, source = legs[-1].end, legs[-1].target
        guard()

    @motion.actuator
    def joint_line(self, delta, speed, observe, *, offset=None, tip_region=None, view=False):
        self.joint_guard()
        destination = self.target[:3, 3] * 1000 + array(delta, (3,))
        legs = plan_line(
            self.chain,
            self.supervisor.station,
            self.m,
            self.q.copy(),
            self.target.copy(),
            destination,
            speed,
            held_offset=offset,
            tip_region=tip_region,
            view=view,
            guard=self.joint_guard,
        )
        for leg in legs:
            run_leg(self, leg, observe)

    @motion.actuator
    def joint_hand(self, action):
        self.joint_guard()
        self.hand.request_raw(raw_target(action, self.m))

    @motion.actuator
    def begin(self):
        self._check()
        self.command_guard()
        if self.active or self.dt is None:
            raise MotionStop("contact servo unavailable or motion still active")
        self.supervisor.begin(self.dt)
        self.active = True

    def solve_servo_step(self, goal):
        """Check the next command from the current observation without any I/O."""
        return step_ik(
            self.chain, self.q, self.tip, goal, min(self.dt, MAX_IK_DT_S), self.m["joint_limits_rad"]
        )

    def _fresh_packet(self):
        """Never command from an old packet. Wait for a newer one, up to the hard gap.

        A receive or scheduling hiccup skips a slot. The increment stays one period
        long and pace() rebases, so nothing catches up afterwards. True means the
        joint state changed and the IK must be solved again.
        """
        def age():
            value = self.now() - self.stamp
            if not 0 <= value <= MAX_FEEDBACK_GAP_S:
                raise MotionStop(f"no fresh JAKA packet for the servo cycle (age {value*1000:.1f} ms)")
            return value

        waited = False
        while age() > 2 * self.dt:
            self.supervisor.wait_next(self.stamp, 0., limit=self.stamp + MAX_FEEDBACK_GAP_S)
            self.read()
            waited = True
        self.late_packets += waited
        return waited

    @motion.actuator
    def exchange(self, delta_mm, rotvec_deg, gap_mm):
        self._check()
        if not self.active or self.joint_active:
            raise MotionStop("not in a supervised servo cycle")
        self._fresh_packet()
        goal = servo_goal(self.target, delta_mm, rotvec_deg)
        # JAKA interpolates in whole 8 ms ticks.
        steps = {0.008: 1, 0.016: 2, 0.024: 3, SLOW_PERIOD_S: 6}.get(self.dt)
        if steps is None:
            raise MotionStop("unsupported JAKA command period")
        q = self.solve_servo_step(goal)
        if gap_mm is not None:
            endpoint = raw_target(gap_mm, self.m)
            self.command_guard()
            self.hand.request_raw(endpoint)
        fast = self.m.get("primary_10004") is True
        if fast:
            self.supervisor.pace()
            if self._fresh_packet():
                q = self.solve_servo_step(goal)
        self._check()
        self.command_guard()
        motion.require_motion()
        if fast:
            issued = self.now()
        self.robot.send(q, steps=steps)
        self.commands += 1
        self.target = goal
        if fast:
            self.supervisor.sent(issued, self.stamp)
            # A new published sample is required. Computation and receive time
            # already count toward the next deadline, so never sleep another 8 ms.
            self.supervisor.wait_next(issued, 0.)
        else:
            after = self.now() if self.dt == SLOW_PERIOD_S else self.stamp
            self.supervisor.wait_next(after, self.dt)
        return self.read()

    @motion.actuator
    def hold(self):
        if self.joint_active:
            self.supervisor.end_joint()
            self.joint_active = False
        else:
            self.supervisor.hold()
        self.active = False

    def stop(self):
        self.stopped = True
        self.active = False
        self.joint_active = False
        self.supervisor.stop()

    def verify_stopped(self):
        if not self.stopped:
            raise MotionStop("missing station stop")
        # Require a new packet after the owner acknowledged stop, then check in-position.
        stopped = self.now()
        while self.now() - stopped < 0.5:
            sample = self.robot.sample()
            if stopped < sample.timestamp <= self.now() and not sample.enabled:
                self.robot.verify_stopped()
                return
            time.sleep(0.005)
        raise MotionStop("no fresh confirmation of drive disable")
