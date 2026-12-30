"""JAKA hardware boundary. Read-only owns a receive socket and a status-only gripper reader."""
from __future__ import annotations

import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager, nullcontext
from types import SimpleNamespace

import numpy as np
from src.control import motion
from src.drivers.hand_adapter import HandAction, raw_target
from src.control.jaka import JakaPort, JointStepTooLarge, PoseHistoryUnavailable, hand_is_open, servo_goal
from src.control.primitives import MAX_FEEDBACK_GAP_S, MotionStop
from src.calibration.reference import reading
from src.calibration.rig import array, transform
from src.drivers.station_io import HOLD_FEEDBACK_MAX_AGE_S
from scipy.spatial.transform import Rotation
from src.control.homing import leave_following
from src.safety.stop import runtime_path
from src.drivers.dm_tac_g import holding as dm_holding
from src.drivers.dm_tac_g import opening as dm_opening
from src.drivers.dm_tac_g import settled as dm_settled
from src.drivers.hardware import require_route
from src.drivers.native_sdk import joints_from_status, observation_from_status

from src.safety.motion_events import PAUSE_LEG
from src.safety.peg_readiness import peg_model_loaded
from src.safety.table_guard import guard_pose, guard_wrench
from src.planning.tcp_path import active_pose

# Status rechecks only. Never send another setpoint or extend a command
# deadline while waiting. StationIO's serial worker polls every 10 ms.
FEEDBACK_MISSES = 5
FEEDBACK_POLL_S = .010
HAND_MAX_AGE_S = HOLD_FEEDBACK_MAX_AGE_S
# Descriptive trend only. The independent close/hold checks and alarms stay immediate.
GRIP_REPORT_SAMPLES = 5
GRIP_REPORT_TOLERANCE_PERMILLE = 2


class MotionDisabled(RuntimeError):
    pass


def _check_feedback_age(port, misses, source, stamp, now, limit, *, hand=None, not_before=None):
    """Count consecutive missing, expired or not yet published observations."""
    age = None if stamp is None else now - stamp
    if age is not None and (not np.isfinite(age) or age < 0):
        raise MotionStop(f"invalid {source} feedback timestamp")
    stale = age is None or age > limit or (not_before is not None and stamp < not_before)
    if not stale and source not in misses:
        return
    count = misses.get(source, 0) + int(stale)
    age_ms = None if age is None else round(age * 1000, 2)
    port.rec.event(dict(kind="feedback_stale" if stale else "feedback_recovered",
                        turn=port.turn, cell=port.cell, step=port.step, source=source,
                        age_ms=age_ms, limit_ms=limit * 1000, misses=count, hand=hand,
                        sample_time=stamp, required_sample_time=not_before))
    if not stale:
        del misses[source]
    elif count >= FEEDBACK_MISSES and (age is None or age > MAX_FEEDBACK_GAP_S or age <= limit):
        raise MotionStop(f"stale {source} feedback ({count} consecutive checks, age_ms={age_ms})")
    else:
        misses[source] = count


def packet(data, stamp):
    return SimpleNamespace(q=joints_from_status(data), timestamp=stamp,
                           observation=observation_from_status(data, stamp))


class PassiveRobot:
    def __init__(self, receiver):
        self.receiver = receiver

    def sample(self):
        data, stamp, _ = self.receiver.read()
        return packet(data, stamp)


class PassiveHand:
    def __init__(self, reader):
        self.reader = reader
        self.expected_hold = None

    def verify_hold(self, first, closed):
        self.reader.verify_hold(first, closed)
        self.expected_hold = closed, first["opening_permille"]

    def snapshot(self):
        # The first idle-link frame may still contain HAND-E's timeout code.
        for _ in range(10):
            state = dict(self.reader.read(), status_time=time.monotonic())
            if state["gFLT"] != 9:
                break
            time.sleep(.05)
        if self.expected_hold is not None:
            closed, initial = self.expected_hold
            if not dm_holding(state, closed) or abs(state["opening_permille"] - initial) > 1:
                raise MotionStop(f"DM-Tac G grasp changed during read-only check: {state}")
        return state


def _open_hand(stack, calibration, path, rec, stop, require_held):
    """Only a drop on the very first read can enter the passive retry prompt."""
    from src.drivers.station_io import StationIO

    dm = calibration.hand.driver == "dm_tac_g"
    if require_held and not dm:
        raise MotionDisabled("--require-held requires DM-Tac G")

    def guard():
        if stop:
            stop.check()
        if (path / "STOP").exists():
            raise MotionDisabled("station STOP is latched")

    rechecks = 0
    while True:
        guard()
        hand = StationIO(calibration.station, path, calibration.cfg["motion"]["hand_raw"],
                         wait_for_clearance=True, allow_held_start=dm)
        try:
            opened = stack.enter_context(hand)
        except MotionStop as exc:
            if not dm or hand.link.initial_grasp.value != 3 or not stop or not stop.interactive:
                raise
            reason = str(exc)
            require_held = True
        else:
            if not require_held or hand.link.initial_grasp.value == 2:
                return opened
            raise MotionDisabled(f"当前 dm_grasp={hand.link.initial_grasp.value}，带件任务需要 dm_grasp=2。"
                                 "已阻止空爪接续。若已取下工件，请结束带件任务，核实空载状态后重新开始。")

        # StationIO has closed both workers. No SDK login, no command or homing,
        # and no automatic retry. A retry cannot fall back to empty-jaw startup.
        feedback = hand.link.snapshot()
        if not isinstance(feedback, dict) or feedback.get("dm_grasp") != 3:
            feedback = dict(driver="dm_tac_g", dm_grasp=3)
        rec.event(dict(kind="gripper_waiting_for_recheck", error=reason, hand=feedback))
        alarm = (f"第 {rechecks} 次复查仍收到同一报警状态" if rechecks else "夹爪返回掉落报警")
        detail = "dm_grasp=3"
        if "opening_permille" in feedback and "requested_opening_permille" in feedback:
            detail += f"，开度 {feedback['opening_permille']}‰，目标 {feedback['requested_opening_permille']}‰"
        key = stop.choose_action(
            f"[启动暂停] {alarm}（{detail}）。实物状态需现场核实。"
            "已取下工件请按 q 退出，待空载到位（dm_init=1、dm_grasp=1）后重新开始。"
            "带件接续需要 dm_grasp=2。小写 s 只复查反馈，不清报警、不驱动设备。"
            "按 n、q 或 Ctrl+C 退出。", guard)
        if key != "s":
            stop.request("n")
            stop.check()
            raise MotionDisabled("gripper recheck cancelled")
        rechecks += 1


def connect(stack, calibration, allow_motion, rec, stop, *, require_held=False):
    station = calibration.station
    path = runtime_path()
    fast = calibration.cfg["motion"].get("primary_10004") is True
    # The stream closes before its log writer drains. Never wait for a JSON
    # serialization or file flush to publish the next 10004 snapshot.
    writer = stack.enter_context(ThreadPoolExecutor(1, "wrench-log")) if fast else None
    if allow_motion is True:
        motion.require_motion()
        if not calibration.cfg["motion"]["wrench_profile"]:
            raise MotionDisabled("installed gripper has no payload_fit for the force stop")
        require_route(station.robot_ip, station.robot_interface)
        if (path / "STOP").exists():
            raise MotionDisabled("station STOP is latched")
        from src.drivers.hardware import JakaRobot

        hand = _open_hand(stack, calibration, path, rec, stop, require_held)
        robot = stack.enter_context(closing(JakaRobot(station.robot_ip, interface=station.robot_interface)))
        port = JakaController(calibration, robot, hand, rec, stop, path, live=True)
        port.writer = writer
        robot.rc.primary_10004 = port.fast
        robot.rc.status_hook = port.receive
        robot.preflight()
        port.wait_for_force_updates()
    else:
        from src.drivers.gripper import make_gripper
        port = JakaController(calibration, None, None, rec, stop, path, live=False)
        port.writer = writer
        if port.fast:
            from src.drivers.status_10004 import Latest10004 as Receiver
        else:
            from src.drivers.status_stream import LatestTelemetry as Receiver
        port.inputs = {}
        try:
            if require_held and calibration.hand.driver != "dm_tac_g":
                raise MotionDisabled("--require-held requires DM-Tac G")
            reader = stack.enter_context(closing(make_gripper(calibration.hand)))
            if calibration.hand.driver == "dm_tac_g":
                reader.check_bus()
            port.hand = PassiveHand(reader)
            port.inputs["hand"] = port.hand.snapshot()
            if calibration.hand.driver == "dm_tac_g":
                frame = getattr(reader, "last_feedback_frame", None)
                if isinstance(frame, bytes) and len(frame) == 11:
                    port.inputs["dm_feedback"] = dict(
                        fc03=frame.hex(" "), registers={
                            f"0x{0x200+i:04X}": int.from_bytes(frame[3+2*i:5+2*i], "big")
                            for i in range(3)})
            if require_held:
                port.hand.verify_hold(port.inputs["hand"], port.m["hand_raw"][1])
                port.inputs["verified_hold"] = True
        except Exception as exc:
            port.inputs["hand_error"] = str(exc)
        try:
            require_route(station.robot_ip, station.robot_interface)
            for attempt in range(3):
                receiver = Receiver(station.robot_ip, derive=port.receive)
                port.robot = PassiveRobot(receiver)
                try:
                    sample = port.robot.sample()
                except TimeoutError:
                    receiver.close()
                    if port.fast or attempt == 2:
                        raise
                    time.sleep(.2)
                except BaseException:
                    receiver.close()
                    raise
                else:
                    stack.callback(receiver.close)
                    break
            port.inputs["q_rad"] = sample.q
            w = port.wrench_of(sample)
            port.inputs["wrench_world"] = None if w is None else w.tolist()
            port.inputs["wrench_raw"] = sample.observation["force"]["raw"]
        except Exception as exc:
            port.inputs["telemetry_error"] = f"{station.robot_ip}:{10004 if port.fast else 10000} {type(exc).__name__} {exc}"
        rec.event(dict(kind="passive_inputs", **port.inputs))
    if fast:
        rec.event(dict(kind="servo_profile", feedback_port=10004, period_s=port.dt, steps=1,
                       step_limit=port.step_limit, mode="experimental"))
    return port


class Supervisor:
    """Keep the installed independent watchdog informed during each owned command."""
    def __init__(self, port, station):
        self.port, self.station = port, station
        self.deadline = None
        self.timing = []

    def ready(self):
        self.port.guard()
        return True

    def begin(self, period):
        p = self.port
        self.deadline = None
        self.timing.clear()
        p.guard()
        p.write_calls += 1
        p.robot.enable_servo()
        self.wait_next(p.now(), period)
        p.read()
        p.renew()

    def pace(self):
        """Pace sends on a monotonic clock. Rebase late slots instead of bursting."""
        p = self.port
        p.guard()
        now = p.now()
        if self.deadline is None or now >= self.deadline:
            self.deadline = now
        else:
            time.sleep(self.deadline - now)
        p.guard()

    def sent(self, issued, sample_stamp):
        self.timing.append((issued, self.port.now() - issued, issued - sample_stamp))
        self.deadline += self.port.dt
        if self.deadline <= issued:
            self.deadline = issued + self.port.dt

    def report(self):
        if len(self.timing) < 2:
            return
        t, cost, age = np.asarray(self.timing).T
        gaps = np.diff(t)
        self.port.rec.event(dict(kind="servo_timing", feedback_port=10004, commands=len(t),
                                 command_hz=1. / gaps.mean(), max_gap_ms=1000 * gaps.max(),
                                 p99_gap_ms=1000 * np.percentile(gaps, 99),
                                 p99_send_ms=1000 * np.percentile(cost, 99),
                                 p99_packet_age_ms=1000 * np.percentile(age, 99),
                                 late_gaps=int(np.sum(gaps > 2 * self.port.dt)),
                                 late_packets=self.port.late_packets))

    def wait_next(self, after, period, limit=None):
        p = self.port
        fast = getattr(p, "fast", False)
        while True:
            p.guard()
            if fast:
                stamp = p.robot.rc._status_stream.latest_stamp()
            else:
                stamp = p.history[-1][0] if p.history else 0.
            now = p.now()
            if now - after >= period and stamp > after:
                return
            if limit is not None and now > limit:
                raise MotionStop("no new JAKA packet within the feedback gap limit")
            time.sleep(.00025 if fast else .001)

    def await_joint_step(self, planned_q, goal):
        """Preflight the exact exchange target against each fresh joint sample."""
        p = self.port
        low, high = p.m["joint_limits_rad"]
        if not np.all((low < planned_q) & (planned_q < high)):
            raise MotionStop("planned JAKA joint outside position limits")
        waited_at = None
        while True:
            p.guard()
            if not np.all((low < p.q) & (p.q < high)):
                raise MotionStop("measured JAKA joint outside position limits")
            # A nominal joint difference can pass by a fraction of a degree
            # while differential IK from the measured pose would fail.
            try:
                command_q = p.solve_servo_step(goal)
            except JointStepTooLarge as exc:
                if waited_at is None:
                    waited_at = p.now()
                    p.rec.event(dict(kind="joint_step_wait", turn=p.turn, cell=p.cell, step=p.step,
                                     joint=exc.axis + 1, sample_time=p.stamp, q_rad=p.q,
                                     planned_q_rad=planned_q,
                                     nominal_delta_deg=float(np.rad2deg(abs(planned_q - p.q).max())),
                                     delta_deg=float(np.rad2deg(exc.delta_rad)),
                                     limit_deg=float(np.rad2deg(exc.limit_rad))))
            else:
                p.check_pose(p.chain.flange_pose(command_q) @ p.tip)
                if waited_at is not None:
                    p.rec.event(dict(kind="joint_step_ready", turn=p.turn, cell=p.cell, step=p.step,
                                     waited_ms=(p.now() - waited_at) * 1000, sample_time=p.stamp,
                                     max_delta_deg=float(np.rad2deg(abs(command_q - p.q).max()))))
                p.guard()
                if p.fast:
                    # Reuse this exact checked solution only until the next
                    # exchange on the same observation and identical goal.
                    p.checked_step = (p.stamp, goal.copy(), command_q)
                return
            # A new packet may bring the same waypoint within range. Keep the
            # original watchdog deadline and all force, pose and hand checks.
            self.wait_next(p.stamp, 0)
            p.read()

    def hold(self):
        """End our own servo segment with the teleoperation standstill checks."""
        p = self.port
        p.require_motion()
        if not p.active or not p.link.armed.value:
            raise MotionStop("servo exit outside an active supervised segment")
        p.read()  # Reject any alarm already present before requesting servo-off.

        def guard():
            # Check the previous deadline, STOP, force trips and telemetry first.
            # The station watchdog remains armed throughout the bounded handoff.
            p.guard()
            p.link.deadline.value = p.now() + self.station.watchdog_timeout

        def emit(kind, **fields):
            if kind != "progress":
                p.rec.event(dict(kind=kind, turn=p.turn, cell=p.cell, step=p.step, **fields))

        off_at = None

        def after_off():
            nonlocal off_at
            off_at = p.now()
            self.wait_next(off_at, 0)

        def sample():
            if off_at is None:
                raise MotionStop("missing servo exit acknowledgement")
            # receive() updates history before LatestTelemetry publishes the
            # packet to the SDK. A pre-exit snapshot cannot prove standstill
            # or authorize clearing an alarm in leave_following().
            retries = 0
            misses = {}
            while True:
                p.guard()
                state = p.robot.sample()
                p.guard()
                now = p.now()
                age = now - state.timestamp
                if state.error and (state.timestamp <= off_at or not 0 <= age <= 2 * p.dt):
                    raise MotionStop(f"stale servo exit feedback (age_ms={age*1000:.2f}, "
                                     f"after_off_ms={(state.timestamp-off_at)*1000:.2f}, "
                                     f"error={state.error}, retries={retries})")
                if not state.error:
                    state.require_ready()
                _check_feedback_age(p, misses, "servo exit", state.timestamp, now, 2 * p.dt)
                if not misses and state.timestamp > off_at:
                    if not state.error:
                        p.read(state)  # Keep tracking, HAND-E and contact checks active.
                    if retries:
                        emit("servo_exit_feedback_received", retries=retries, off_at=off_at,
                             state_sample_time=state.timestamp, state_age=age)
                    p.guard()
                    if p.now() - state.timestamp <= 2 * p.dt:
                        return state
                    continue  # HAND-E recovery or event logging outlasted this frame.
                retries += 1
                time.sleep(FEEDBACK_POLL_S if misses else .001)

        def write(command, *args):
            p.guard()
            p.write_calls += 1
            return command(*args)

        # Delegate the alarm decision and two-frame proof to GelloJaka. Count
        # even failed RPCs without modifying the station's shared SDK object.
        rc = p.robot.rc
        exit_rc = SimpleNamespace(servo_move_enable=lambda enabled: write(rc.servo_move_enable, enabled),
                                  is_in_pos=rc.is_in_pos)
        if hasattr(rc, "clear_error"):
            exit_rc.clear_error = lambda: write(rc.clear_error)
        leave_following(SimpleNamespace(rc=exit_rc, sample=sample), self.station, guard, emit,
                        time.sleep, after_servo_off=after_off,
                        completed_event="servo_exit_verified")


class JakaController(JakaPort):
    def __init__(self, calibration, robot, hand, rec, stop, path, *, live):
        cfg = calibration.cfg
        super().__init__(cfg, robot=robot, hand=hand, chain=calibration.chain, buffers=None,
                         supervisor=Supervisor(self, calibration.station))
        if "raw_moment_origin_flange_m" in self.m:
            # JakaPort.compensated uses self.sensor as the source for the one
            # sensor -> jaw shift. CoM and bias are already relative to raw.
            self.sensor = self.sensor.copy()
            self.sensor[:3, 3] = self.m["raw_moment_origin_flange_m"]
            if self.wrench is not None:
                self.wrench.transform = self.sensor.copy()
        self.cfg, self.live, self.rec, self.stop_request = cfg, live, rec, stop
        self.fast = self.m.get("primary_10004") is True
        self.writer = None
        self.streaming = False
        self.checked_step = None
        self.path, self.link = path, hand.link if live else None
        self.resumed_hold = bool(live and self.m["gripper_driver"] == "dm_tac_g"
                                 and self.link.initial_grasp.value == 2)
        self.held_start_pending = self.resumed_hold
        self.grip_confirmed = self.resumed_hold
        self.recheck_dimm_hold = False
        self._recent_grips = deque(maxlen=GRIP_REPORT_SAMPLES)
        self._held_since = None
        self.history = deque(maxlen=3200 if self.fast else 512)
        self.reference = self.tare_info = self.offset = self.region = None
        self.last_close = None
        self.operator_waiting = False
        self.keep_held = False
        self.step_limit, self.wait_steps = cfg["step_limit"], 0
        self.turn = self.cell = 0
        self.contact = self.lifting = self.gripper_in_flight = False
        self.conservative_wrench = False
        # After servo-off the robot is stationary. Continue checking incoming
        # force packets without issuing hold commands or keeping a servo alive.
        self._resting_contact = None
        self.fault = self.stop_result = None
        self.command_guard = self.guard
        self.write_calls = 0
        if "peg_static" in self.m:
            self.profile = "jaka_static" if peg_model_loaded(self) else "provisional"
        else:
            self.profile = "verified" if self.fit.get("active_feedback_ready") else "provisional"
        if self.wrench is None:
            self.profile = "uncalibrated"
        self.raw_last = self.raw_stamp = self.raw_since = None
        self.wrench_packets = self.raw_updates = 0

    def wait_for_force_updates(self):
        """Verify advancing JAKA packet times. A steady load can give identical readings."""
        deadline = self.now() + 1.
        while True:
            self.guard()
            now = self.now()
            if self.wrench_packets >= 2 and 0 <= now - self.raw_stamp <= 2 * self.dt:
                return
            if now > deadline:
                raise MotionStop("no fresh JAKA status packets with valid wrist wrench")
            time.sleep(.01)

    def _observe_raw(self, raw, stamp):
        # The timestamp belongs to the JAKA packet. The wrist has no separate
        # sequence counter here. Keep value changes as diagnostics only.
        if self.raw_stamp is not None and stamp <= self.raw_stamp:
            return False
        self.raw_stamp = stamp
        values = tuple(raw)
        if values != self.raw_last:
            self.raw_updates += int(self.raw_last is not None)
            self.raw_last, self.raw_since = values, stamp
        self.wrench_packets += 1
        return True

    @property
    def step(self):
        return self.commands + self.wait_steps

    @property
    def over(self):
        return self.stopped or bool(self.fault) or self.step >= self.step_limit

    def over_reason(self):
        return self.fault or ("JAKA stopped" if self.stopped else "step limit")

    def require_motion(self):
        if not self.live or not motion.allowed():
            raise MotionDisabled("read-only session, motion is disabled")
        self.guard()
        if self.held_start_pending:
            raise MotionDisabled("waiting for operator confirmation of existing grasp")

    def guard(self):
        self._check_guard()
        if self.live and self.recheck_dimm_hold:
            # Wait only outside an armed command, within the original sample's
            # freshness window. Keep checking STOP and the watchdog throughout.
            while (since := self.link.rechecking_from.value):
                if self.link.armed.value or not 0 <= self.now() - since <= HAND_MAX_AGE_S:
                    error = MotionStop("DM-Tac G hold recheck unavailable or expired")
                    self.trip(error)
                    raise error
                time.sleep(.002)
                self._check_guard()

    def _check_guard(self):
        if self.stop_request:
            self.stop_request.check()
        if self.over:
            raise MotionStop(self.over_reason())
        if not self.live:
            return
        motion.require_motion()
        link, now = self.link, self.now()
        if link.hand_error.value:
            error = MotionStop(link.hand_error.value.decode(errors="replace"))
            self.trip(error)
            raise error
        if (link.cancel.value or (self.path / "STOP").exists() or
                now - link.alive.value > self.supervisor.station.watchdog_timeout):
            self.trip(MotionStop("station STOP or watchdog unavailable"))
            raise MotionStop("station STOP or watchdog unavailable")
        if link.armed.value:
            if now >= link.deadline.value or now - link.telemetry.value > self.supervisor.station.input_stop_age:
                raise MotionStop("JAKA command deadline expired")
            link.pulse.value = now

    def _write_wrench(self, record):
        try:
            self.rec._append("wrench.jsonl", record)
        except Exception as exc:
            self.trip(exc)
            raise

    def receive(self, data, stamp):
        """Called on every received packet including while the SDK or model is busy."""
        try:
            sample = packet(data, stamp)
            w = self.wrench_of(sample)
            pose = self.chain.flange_pose(sample.q) @ self.tip if self.fast else None
            if self.fast and self.streaming:
                # The control thread may skip an intermediate packet. Keep
                # readiness faults latched, even if the next sample is clear.
                error = data["errcode"]
                error = int(error, 0) if isinstance(error, str) else int(error)
                if (error or data["emergency_stop"] != 0 or data["protective_stop"] != 0
                        or data["drag_status"] != 0 or data["powered_on"] != 1 or data["enabled"] != 1):
                    self.trip(MotionStop(f"10004 readiness fault during servo (errcode={error})"))
            fresh = self._observe_raw(sample.observation["force"]["raw"], stamp)
            ref = self.reference
            if fresh:
                self.history.append((stamp, np.asarray(sample.q, float)))
            if self.live:
                if fresh:
                    self.link.telemetry.value = stamp
                resting = self._resting_contact
                if self.link.armed.value or self.operator_waiting or resting is not None:
                    try:
                        if not self.link.armed.value and resting is not None:
                            guard_wrench(self.m, w, resting[0], True, conservative=resting[1])
                        else:
                            guard_wrench(self.m, w, ref, self.contact, conservative=self.conservative_wrench)
                        if self.link.armed.value:
                            self.check_pose(pose if self.fast else self.chain.flange_pose(sample.q) @ self.tip)
                    except Exception as exc:
                        self.trip(exc)
            # Read the worker's published snapshot only, never touch the bus
            # or block the telemetry thread waiting for the next gripper poll.
            hand = self.link.snapshot() if self.live and self.m["gripper_driver"] == "dm_tac_g" else None
            if self.recheck_dimm_hold:
                self._recent_grips.append(hand)
            if not fresh:
                return
            record = dict(
                time_s=stamp, turn=self.turn, cell=self.cell, step=self.step, q=sample.q,
                raw=sample.observation["force"]["raw"], contact=sample.observation["force"]["contact"],
                world=w, delta=None if ref is None else w - ref, contact_mode=self.contact,
                raw_unchanged_s=stamp - self.raw_since, hand=hand, fault=self.fault)
            if self.writer is None:
                self._write_wrench(record)
            else:
                self.writer.submit(self._write_wrench, record)
            if self.fast:
                return stamp, pose, w
        except Exception as exc:
            self.trip(exc)
            raise

    def grip_evidence(self, state):
        """Describe recent openings for reporting only. Never filter a device alarm or authorize motion."""
        if not self.recheck_dimm_hold or not state["holding"]:
            return None
        baseline = self.link.confirmed_opening.value
        if baseline < 0:
            return None
        latest = state["hand"]
        widths = [latest["opening_permille"]]
        stamp = latest["status_time"]
        since = max(self.link.recovered_at.value, self._held_since or 0.)
        for hand in reversed(self._recent_grips.copy()):
            if not hand or not dm_holding(hand, self.m["hand_raw"][1]):
                break
            t = hand["status_time"]
            if t >= stamp:
                continue  # A duplicate or a newer packet than the one returned by read().
            if stamp - t > HAND_MAX_AGE_S or t < since:
                break
            widths.append(hand["opening_permille"])
            stamp = t
            if len(widths) == GRIP_REPORT_SAMPLES:
                break
        # A smaller gap alone cannot establish slip, loss, or a safe grasp.
        narrowed = None
        if len(widths) == GRIP_REPORT_SAMPLES:
            narrowed = baseline - max(widths) > GRIP_REPORT_TOLERANCE_PERMILLE
        return dict(confirmed_permille=baseline, openings_permille=widths[::-1],
                    sustained_narrowing=narrowed)

    def trip(self, exc):
        self.fault = str(exc)
        if self.live and self.link.armed.value:
            self.link.cancel.value = 1

    def joints_at(self, stamp):
        history = self.history.copy()
        for (a, qa), (b, qb) in zip(history, list(history)[1:]):
            # Camera exposure interpolation retains its original 50 ms time bound.
            if a <= stamp <= b and 0 < b - a <= .050:
                return qa + (qb - qa) * ((stamp - a) / (b - a))
        raise PoseHistoryUnavailable("no fresh joint packets bracketing the camera exposure")

    def pose_at(self, stamp):
        return stamp, self.chain.flange_pose(self.joints_at(stamp))

    def wrench_of(self, sample):
        reading(dict(state_sample_time=sample.timestamp, actual=sample.q, observation=sample.observation))
        if self.wrench is None and not self.live:
            return None
        return array(self.compensated(sample), (6,))

    def _feedback(self, sample):
        misses = {}
        start = self.now()
        opened, closed = self.m["hand_raw"]
        dm = self.m.get("gripper_driver") == "dm_tac_g"
        recheck = dm and self.live and self.recheck_dimm_hold
        name = "DM-Tac G" if dm else "HAND-E"
        # wait_next sees receive() before the SDK publishes its snapshot.
        # Capture the required packet once, so a busy stream cannot move the
        # goalpost. Servo exit validates its own explicitly pinned sample.
        not_before = None
        if self.live and sample is None and self.history:
            not_before = (self.robot.rc._status_stream.latest_stamp()
                          if getattr(self, "fast", False) else self.history[-1][0])
        while True:
            recovering = bool(misses)
            self.guard()
            hand = self.hand.snapshot()
            if sample is None:
                sample = self.robot.sample()
            self.guard()
            now = self.now()
            idle = False
            if self.live:
                if sample is not None:
                    sample.require_ready()
                if dm and hand:
                    if hand["dm_grasp"] == 3:
                        raise MotionStop("DM-Tac G object dropped")
                    # Permit an idle, still uninitialized gripper as a passive
                    # attachment only. StationIO rejects a reset after readiness.
                    idle = (hand["dm_init"] == 0 and hand["dm_grasp"] == 1
                            and not self.link.prepared.value and not self.gripper_in_flight
                            and self.offset is None)
                    if not idle and (hand["dm_init"] != 1 or not hand["ready"]):
                        raise MotionStop(f"DM-Tac G not ready (dm_init={hand['dm_init']})")
                elif hand and (hand["gACT"] != 1 or hand["gSTA"] != 3 or hand["gFLT"]):
                    raise MotionStop(f"HAND-E not ready (gACT={hand['gACT']}, "
                                     f"gSTA={hand['gSTA']}, gFLT={hand['gFLT']})")
                _check_feedback_age(self, misses, name, hand.get("status_time") if hand else None,
                                    now, HAND_MAX_AGE_S, hand=hand,
                                    not_before=self.link.recovered_at.value if recheck else None)
            if name not in misses:
                if dm:
                    holding = dm_holding(hand, closed)
                    if self.live and not self.gripper_in_flight and not (idle or holding or dm_settled(hand)):
                        raise MotionStop("DM-Tac G unexpected movement or obstruction")
                else:
                    holding = bool(hand["gGTO"] == 1 and hand["gOBJ"] == 2
                                   and hand["requested_position_raw"] == closed
                                   and opened < hand["position_raw"] < closed)
                expect_part = (self.grip_confirmed or self.offset is not None or (dm and self.resumed_hold)
                               or (recheck and self.link.confirmed_opening.value >= 0))
                if expect_part and not holding and not self.gripper_in_flight:
                    raise MotionStop(f"{name} lost the held part")
            # Joint angles and the wrist wrench belong to one telemetry packet.
            stamp = sample.timestamp if sample is not None else None
            _check_feedback_age(self, misses, "JAKA", stamp, now, 2 * self.dt, not_before=not_before)
            if not misses:
                # A recovery event flushes to disk. Recheck both ages and the
                # original command deadline before handing observations back.
                if recovering:
                    self.guard()
                    now = self.now()
                if now - stamp <= 2 * self.dt and (
                        not self.live or now - hand["status_time"] <= HAND_MAX_AGE_S):
                    return sample, hand, holding
            # Bound alternating gaps even outside an armed segment.
            if now - start >= self.supervisor.station.input_stop_age:
                raise MotionStop(f"no simultaneous fresh JAKA and {name} feedback")
            self.guard()
            time.sleep(FEEDBACK_POLL_S)
            sample = None  # Reacquire both streams, including any pinned exit sample.

    def read(self, sample=None):
        self.checked_step = None
        sample, hand, holding = self._feedback(sample)
        self.q, self.stamp = array(sample.q, (6,)), sample.timestamp
        # NativeRC pins the derived result to the exact snapshot. Never reuse
        # a different frame's pose or compensated wrench.
        cached = getattr(sample, "derived", None) if self.fast else None
        if cached is not None and cached[0] == sample.observation["telemetry_time"]:
            pose = cached[1].copy()
            w = None if cached[2] is None else cached[2].copy()
        else:
            pose = transform(self.chain.flange_pose(self.q)) @ self.tip
            w = self.wrench_of(sample)
        self.pose = pose
        if not self.active:
            self.target = pose.copy()
        err = np.linalg.norm(pose[:3, 3] - self.target[:3, 3])
        limited = bool(err > .010 or
                       np.trace(self.target[:3, :3] @ pose[:3, :3].T) < 1 + 2*np.cos(np.deg2rad(5)))
        if self.live and self.link.armed.value:
            guard_wrench(self.m, w, self.reference, self.contact, conservative=self.conservative_wrench)
            self.check_pose(pose)
            if limited:
                raise MotionStop("servo tracking error")
        opened = self.m["hand_raw"][0]
        if self.m["gripper_driver"] == "dm_tac_g":
            is_open = dm_settled(hand) and hand["requested_opening_permille"] == dm_opening(opened)
            status = hand["dm_grasp"]
        else:
            is_open = hand_is_open(hand, opened)
            status = hand["gOBJ"] if hand["gGTO"] else None
        return dict(time_s=self.stamp, tcp_pos_m=pose[:3, 3].copy(), qpos_rad=self.q.copy(),
                    tcp_quat_wxyz=Rotation.from_matrix(pose[:3, :3]).as_quat()[[3, 0, 1, 2]],
                    target_m=self.target[:3, 3].copy(), target_rotation=self.target[:3, :3].copy(),
                    limited=limited, wrench_world=w, force=sample.observation["force"], hand=hand,
                    holding=holding, open=is_open,
                    position_raw=hand["position_raw"],
                    requested_position_raw=hand["requested_position_raw"], hand_stamp=hand["status_time"],
                    gripper_object_status=status)

    def tcp(self):
        return active_pose(self.pose, self.offset)

    def check_pose(self, pose):
        guard_pose(self.m, pose, self.offset, self.region, contact=self.contact, lifting=self.lifting)

    def renew(self):
        self.guard()
        self.link.deadline.value = self.now() + self.supervisor.station.max_command_gap

    def confirm_held_start(self):
        """Confirm only the existing grasp. No arm or gripper command is issued."""
        if not self.held_start_pending:
            return

        def check_hold():
            s = self.read()
            if not s["holding"] or not self.link.prepared.value:
                raise MotionStop("DM-Tac G grasp lost before operator confirmation")
            return s["hand"]

        h = check_hold()
        self.rec.event(dict(kind="gripper_waiting_for_hold", hand=h))
        if not self.stop_request:
            raise MotionDisabled("resuming a grasp requires an interactive terminal")
        key = self.stop_request.choose_action(
            f"[带件接续] DM-Tac G 已连续读到夹持反馈，开度 {h['opening_permille']}‰。"
            "请核实物件夹持稳定、人员已离开工作区。按小写 s 保持当前夹持，从当前位姿启动任务。"
            "不会回零、松爪或重夹。按 n、q 或 Ctrl+C 退出。", check_hold)
        if key != "s":
            self.stop_request.request("n")
            self.stop_request.check()
            raise MotionDisabled("held start cancelled")
        confirmed_at = self.now()
        h = check_hold()
        while h["status_time"] <= confirmed_at:
            if self.now() - confirmed_at > HAND_MAX_AGE_S:
                raise MotionStop("DM-Tac G no new feedback after hold confirmation")
            time.sleep(FEEDBACK_POLL_S)
            h = check_hold()
        self.held_start_pending = False
        if self.recheck_dimm_hold:
            self.link.confirmed_opening.value = h["opening_permille"]
            self._held_since = h["status_time"]
        self.rec.event(dict(kind="gripper_ready", hand=h, activated=False, resumed_hold=True))

    def prepare_hand(self):
        """HAND-E startup or first explicit DM-Tac G operation, never a read or preview."""
        self.require_motion()
        state = self.hand.snapshot()
        dm = self.m["gripper_driver"] == "dm_tac_g"
        name = "DM-Tac G" if dm else "HAND-E"
        if dm and state["ready"]:
            if not dm_settled(state):
                raise MotionStop("DM-Tac G requires stationary empty jaws")
            before = self.link.writes.value
            try:
                with self.action(servo=False):
                    self.hand.prepare(self.renew)
                    state = self.read()["hand"]
            finally:
                self.write_calls += self.link.writes.value - before
            self.rec.event(dict(kind="gripper_ready", hand=state, activated=False))
            return
        if state["ready"]:
            self.rec.event(dict(kind="gripper_ready", hand=self.read()["hand"], activated=False))
            return

        position = state["opening_permille" if dm else "position_raw"]
        misses = {}

        def startup_feedback():
            self.guard()
            h = self.hand.snapshot()
            _check_feedback_age(self, misses, name, h["status_time"], self.now(),
                                HAND_MAX_AGE_S, hand=h)
            return h

        def waiting():
            h = startup_feedback()
            if dm:
                if (h["dm_init"] != 0 or h["dm_grasp"] != 1 or h["opening_permille"] != position
                        or h["requested_opening_permille"] != state["requested_opening_permille"]):
                    raise MotionStop("DM-Tac G changed while waiting for clearance")
                return
            if (h["ready"] or h["gACT"] not in (0, 1) or h["gSTA"] or h["gFLT"] or h["gGTO"]
                    or abs(h["position_raw"] - position) > 1):
                raise MotionStop("HAND-E reset state changed while waiting for clearance")

        def activating():
            # The serial owner validates the intermediate initialization states.
            # Keep checking arm readiness even though servo mode stays off.
            startup_feedback()
            self.robot.sample().require_ready()
            self.renew()

        waiting()
        self.rec.event(dict(kind="gripper_waiting_for_clearance", hand=state))
        kwargs = {"dm": True} if dm else {}
        if not self.stop_request or self.stop_request.confirm_hand_clear(position, waiting, **kwargs) is not True:
            raise MotionStop(f"{name} activation clearance missing")
        # The operator wait is unbounded. Recheck the stationary arm, force
        # and jaw workspace before allowing the serial owner to start.
        sample = self.robot.preflight()
        guard_wrench(self.m, self.wrench_of(sample), self.reference, False)
        self.check_pose(self.chain.flange_pose(sample.q) @ self.tip)
        waiting()
        while misses:
            time.sleep(FEEDBACK_POLL_S)
            waiting()
        self.rec.event(dict(kind="gripper_activating", hand=state))
        before = self.link.writes.value
        try:
            with self._supervised():
                self.gripper_in_flight = True
                self.hand.prepare(activating, cleared_position=position)
                state = self.read()["hand"]
                self.gripper_in_flight = False
        finally:
            self.write_calls += self.link.writes.value - before
        self.rec.event(dict(kind="gripper_ready", hand=state, activated=True))

    @contextmanager
    def _supervised(self):
        try:
            self.link.pulse.value = self.now()
            self.link.deadline.value = self.now() + self.supervisor.station.watchdog_timeout
            self.link.armed.value = 1
            self.guard()
            yield
            self.guard()
            self.link.armed.value = 0
        except BaseException as exc:
            self.trip(exc)
            self.stop_owned_execution()
            raise
        finally:
            self.contact = self.lifting = False
            self.conservative_wrench = False

    @contextmanager
    def action(self, *, servo=True, contact=False, lifting=False, bottom=False):
        self.require_motion()
        self.robot.preflight()
        s = self.read()
        try:
            guard_wrench(self.m, s["wrench_world"], self.reference, contact, conservative=bottom or not servo)
        except MotionStop as exc:
            self.trip(exc)
            raise
        guard_pose(self.m, self.pose, self.offset, self.region, contact=contact, lifting=lifting)
        self.contact, self.lifting = contact, lifting
        self.conservative_wrench = bottom or not servo
        with self._supervised():
            self._resting_contact = None
            if servo:
                self.write_calls += 1
                self.robot.configure_watchdog(self.supervisor.station.network_timeout_ms)
                self.begin()
            self.streaming = servo
            try:
                yield
                if self.fast and servo and self.supervisor.timing:
                    # Do not request servo-off in the middle of the last interpolation.
                    self.supervisor.wait_next(self.supervisor.timing[-1][0], self.dt)
            finally:
                self.streaming = False
            if servo:
                self.renew()
                self.hold()
            self.read()
            if contact and servo and self.reference is not None:
                self._resting_contact = (self.reference.copy(), bottom)
        if self.fast and servo:
            self.supervisor.report()

    def solve_servo_step(self, goal):
        checked, self.checked_step = self.checked_step, None
        if checked is not None and checked[0] == self.stamp and np.array_equal(checked[1], goal):
            return checked[2]
        q = super().solve_servo_step(goal)
        if not self.contact and "free_joint_rad_s" in self.m:
            limit = self.m["free_joint_rad_s"] * self.dt
            if np.max(np.abs(q - self.q)) > limit:
                raise JointStepTooLarge(q - self.q, limit)
        return q

    def increment(self, dx, dr=(0., 0., 0.), *, gap_mm=None):
        self.require_motion()
        dx, dr = array(dx, (3,)), array(dr, (3,))
        # One translation interval at the validated free-space speed. Contact keeps its own cap.
        limit_mm = .75 if self.contact else self.m["speed_mm_s"] * self.dt + 1e-8
        if np.linalg.norm(dx) > limit_mm or np.linalg.norm(dr) > .3 or gap_mm is not None:
            raise MotionStop("excessive servo increment")
        self.check_pose(servo_goal(self.target, dx, dr))
        self.renew()
        self.write_calls += 1
        return self.exchange(dx, dr, None)

    def follow(self, plan, lifting, observe=None):
        with self.action(lifting=lifting):
            # Check the last contact reference against the free limit before
            # invalidating it. A change of action must not conceal residual force.
            self.reference = self.tare_info = None
            for pose, planned_q in plan:
                dx = (pose[:3, 3] - self.target[:3, 3]) * 1000
                dr = Rotation.from_matrix(pose[:3, :3] @ self.target[:3, :3].T).as_rotvec(degrees=True)
                self.supervisor.await_joint_step(planned_q, servo_goal(self.target, dx, dr))
                # Do not catch or retry any failure in the actual send.
                s = self.increment(dx, dr)
                if observe and observe(s) is PAUSE_LEG:
                    # Leave via action()'s existing supervised hold and standstill check.
                    break

    def grip(self, opening):
        self.require_motion()
        if self.keep_held:
            raise MotionDisabled("This task must preserve the existing grasp")
        if self.resumed_hold and not opening:
            return self.read()  # Already holding. Do not reissue a close.
        target = raw_target(HandAction.OPEN if opening else HandAction.CLOSE, self.m)
        dm = self.m["gripper_driver"] == "dm_tac_g"
        if dm and not self.link.prepared.value:
            if not opening and self.hand.snapshot()["dm_init"] == 0:
                raise ValueError("DM-Tac G uninitialized. Request gripper('open') in clear space first.")
            self.prepare_hand()
        self.read()
        at_mouth = bool(self.offset is not None and self.region is not None
                        and self.tcp()[2, 3]*1000 <= self.region.mouth[2]+self.region.tolerance)
        with self.action(servo=False, contact=at_mouth):
            self.reference = self.tare_info = None
            before = self.read()
            new_close = not opening and not before["holding"]
            if opening or new_close:
                self.last_close = None
                if self.recheck_dimm_hold:
                    self.link.confirmed_opening.value = -1
                    self._held_since = None
            self.gripper_in_flight = True
            self.write_calls += 1
            start = self.now()
            self.hand.request_raw(target)
            stable = deque(maxlen=3)
            last_stamp = start
            timeout = 10 if dm else 4
            while self.now() - start < timeout:
                self.renew()
                time.sleep(.02)
                s = self.read()
                h = s["hand"]
                if self.link.sent.value != target or h["status_time"] <= last_stamp:
                    continue
                last_stamp = h["status_time"]
                if dm:
                    if h["requested_opening_permille"] != dm_opening(target):
                        stable.clear()
                        continue
                    if h["dm_grasp"] == 2 and (opening or not s["holding"]):
                        raise MotionStop("DM-Tac G unexpected obstruction")
                    if not (dm_settled(h) or s["holding"]):
                        stable.clear()
                        continue
                    if stable and stable[-1][0] != h["dm_grasp"]:
                        stable.clear()
                    stable.append((h["dm_grasp"], h["opening_permille"]))
                    if len(stable) < 3 or max(stable)[1] - min(stable)[1] > 1:
                        continue
                elif not (h["requested_position_raw"] == target and h["gGTO"] == 1
                          and (s["open"] if opening else s["holding"] or
                               (h["gOBJ"] == 3 and abs(h["position_raw"] - target) <= 3))):
                    continue
                if opening:
                    self.offset = None
                    self.resumed_hold = False
                # A vision refresh can detach the virtual TCP without opening the jaws.
                self.grip_confirmed = not opening and bool(s["holding"])
                self.gripper_in_flight = False
                self.wait_steps += 1
                if new_close and s["holding"]:
                    self.last_close = self._close_evidence(before, s)
                    if self.recheck_dimm_hold:
                        self.link.confirmed_opening.value = h["opening_permille"]
                        self._held_since = h["status_time"]
                self.rec.event(dict(kind="gripper_result", hand=h, holding=s["holding"],
                                    close_wrench=self.last_close,
                                    elapsed_s=self.now() - start, step=self.step, turn=self.turn))
                return s
            raise MotionStop(f"{'DM-Tac G' if dm else 'HAND-E'} command was not confirmed in {timeout}s")

    @staticmethod
    def _close_evidence(before, after):
        """Timestamped jaw-close observations, never an input to contact control."""
        def sample(s):
            return dict(time_s=s["time_s"], raw=list(s["force"]["raw"]),
                        world=s["wrench_world"].tolist(), q_rad=s["qpos_rad"].tolist())

        first, last = sample(before), sample(after)
        same_pose = np.allclose(first["q_rad"], last["q_rad"], rtol=0, atol=.0005)
        comparable = bool(same_pose and last["time_s"] > first["time_s"])
        change = after["wrench_world"] - before["wrench_world"]
        return dict(before=first, after=last, comparable=comparable,
                    change_world=change.tolist() if comparable else None)

    def stop_owned_execution(self):
        if self.stop_result is not None:
            return self.stop_result
        if not self.live or not self.link.armed.value:
            return dict(confirmed=True, status="no active command")
        with self.stop_request.defer(check=False) if self.stop_request else nullcontext():
            self.stopped = True
            self.link.cancel.value = 1
            try:
                self.write_calls += 1
                self.robot.stop()
                self.link.done.value = 1
                self.stop_result = dict(confirmed=True, status="stopped")
            except Exception as exc:
                # Leave the independent watchdog armed for its own fallback stop.
                self.stop_result = dict(confirmed=False, error=str(exc))
            self.rec.event(dict(kind="hard_stop", reason=self.fault, **self.stop_result))
        return self.stop_result
