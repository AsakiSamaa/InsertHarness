
"""Supervised controller-planned return; no GELLO access or automatic enable."""
import time
import numpy as np
from src.planning.relative import RelativeMapper
from src.common.safety import SafetyError, fresh, vector
from src.drivers.hardware import checked


class _CommandAwareFreshness:
    """Status freshness around our own blocking SDK commands.

    The controller pauses its status push while serving a command such as
    set_rapidrate/joint_move/servo-off (observed: 110 ms call -> 211 ms gap).
    A packet that predates the latest command may therefore be up to
    ``input_stop_age`` old; any packet received after the command must meet
    ``input_timeout``. The optional contact check runs once per NEW packet
    received after the latest command; re-reading a packet cannot change it.
    """
    def __init__(self, cfg, sample_check=None):
        self.cfg, self.sample_check = cfg, sample_check
        self.command_at = None
        self.checked_stamp = None

    def commanded(self):
        self.command_at = time.monotonic()

    def check(self, sample):
        now = time.monotonic()
        if self.command_at is not None and sample.timestamp <= self.command_at:
            # Predates our command: only age (relaxed) and readiness. Its
            # compensation path keeps a strict 200 ms limit, so the contact
            # check waits for the first packet after the command; a real
            # contact is still present in that packet.
            fresh(sample.timestamp, now, self.cfg.input_stop_age)
            sample.require_ready()
            return
        fresh(sample.timestamp, now, self.cfg.input_timeout)
        sample.require_ready()
        if self.sample_check is not None and sample.timestamp != self.checked_stamp:
            self.sample_check(sample)
            self.checked_stamp = sample.timestamp


def return_home(robot, cfg, reference, guard, emit, wait, *, sample_check=None,
                keep_joint6=False, start_check=None):
    """Check departure conditions on both stationary reads, never against the moving arm."""
    def preflight():
        sample = robot.preflight()
        monitor.check(sample)
        if start_check is not None:
            start_check(sample)
        return sample

    target = vector(reference['jaka'], 'return target').copy()
    guard()
    monitor = _CommandAwareFreshness(cfg, sample_check)
    sample = preflight()
    if keep_joint6:
        target[5] = sample.q[5]
    RelativeMapper(cfg, reference['gello'], target, time.monotonic()).check_limits(sample.q)
    distance = float(np.max(np.abs(target - sample.q)))
    if distance <= cfg.calibration_tolerance + 1e-12:
        guard()
        emit('home_completed', actual=sample.q, target=target.tolist(), error_rad=distance,
             skipped=True, tolerance_rad=cfg.calibration_tolerance)
        return
    if cfg.return_max_distance is not None and distance > cfg.return_max_distance:
        raise SafetyError(f'return distance {distance:.3f}rad exceeds {cfg.return_max_distance:.3f}rad')
    original_rate = checked(robot.rc.get_rapidrate(), 'read pre-return override', True)
    if not 0 < original_rate <= 1:
        raise SafetyError('invalid pre-return speed override')
    guard()
    rate_changed = abs(original_rate - cfg.return_rate) > 1e-6
    if rate_changed:
        checked(robot.rc.set_rapidrate(cfg.return_rate), 'set return speed override 10%')
        monitor.commanded()
    emit('return_rate_prepared', original_rate=original_rate, requested_rate=cfg.return_rate,
         changed=rate_changed)
    # The SDK's getter is cached: the first read can still be the previous rate.
    # Wait for acknowledgement with watchdog progress, NEVER send before it agrees.
    rate_deadline = time.monotonic() + 2
    while True:
        guard()
        # Cached SDK rate reads do not drain the separate TCP status stream.
        sample = robot.sample()
        monitor.check(sample)
        guard()
        rate = checked(robot.rc.get_rapidrate(), 'read return speed override', True)
        if abs(rate - cfg.return_rate) <= 1e-6:
            break
        if time.monotonic() > rate_deadline:
            raise SafetyError(f'return override not confirmed: {rate}')
        emit('progress')
        wait(cfg.observation_period)
    sample = preflight()
    if keep_joint6:
        # Use the final fresh standstill reading, not the earlier CLI preview.
        target[5] = sample.q[5]
        RelativeMapper(cfg, reference['gello'], target, time.monotonic()).check_limits(sample.q)
    if cfg.return_max_distance is not None and np.max(np.abs(target - sample.q)) > cfg.return_max_distance:
        raise SafetyError('robot moved too far while confirming return override')
    emit('returning', target=target.tolist(), current=sample.q, rate=rate,
         nominal_speed=cfg.return_speed, nominal_acceleration=cfg.return_acceleration,
         held_joints=[6] if keep_joint6 else [])
    guard()
    checked(robot.rc.joint_move(target.tolist(), cfg.return_speed, cfg.return_acceleration), 'return joint_move ABS')
    monitor.commanded()
    acknowledged_at = time.monotonic()
    previous_stamp = acknowledged_at
    deadline, stable, last_report = acknowledged_at + cfg.return_timeout, 0, 0
    emit('return_command_accepted', acknowledged_at=acknowledged_at, target=target.tolist(), rate=rate)
    while True:
        guard()
        sample = robot.sample()
        monitor.check(sample)
        # Check the actual override throughout; changing it on the pendant stops this return.
        rate = checked(robot.rc.get_rapidrate(), 'return override monitor', True)
        if abs(rate - cfg.return_rate) > 1e-6:
            raise SafetyError('return speed override changed; stopping')
        in_position = checked(robot.rc.is_in_pos(), 'return in-position', True) == 1
        error = float(np.max(np.abs(target - sample.q)))
        if sample.timestamp > previous_stamp:
            previous_stamp = sample.timestamp
            stable = stable + 1 if in_position and error <= .005 else 0
        if time.monotonic() - last_report >= .5:
            emit('return_progress', actual=sample.q, error_rad=error, rate=rate)
            last_report = time.monotonic()
        emit('progress')
        if stable >= 3:
            # Restore only after verified arrival. An interrupted return stays at 10%.
            if rate_changed:
                guard()
                checked(robot.rc.set_rapidrate(original_rate), 'restore pre-return override after arrival')
            emit('home_completed', actual=sample.q, target=target.tolist(), error_rad=error)
            return
        if time.monotonic() > deadline:
            raise SafetyError('return timed out before verified arrival')
        wait(cfg.observation_period)

SERVO_OFF_ALARM = 0x10F0016   # "robot servo move disabled"

CLEAR_GRACE_S = .5


def servo_off_alarm_only(sample):
    """True when the servo-off alarm is the only thing keeping the sample from being ready."""
    return (sample.error == SERVO_OFF_ALARM and sample.powered and sample.enabled
            and not (sample.estop or sample.collision or sample.drag))


def leave_following(robot, cfg, guard, emit, wait, *, after_servo_off=None,
                    completed_event='following_stopped'):
    """Exit servo normally, then prove fresh, stationary feedback before home.

    The SDK's servo-off call already queries is_in_servomove internally. Its
    success is followed by two new telemetry frames, not just an old in-pos
    flag. Emergency/error cleanup retains abort and drive-disable separately.
    """
    guard()
    last = None
    disabled_at = None
    emit('servo_return_handoff_started', timeout_seconds=3, required_new_frames=2)
    try:
        checked(robot.rc.servo_move_enable(False), 'finish following servo off')
        if after_servo_off is not None:
            after_servo_off()
        disabled_at = time.monotonic()
        monitor = _CommandAwareFreshness(cfg)
        monitor.command_at = disabled_at
        previous_stamp, previous_q, stable = disabled_at, None, 0
        deadline = disabled_at + 3
        cleared = None
        while True:
            guard()
            sample = robot.sample()
            now = time.monotonic()
            last = dict(state_sample_time=sample.timestamp, state_age=now-sample.timestamp,
                        controller_status=(sample.observation or {}).get('controller_status'),
                        consecutive_new_frames=stable)
            if cleared is not None and servo_off_alarm_only(sample) and now - cleared < CLEAR_GRACE_S:
                # Status packets can still predate the clear (robot run 2026-11-26: 1 of 3 returns
                # failed on the packet 40 ms after it). Wait; the alarm must be gone within the grace.
                wait(cfg.observation_period)
                continue
            if cleared is None and servo_off_alarm_only(sample) and hasattr(robot.rc, 'clear_error'):
                # Observed on every collection end since 2026-11-25 (joint and XYZ mode): right
                # after servo off the controller reports 0x10F0016 "robot servo move disabled"
                # with the arm powered, enabled and still. Clear it ONCE; any other alarm, or
                # this one again after the clear, still stops the return.
                checked(robot.rc.clear_error(), 'clear servo-off alarm 0x10F0016')
                cleared = time.monotonic()
                monitor.commanded()
                previous_stamp, previous_q, stable = time.monotonic(), None, 0
                emit('servo_off_alarm_cleared', error=sample.error, controller_status=last['controller_status'])
                wait(cfg.observation_period)
                continue
            monitor.check(sample)
            guard()
            if now >= deadline:
                raise SafetyError('servo exit did not produce two new stationary status frames before return')
            if sample.timestamp > previous_stamp:
                previous_stamp = sample.timestamp
                in_position = checked(robot.rc.is_in_pos(), 'finish following standstill', True) == 1
                fresh(sample.timestamp, time.monotonic(), cfg.input_timeout)
                stationary = previous_q is None or np.max(np.abs(np.asarray(sample.q)-previous_q)) <= .001
                stable = (stable + 1 if stationary else 1) if in_position else 0
                previous_q = np.asarray(sample.q)
                last['consecutive_new_frames'] = stable
            emit('progress')
            if stable >= 2:
                guard()
                emit(completed_event, actual=sample.q, disabled_at=disabled_at, **last)
                return
            wait(min(cfg.observation_period, max(0, deadline-time.monotonic())))
    except Exception as error:
        emit('servo_return_handoff_failed', disabled_at=disabled_at,
             error=f'{type(error).__name__}: {error}', last=last)
        raise
