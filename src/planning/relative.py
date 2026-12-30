"""Relative GELLO joint mapping, filtering, speed and acceleration limits."""
import math
import numpy as np
from src.common.safety import SafetyError, vector, fresh, joint_delta, check_joint_bound


def position_velocity(error, cfg, dt):
    """Desired velocity toward a joint target, including discrete braking distance."""
    braking = np.sqrt((cfg.max_acceleration * dt) ** 2
                      + 2 * cfg.max_acceleration * np.abs(error)) - cfg.max_acceleration * dt
    desired = np.sign(error) * np.minimum(cfg.max_speed, braking)
    return np.where(np.abs(error) < 1e-6, error / dt, desired)


class RelativeMapper:
    def __init__(self, cfg, raw, robot_q, now, *, initial_command=None, initial_raw=None,
                 locked_joint_ids=()):
        self.cfg = cfg
        # One-based JAKA joint numbers. The default remains all-joint following.
        self.locked_joint_ids = tuple(locked_joint_ids)
        if any(type(j) is not int or not 1 <= j <= 6 for j in self.locked_joint_ids):
            raise ValueError('locked_joint_ids must contain joint numbers 1..6')
        self._locked_indices = np.asarray(self.locked_joint_ids, dtype=int) - 1
        reference_raw = vector(raw, 'GELLO')
        self.raw = (reference_raw.copy() if initial_raw is None
                    else vector(initial_raw, 'initial GELLO sample').copy())
        initial_delta = joint_delta(self.raw, reference_raw)
        if np.max(np.abs(initial_delta)) > cfg.gello_calibration_tolerance + 1e-12:
            raise SafetyError('initial GELLO sample exceeds saved-reference tolerance')
        initial_delta[self._locked_indices] = 0.
        self.anchor = vector(robot_q, 'JAKA').copy()
        # A permitted startup offset is part of the saved-reference target,
        # not a jump between consecutive live samples. Filters still start at
        # the anchor and the first command remains the current robot position.
        self.target = self.anchor + initial_delta * np.asarray(cfg.joint_signs) * np.asarray(cfg.scale)
        self.command = (self.anchor.copy() if initial_command is None
                        else vector(initial_command, 'initial JAKA command').copy())
        self.velocity = np.zeros(6)
        self.accepted_target = self.anchor.copy()
        self.filtered_target = self.anchor.copy()
        self.last_time = now
        self.last_input_time = now
        self.last_sample_time = now
        self.check_limits(self.anchor)
        self.check_limits(self.target)
        self.check_limits(self.command)
        # Match check_saved_pose at the inclusive tolerance boundary despite
        # floating-point subtraction (for example, 1.02 - 1.0).
        if np.max(np.abs(self.command - self.anchor)) > cfg.calibration_tolerance + 1e-12:
            raise SafetyError('JAKA moved since calibration; calibrate again')

    def check_limits(self, q):
        lo = np.asarray(self.cfg.joint_lower) + self.cfg.limit_margin
        hi = np.asarray(self.cfg.joint_upper) - self.cfg.limit_margin
        if ((q < lo) | (q > hi)).any():
            raise SafetyError('JAKA joint limit/margin reached; stop and re-position manually')

    def discard_target(self):
        """Rebase the hand at the latest command without moving the excursion anchor."""
        self.target, self.accepted_target, self.filtered_target = (self.command.copy() for _ in range(3))

    def observe(self, raw, actual, sample_time, now, check_tracking=True, *, follow=True):
        """Validate and filter an observation without inventing a sent command.

        Raw deltas and guards run at the observation cadence. The commanded
        position and velocity stay at the most recently dispatched step until
        ``advance`` is called for another send.
        """
        cfg = self.cfg
        fresh(sample_time, now, cfg.input_timeout)
        elapsed = now - self.last_input_time
        if not 0 < elapsed <= cfg.input_timeout:
            raise SafetyError(f'control loop gap: {elapsed:.3f}s')
        raw, actual = vector(raw, 'GELLO'), vector(actual, 'JAKA')
        # Nearest wrapped difference handles single-turn encoder rollover.
        delta = joint_delta(raw, self.raw)
        check_joint_bound(delta, cfg.max_input_jump, 'GELLO jump: possible encoder reset or abrupt movement')
        # Keep the real encoder readings and their guards, but discard these
        # increments BEFORE target accumulation, filtering and acceleration.
        delta[self._locked_indices] = 0.
        target = (self.target + delta * np.asarray(cfg.joint_signs) * np.asarray(cfg.scale)
                  if follow else self.command.copy())
        self.check_limits(actual)
        self.check_limits(target)
        if cfg.max_excursion is not None:
            check_joint_bound(target - self.anchor, cfg.max_excursion, 'configured excursion limit reached')
        if check_tracking:
            check_joint_bound(actual - self.command, cfg.max_tracking_error, 'JAKA following error exceeds limit')
        if cfg.max_target_lag is not None:
            check_joint_bound(target - self.command, cfg.max_target_lag,
                              'GELLO is too far ahead; catch-up motion refused')
        if not follow:
            # Continue checking every real encoder step, including the release sample.
            self.raw = raw.copy()
            self.last_input_time, self.last_sample_time = now, sample_time
            self.discard_target()
            return target
        # Filtering uses observation time, independently of command dispatch.
        # Capping at the command period also preserves update() compatibility.
        dt = min(elapsed, cfg.period)
        # A moving deadband suppresses encoder/hand micro-motion at ANY held pose.
        # Apply it to accumulated position, never discard small per-frame deltas:
        # even arbitrarily slow intentional motion can cross this band.
        self.accepted_target = target - np.clip(target - self.accepted_target,
                                                -cfg.input_deadband, cfg.input_deadband)
        alpha = -math.expm1(-2 * math.pi * cfg.input_cutoff_hz * dt)
        self.filtered_target += alpha * (self.accepted_target - self.filtered_target)
        self.raw, self.target = raw.copy(), target
        self.last_input_time, self.last_sample_time = now, sample_time
        return self.target.copy()

    def advance(self, now, *, position_target=None, paused=False):
        """Integrate exactly one bounded command step when it will be sent."""
        cfg = self.cfg
        fresh(self.last_sample_time, now, cfg.input_timeout)
        fresh(self.last_input_time, now, cfg.input_timeout)
        elapsed = now - self.last_time
        if not 0 < elapsed <= cfg.input_timeout:
            raise SafetyError(f'command integration gap: {elapsed:.3f}s')
        # No catch-up burst after a delayed dispatch. Observing more frequently
        # does not reset this clock or reduce the intended command interval.
        dt = min(elapsed, cfg.period)
        target = self.filtered_target if position_target is None else position_target
        if paused:
            target = self.command
        error = target - self.command
        desired = position_velocity(error, cfg, dt)
        velocity = np.clip(desired, self.velocity - cfg.max_acceleration * dt,
                           self.velocity + cfg.max_acceleration * dt)
        command = self.command + velocity * dt
        self.check_limits(command)
        if cfg.max_excursion is not None:
            check_joint_bound(command - self.anchor, cfg.max_excursion,
                              'command excursion limit reached during deceleration')
        self.command, self.velocity, self.last_time = command, velocity, now
        if paused:
            self.discard_target()
        return command.copy()

    def hold(self, now):
        """Input too old: the robot is being held at ``command``. Zero the
        velocity (resume accelerates from rest, never catches up) and restart
        the integration/observation clocks; ``last_sample_time`` is kept."""
        self.velocity = np.zeros(6)
        self.last_time = self.last_input_time = now

    def update(self, raw, actual, sample_time, now, check_tracking=True):
        """Compatibility path for callers observing and sending at one cadence."""
        self.observe(raw, actual, sample_time, now, check_tracking=check_tracking)
        return self.advance(now)

