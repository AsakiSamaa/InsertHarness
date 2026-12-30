"""Measured, bounded contact release inside the controller's supervised segment.

Force and moment are relative to the same frozen jaw reference as the contact
primitive. The active TCP defines travel. This primitive never opens the hand,
re-zeros the sensor, clears a fault or implements continuous force holding.
"""
from __future__ import annotations

import math

import numpy as np

from src.control.primitives import HOLE_AXIS, MAX_FEEDBACK_GAP_S, MotionStop, unit_axis

FREE_N = .35
HOLD_N = 2.
_COORD_EPS_MM = 1e-7  # Arithmetic tolerance for subtracting command coordinates.
MODES = ("axial", "lateral", "combined")
# Keep older classifications for installations without an explicit profile.
_DEFAULTS = dict(free_force_N=FREE_N, free_moment_Nm=.04, residual_force_N=HOLD_N,
                 residual_moment_Nm=.75, speed_mm_s=.4, retreat_mm=1., extended_mm=3.,
                 return_mm=1., max_path_mm=5., timeout_s=15.,
                 relief_stroke_mm=.1, direction_deadband_N=FREE_N)


_MAXIMUM = dict(_DEFAULTS, free_force_N=5., free_moment_Nm=1., residual_force_N=10., residual_moment_Nm=2.5,
                relief_stroke_mm=_DEFAULTS["extended_mm"], direction_deadband_N=1.)


def unload_limits(overrides=None):
    """Validate station settings before any action begins."""
    result = _DEFAULTS.copy()
    if overrides is not None:
        if not isinstance(overrides, dict) or overrides.keys() - result.keys():
            raise ValueError("invalid unload_limits")
        for key, value in overrides.items():
            if type(value) not in (int, float) or not 0 < value <= _MAXIMUM[key]:
                raise ValueError(f"invalid unload_limits.{key}")
            result[key] = float(value)
    if (result["free_force_N"] > result["residual_force_N"]
            or result["free_moment_Nm"] > result["residual_moment_Nm"]
            or result["retreat_mm"] > result["extended_mm"]):
        raise ValueError("inconsistent unload_limits")
    return result


class UnloadStop(MotionStop):
    """A latched stop carries the last valid release measurements for the caller."""

    def __init__(self, message, report):
        super().__init__(message)
        report["detail"] = str(message)
        self.unload = report
        self.result = dict(unload=report, replan_required=True)


def _level(size, free, residual):
    if size is None:
        return "unknown"
    if size <= free:
        return "low_load"
    return "residual" if size <= residual else "above_limit"


def _project(delta, axis, mode):
    axial = axis * (axis @ delta)
    if mode == "axial":
        return axial
    if mode == "lateral":
        return delta - axial
    return delta


def _relief_vector(force, approach, hole, mode, deadband):
    """Project environment-on-part force without commanding deeper insertion."""
    if mode != "combined":
        selected = _project(force, approach, mode)
        if selected @ hole > 1e-12 or np.linalg.norm(selected) <= deadband:
            return np.zeros(3)
        return selected
    normal = float(-hole @ force)
    side = force + normal * hole
    if np.linalg.norm(side) <= deadband:
        side = np.zeros(3)
    return side - normal * hole if normal > deadband else side


def unload(point, load, axis, dt, *, inside=lambda tip_mm: True, mode="combined",
           limits=None, validate=None, excess=None, trigger="explicit", initial=None, prior_abort=None,
           protection_axis=HOLE_AXIS):
    """Run one bounded relief stroke, diagnostic offset cancellation, or observation.

    Explicit strokes also work after servo-off has reset the command target.
    The initial direction is frozen. No force target, reversal or retry is used.
    """
    if mode not in MODES and not (mode is None and trigger == "none"):
        raise ValueError("invalid unload mode")
    if not np.isfinite(dt) or dt <= 0 or trigger not in ("none", "diagnostic_preload", "explicit"):
        raise ValueError("invalid unload period or trigger")
    cfg = unload_limits(limits)
    axis, protection_axis = unit_axis(axis), unit_axis(protection_axis)
    step = cfg["speed_mm_s"] * dt
    max_ticks = math.ceil(cfg["timeout_s"] / dt)
    first = origin = target0 = w = tip = target = stamp0 = None
    size = moment = axial = lateral = None
    explicit = trigger == "explicit"
    deadband = cfg["direction_deadband_N"]
    fresh = False
    issued = np.zeros(3)
    path = elapsed = 0.
    ticks = 0
    initial_limits, active_limits = [], []
    abort = prior_abort

    def report(status, reason):
        delta = None if tip is None else tip - origin
        side = _project(issued, axis, "lateral")
        force_status = _level(size, cfg["free_force_N"], cfg["residual_force_N"])
        moment_status = _level(moment, cfg["free_moment_Nm"], cfg["residual_moment_Nm"])
        levels = (force_status, moment_status)
        level = next(v for v in ("unknown", "above_limit", "residual", "low_load") if v in levels)
        report_data = dict(
            mode=mode, trigger=trigger, status=status, reason=reason, end_condition=reason,
            load_level=level, force_status=force_status, moment_status=moment_status,
            abort=abort, initial_limits=initial_limits, active_limits=active_limits, limits=cfg.copy(),
            replan_required=bool(abort) or status in ("stopped", "partial"),
            steps=ticks, elapsed_s=elapsed, path_mm=path, commanded_mm=float(-axis @ issued),
            commanded_delta_mm=issued.tolist(), measured_retreat_mm=None if delta is None else float(-axis @ delta),
            lateral_yield_mm=side.tolist(), lateral_path_mm=float(np.linalg.norm(side)),
            measured_lateral_mm=None if delta is None else _project(delta, axis, "lateral").tolist(),
            before_tcp_base_mm=None if origin is None else origin.tolist(),
            after_tcp_base_mm=None if tip is None else tip.tolist(),
            target_gap_before_mm=None if origin is None else (target0 - origin).tolist(),
            target_gap_after_mm=None if tip is None else (target - tip).tolist(),
            target_restored=None if not ticks or status == "stopped" else bool(
                np.linalg.norm(target - origin) <= _COORD_EPS_MM),
            # Reaching a command coordinate alone cannot prove physical relief.
            preload_release_verified=None,
            before_wrench_N_Nm=None if first is None else first.tolist(),
            residual_wrench_N_Nm=None if w is None else w.tolist(),
            force_N=size, moment_Nm=moment, axial_N=axial, lateral_N=lateral, approach_base=axis.tolist(),
            protection_axis_base=protection_axis.tolist(),
            last_feedback_s=None if stamp0 is None else stamp0 + elapsed,
        )
        if explicit:
            after = size if fresh else None
            report_data.update(force_after_N=after, force_reduction_N=(
                None if after is None else float(np.linalg.norm(first[:3])) - after))
        return report_data

    def stop(reason, message):
        raise UnloadStop(message, report("stopped", reason))

    try:
        state = point.observe() if initial is None else initial
        while True:
            raw = np.asarray(state["wrench_world"], dtype=float)
            current = raw - load
            xyz = np.asarray(state["tcp_pos_m"], dtype=float) * 1000
            goal = np.asarray(state["target_m"], dtype=float) * 1000
            stamp = float(state["time_s"])
            if (raw.shape != (6,) or np.shape(load) != (6,) or xyz.shape != (3,) or goal.shape != (3,)
                    or not np.isfinite(np.r_[current, xyz, goal, stamp]).all() or state.get("limited", False)):
                stop("invalid_feedback", "invalid unloading feedback or tracking error")
            if stamp0 is None:
                first, origin, target0, stamp0 = current.copy(), xyz.copy(), goal.copy(), stamp
            elif not 0. < stamp - (stamp0 + elapsed) <= max(MAX_FEEDBACK_GAP_S, 2.5 * dt) + 1e-9:
                stop("stale_feedback", "non-increasing or stale unloading feedback")
            tip, target, w, elapsed = xyz, goal, current, stamp - stamp0
            size, moment = float(np.linalg.norm(w[:3])), float(np.linalg.norm(w[3:]))
            fresh = True
            axial = float(-protection_axis @ w[:3])
            lateral = float(np.linalg.norm(w[:3] + axial * protection_axis))
            # Hard protection, tracking and grasp always precede local classification.
            if validate is not None:
                validate(state)
            violations = excess(w, protection_axis) if excess is not None else []
            active_limits = [item.info["reason"] for item in violations]
            if not ticks:
                initial_limits = [item.info.copy() for item in violations]
            if violations or abort:
                abort = abort or violations[0].info.copy()
                return state, report("aborted", abort["reason"])
            if trigger == "none":
                return state, report("position", "position_retained")

            if not ticks:
                if explicit:
                    reaction = _relief_vector(w[:3], axis, protection_axis, mode, deadband)
                    amplitude = float(np.linalg.norm(reaction))
                    if amplitude <= deadband:
                        return state, report("unchanged", "no_relief_direction")
                    direction = reaction / amplitude
                    distance = cfg["relief_stroke_mm"]
                    lowest_force = size
                else:
                    correction = _project(origin - target0, axis, mode)
                    distance = float(np.linalg.norm(correction))
                    if distance <= _COORD_EPS_MM:
                        return state, report("unchanged", "no_target_offset")
                    direction = correction / distance
                budget = min(cfg["max_path_mm"], cfg["extended_mm"])
                travel_axis = protection_axis if explicit else axis
                retreat = float(-travel_axis @ direction)
                if abs(retreat) > 1e-12:
                    budget = min(budget, cfg["retreat_mm" if retreat > 0 else "return_mm"] / abs(retreat))
            elif np.linalg.norm(target - target0 - issued) > _COORD_EPS_MM:
                return state, report("partial", "target_change_unconfirmed")
            remaining = distance - path
            if explicit:
                if size > lowest_force + deadband:
                    return state, report("partial", "force_increased")
                lowest_force = min(lowest_force, size)
                if np.linalg.norm(tip - origin) > min(distance, budget) + _COORD_EPS_MM:
                    return state, report("partial", "measured_travel_limit")
                if w[:3] @ direction <= deadband:
                    return state, report("completed", "reaction_ended")
                if remaining <= _COORD_EPS_MM:
                    return state, report("completed", "stroke_executed")
                gap = remaining
            else:
                if remaining <= _COORD_EPS_MM:
                    return state, report("preload_removed", "selected_target_offset_cancelled")
                gap = float((tip - target) @ direction)
                if gap <= _COORD_EPS_MM:
                    return state, report("partial", "measured_gap_closed")
            if budget - path <= _COORD_EPS_MM:
                return state, report("partial", "travel_limit")
            if ticks >= max_ticks or elapsed + dt > cfg["timeout_s"] + 1e-9:
                return state, report("partial", "time_limit")
            length = min(step, remaining, gap, budget - path)
            move = direction * length
            if not inside(tip + move) or not inside(target + move):
                return state, report("partial", "region_limit")
            fresh = False
            state = point.command(move)
            ticks += 1
            issued += move
            path += length
    except UnloadStop:
        raise
    except (MotionStop, ValueError, TypeError, KeyError, RuntimeError, OSError, ArithmeticError) as exc:
        raise UnloadStop(str(exc), report("stopped", "controller_error")) from exc
