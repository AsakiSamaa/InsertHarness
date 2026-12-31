"""Bounded bottom probes using a held tip, the current tare and the station guards."""

from copy import copy
from typing import NamedTuple

import numpy as np
from scipy.spatial.transform import Rotation

from src.control.primitives import ContactAbort, MotionStop, unit_axis
from src.control.unload import FREE_N

DOWN = unit_axis("-z")
SPEED_MM_S, LIFT_SPEED_MM_S = .2, .4
SHIFT_MM, LIFT_MM = .10, .40
STOP_N, PULL_STOP_N = 1., 2.
EPS_MM = 1e-7
MIN_HORIZONTAL_PROJECTION = 1e-6


class BottomCheck(NamedTuple):
    reason: str
    abort: dict | None
    presses: list
    releases: list
    shifts: list
    elapsed_s: float
    peak_force_N: float
    peak_axial_N: float
    peak_lateral_N: float
    peak_moment_Nm: float
    peak_tip_moment_Nm: float


def _peaks(c, s, w):
    """Keep both moments. Physical protection uses the original sensor reference."""
    return dict(peak_force_N=float(np.linalg.norm(w[:3])), peak_axial_N=abs(float(w[2])),
                peak_lateral_N=float(np.linalg.norm(w[:2])), peak_moment_Nm=float(np.linalg.norm(w[3:])),
                peak_tip_moment_Nm=float(np.linalg.norm(c.tip_moment(s, w))))


def _jaw_axis(s):
    """The measured jaw frame's local Y is the opening axis on both backends."""
    # HeldPoint translates the TCP and leaves the jaw orientation unchanged.
    axis = Rotation.from_quat(np.roll(s["tcp_quat_wxyz"], -1)).apply([0., 1., 0.])
    axis[2] = 0.
    length = float(np.linalg.norm(axis))
    if length <= MIN_HORIZONTAL_PROJECTION:
        raise ContactAbort("jaw_axis_degenerate", length, MIN_HORIZONTAL_PROJECTION)
    return axis / length


def bottom_check(c, reach_mm, *, force_limit_N=STOP_N, inside=lambda tip_mm: True, timeout_s=90.):
    """Touch twice, cancel downward target offsets and probe along the horizontal jaw axis.

    The two approaches share one maximum depth. Each release is one-way and
    stops at the original measured tip, low feedback or the travel bound.
    No attempt is made to hold a force, infer seating or recover from an abort.
    """
    if (not all(isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool) and np.isfinite(v)
                for v in (reach_mm, force_limit_N, timeout_s))
            or not 0 < reach_mm <= 5. or not 0 < force_limit_N <= STOP_N or timeout_s <= 0):
        raise ValueError("invalid bottom check force, reach or timeout")
    if c.entry_drop_mm is None or c.dt is None:
        raise MotionStop("contact control unavailable")

    presses, releases, shifts = [], [], []
    low_N = min(FREE_N, .5 * force_limit_N)
    c.touch = None
    c.phase = "seek"
    s = c.observe()
    start = float(s["time_s"])
    w = c._measure(s)
    origin = 1000 * np.asarray(s["tcp_pos_m"])
    peaks = _peaks(c, s, w)

    def result(reason, abort=None):
        return BottomCheck(reason, abort, presses, releases, shifts, float(s["time_s"] - start), **peaks)

    def held(row):
        if not row.get("holding"):
            raise MotionStop("part lost during bottom check")

    # _advance checks the new packet before returning it. Keep that very packet
    # if a local limit aborts this step, without polling a different sample.
    driver = copy(c)

    def tip():
        return 1000 * np.asarray(s["tcp_pos_m"])

    def target():
        return 1000 * np.asarray(s["target_m"])

    def guard():
        if not inside(tip()) or not inside(target()):
            raise ContactAbort("region_limit")
        elapsed = s["time_s"] - start
        if elapsed > timeout_s + 1e-9:
            raise ContactAbort("timeout", elapsed, timeout_s)
        travel = float(DOWN @ (tip() - origin))
        if travel > reach_mm + .05:
            raise ContactAbort("travel_limit", travel, reach_mm + .05)

    def stroke(row, stage, direction, distance):
        def capture(*args):
            nonlocal s, w
            packet = c.command(*args)
            held(packet)
            w = c._measure(packet)
            s = packet
            for key, value in _peaks(c, s, w).items():
                peaks[key] = max(peaks[key], value)
                row[key] = max(row[key], value)
            return s

        driver.command = capture
        axis = axes[direction]
        release = stage == "release"
        speed = LIFT_SPEED_MM_S if release else SPEED_MM_S
        begin, goal = tip(), target()
        limit = low_N if release else force_limit_N
        row.update(stage=stage, direction=direction, direction_base=axis.tolist(), start_tcp_mm=begin.tolist(),
                   start_target_mm=goal.tolist(), threshold_N=float(limit), **_peaks(c, s, w))
        commanded = 0.
        stop = "stroke_limit"
        try:
            while True:
                guard()
                if release and -w[2] >= PULL_STOP_N:
                    raise ContactAbort("pull_limit", -w[2], PULL_STOP_N)
                reached = w[2] <= limit if release else -axis @ w[:3] >= limit
                if reached:
                    stop = "threshold" if commanded else "already_loaded"
                    break
                remaining = distance - commanded
                if stage == "press":
                    # A second approach cannot acquire another reach_mm from a deeper start.
                    remaining = min(remaining, reach_mm - DOWN @ (target() - origin),
                                    reach_mm - DOWN @ (tip() - origin))
                elif release:
                    lifted = float(axis @ (tip() - begin))
                    if lifted >= LIFT_MM - EPS_MM and remaining > EPS_MM:
                        raise ContactAbort("release_limit", lifted, LIFT_MM)
                    remaining = min(remaining, axis @ (tip() - target()), LIFT_MM - lifted)
                else:
                    travel = float(axis @ (tip() - begin))
                    remaining = min(remaining, SHIFT_MM - travel)
                    if travel >= SHIFT_MM - EPS_MM and commanded < distance - EPS_MM:
                        stop = "measured_limit"
                        break
                if remaining <= EPS_MM:
                    if release:
                        if commanded >= LIFT_MM - EPS_MM and axis @ (tip() - target()) > EPS_MM:
                            raise ContactAbort("release_limit", commanded, LIFT_MM)
                        stop = "no_target_offset" if not commanded else "target_restored"
                        if commanded and commanded < distance - EPS_MM:
                            stop = "gap_closed"
                    break
                if stage == "press" and c.fast_hold and c.fast_hold(force_limit_N):
                    raise ContactAbort("axial_peak")
                elapsed = s["time_s"] - start
                if elapsed + c.dt > timeout_s + 1e-9:
                    raise ContactAbort("timeout", elapsed, timeout_s)
                length = min(speed * c.dt, remaining)
                delta = axis * length
                if not inside(tip() + delta) or not inside(target() + delta):
                    raise ContactAbort("region_limit")
                commanded += length
                driver._advance(s, delta, np.zeros(3), axis=DOWN)
                if np.linalg.norm(target() - goal - axis * commanded) > EPS_MM:
                    raise ContactAbort("target_change_unconfirmed")
        except ContactAbort as exc:
            stop = exc.info["reason"]
            raise
        finally:
            row.update(stop=stop, commanded_mm=float(commanded), measured_mm=float(axis @ (tip() - begin)),
                       end_tcp_mm=tip().tolist(), end_target_mm=target().tolist(), z_down_mm=float(-tip()[2]),
                       wrench_N_Nm=w.tolist(), normal_N=float(w[2]), side_N=float(np.linalg.norm(w[:2])),
                       resistance_N=float(-axis @ w[:3]),
                       tip_moment_Nm=c.tip_moment(s, w).tolist(),
                       threshold_reached=bool(w[2] <= limit if release else -axis @ w[:3] >= limit))
            if release:
                # A reversal into tension ends relief but is not a low-load sample.
                row["below_threshold"] = bool(abs(w[2]) <= limit)
            if stage == "press":
                row["recontacted"] = None if not releases else bool(
                    releases[-1]["below_threshold"] and commanded and row["threshold_reached"])

    held(s)
    try:
        c._reaction(s, DOWN)
        # Resolve once before any motion so both lateral probes and their
        # returns share one line, even if the feedback orientation drifts.
        jaw_y = _jaw_axis(s)
        axes = {"-z": DOWN, "+z": -DOWN, "+jaw_y": jaw_y, "-jaw_y": -jaw_y}
        for _ in range(2):
            presses.append({})
            stroke(presses[-1], "press", "-z", reach_mm)
            if not presses[-1]["threshold_reached"]:
                return result("reach_limit")
            gap = max(0., float(DOWN @ (target() - tip())))
            releases.append({})
            stroke(releases[-1], "release", "+z", min(gap, LIFT_MM))
        for direction, back in (("+jaw_y", "-jaw_y"), ("-jaw_y", "+jaw_y")):
            shifts.append(dict(return_motion=None))
            row = shifts[-1]
            stroke(row, "shift", direction, SHIFT_MM)
            if row["commanded_mm"]:
                row["return_motion"] = {}
                stroke(row["return_motion"], "return", back, row["commanded_mm"])
                if np.linalg.norm(target() - row["start_target_mm"]) > EPS_MM:
                    raise ContactAbort("return_resistance" if row["return_motion"]["threshold_reached"]
                                       else "return_limit")
        return result("completed")
    except ContactAbort as exc:
        return result(exc.info["reason"], exc.info)
