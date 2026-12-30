"""Active check of a suspected bottom, using only the wrist wrench and arm kinematics.

A quiet stop under load can be the floor, a wedged peg, a step or debris. This
routine presses, loads, lifts, then presses again after small sideways shifts and
tilts. A floor returns the same height every time. A wedge usually does not.
Every motion is bounded here. The verdict is a separate pure function below, so the
rule that decides can be tested and tuned without a controller.
"""

from typing import NamedTuple

import numpy as np

from src.control.primitives import SLOW_PERIOD_S, ContactAbort, MotionStop

DOWN = np.array([0.0, 0.0, -1.0])
SEAT_N, PRESS_N = 2.0, 4.0
LIFT_MM, HOP_MM = 0.40, 0.15
SHIFT_MM, TILT_MRAD = 0.10, 2.0
SHIFT_STOP_N = 1.0  # The bore wall already limits this shift.
ADVANCE_MM = 0.15  # The part went deeper, so the earlier stop was not the floor.
REPEAT_MM = 0.08
PULL_N = 1.0  # Tension while lifting. A peg resting on a floor pulls only bore friction.
PULL_STOP_N = 2.0  # Stop lifting here. The bore holds the part.
SPEED_MM_S = 0.2
SEAT_TIMEOUT_S = 8.0
DATUM_TOL_MM = 0.30  # Expected depth against a touched rim plane.
MIN_DEPTH_MM = 1.0
VISUAL_TOL_MM = 1.5  # Same for an RGB-D mouth and tip.


class Gripped(Exception):
    """Internal: the bore pulls back while lifting."""


class BottomCheck(NamedTuple):
    reason: str
    abort: dict | None
    seats: list
    lift: dict | None
    compliance_mm_N: float | None
    advance_mm: float
    elapsed_s: float


def bottom_check(c, reach_mm, *, seat_N=SEAT_N, press_N=PRESS_N, inside=lambda tip_mm: True, timeout_s=90.0):
    """Drive one ContactPrimitives (tip TCP attached). Ends back at the start pose, pressed at seat_N."""
    if not (0.4 <= seat_N < press_N <= 5.0 and 0 < reach_mm <= 5.0):
        raise ValueError("invalid bottom check force or reach")
    seats = []
    lift = None
    compliance = None
    start = c.observe()["time_s"]
    s = c.observe()
    begun = False

    def result(reason, abort=None):
        advance = max((r["z_down_mm"] - seats[0]["z_down_mm"] for r in seats if r["force_N"] == seat_N), default=0.0)
        return BottomCheck(reason, abort, seats, lift, compliance, float(advance), float(s["time_s"] - start))

    def down(row):
        return float(DOWN @ row["tcp_pos_m"]) * 1000

    def step(dx, dr=np.zeros(3)):
        nonlocal s
        s = c._advance(s, dx, dr, axis=DOWN)
        if s.get("holding") is False:
            raise MotionStop("part lost during bottom check")
        if s["time_s"] - start > timeout_s:
            raise ContactAbort("timeout", s["time_s"] - start, timeout_s)

    def seat(stage, target):
        """Regulate the axial load. Record the height once load and height are both steady."""
        c.phase = "feed"
        # The slow loop has 50 ms of delay per step, so it needs a lower gain on stiff parts.
        gain = 0.04 if c.dt == SLOW_PERIOD_S else 0.10
        since, origin, window = s["time_s"], down(s), []
        while True:
            w = s["wrench_world"] - c.load
            normal = float(-DOWN @ w[:3])
            z = down(s)
            if seats and z - seats[0]["z_down_mm"] > ADVANCE_MM + (0.0 if compliance is None else 2 * compliance):
                seats.append(row(stage, target, z, w))
                return False
            if z - origin > reach_mm:
                raise ContactAbort("lost_support", z - origin, reach_mm)
            window.append((s["time_s"], z, normal))
            window = [v for v in window if v[0] >= s["time_s"] - 0.30]
            t, heights, loads = np.array(window).T
            if (t[-1] - t[0] >= 0.25 and len(t) >= 5 and np.all(abs(loads - target) <= max(0.25, 0.12 * target))
                    and np.ptp(heights) <= 0.02):
                seats.append(row(stage, target, float(np.median(heights)), w))
                return True
            if s["time_s"] - since > SEAT_TIMEOUT_S:
                raise ContactAbort("unsteady_seat", float(np.ptp(loads)), 0.25)
            step(DOWN * c.dt * float(np.clip(gain * (target - normal), -SPEED_MM_S, SPEED_MM_S)))

    def row(stage, target, z, w):
        moment = c.tip_moment(s, w)
        return dict(stage=stage, force_N=float(target), z_down_mm=float(z), normal_N=float(-DOWN @ w[:3]),
                    side_N=float(np.linalg.norm(w[:2])), tip_bending_Nmm=float(1000 * np.linalg.norm(moment[:2])))

    def raise_tip(distance, speed=0.4):
        """Lift against friction. Returns the largest tension."""
        pull, moved = 0.0, 0.0
        while moved < distance - 1e-9:
            d = min(speed * c.dt, distance - moved)
            step(-DOWN * d)
            moved += d
            pull = max(pull, float(DOWN @ (s["wrench_world"] - c.load)[:3]))
            if pull > PULL_STOP_N:
                raise Gripped
        return pull

    def shift(axis, amount):
        """Move sideways until the distance or the wall. Return what was commanded."""
        moved = 0.0
        while moved < abs(amount) - 1e-9:
            d = np.sign(amount) * min(SPEED_MM_S * c.dt, abs(amount) - moved)
            side = float(axis @ (s["wrench_world"] - c.load)[:3]) * np.sign(amount)
            if -side > SHIFT_STOP_N or not inside(s["tcp_pos_m"] * 1000 + axis * d):
                break
            step(axis * d)
            moved += abs(d)
        return float(np.sign(amount) * moved)

    def tilt(axis, mrad):
        deg = np.rad2deg(mrad / 1000)
        n = max(1, int(np.ceil(abs(deg) / (0.5 * c.dt))))
        for _ in range(n):
            step(np.zeros(3), axis * deg / n)

    try:
        touch = c.move_until_contact("-z", SPEED_MM_S, min(1.0, seat_N), reach_mm)
        if not touch.contacted:
            return result(touch.reason or "no_support_within_reach", touch.abort)
        s = c.observe()
        begun = True
        if not seat("seat", seat_N):
            return result("advanced")
        first = seats[0]
        if not seat("press", press_N):
            return result("advanced")
        extra = seats[-1]["normal_N"] - first["normal_N"]
        compliance = max(0.0, (seats[-1]["z_down_mm"] - first["z_down_mm"]) / extra) if extra > 0.5 else None
        lift = dict(distance_mm=LIFT_MM, peak_tension_N=None)
        lift["peak_tension_N"] = raise_tip(LIFT_MM)
        if not seat("reseat", seat_N):
            return result("advanced")
        x, y = np.eye(3)[:2]
        for name, axis in (("x", x), ("y", y)):
            for sign in (1, -1):
                raise_tip(HOP_MM)
                moved = shift(axis, sign * SHIFT_MM)
                deeper = not seat(f"shift_{'+' if sign > 0 else '-'}{name}", seat_N)
                seats[-1]["shift_mm"] = moved
                if deeper:
                    return result("advanced")
                raise_tip(HOP_MM)
                shift(axis, -moved)
        for name, axis in (("rx", x), ("ry", y)):
            for sign in (1, -1):
                raise_tip(HOP_MM)
                tilt(axis, sign * TILT_MRAD)
                deeper = not seat(f"tilt_{'+' if sign > 0 else '-'}{name}", seat_N)
                if deeper:
                    return result("advanced")
                raise_tip(HOP_MM)
                tilt(axis, -sign * TILT_MRAD)
        if not seat("final", seat_N):
            return result("advanced")
        return result("completed")
    except Gripped:
        lift = dict(lift, peak_tension_N=float(DOWN @ (s["wrench_world"] - c.load)[:3]))
        return result("gripped")
    except ContactAbort as exc:
        return result(exc.info["reason"] if begun else "aborted_before_seat", exc.info)


def bottom_verdict(check, *, depth_mm=None, expected_mm=None, datum=None, max_compliance_mm_N=None):
    """Decide from recorded measurements only. datum is "contact", "visual" or None.

    seated_confirmed needs all three: a repeatable support, a rim plane touched with this
    grasp, and a known hole depth that agrees. Fewer sources give floor_like at most.
    bound_at_depth means the depth is right but the part is still wedged by tilt.
    """
    rows = [r for r in check["seats"] if r["force_N"] == check["seats"][0]["force_N"]] if check["seats"] else []
    heights = np.array([r["z_down_mm"] for r in rows])
    spread = float(np.ptp(heights)) if len(heights) else None
    tension = (check["lift"] or {}).get("peak_tension_N")
    compliance = check["compliance_mm_N"]
    tolerance = {"contact": DATUM_TOL_MM, "visual": VISUAL_TOL_MM}.get(datum)
    error = None if None in (depth_mm, expected_mm, tolerance) else float(depth_mm - expected_mm)
    reasons = []
    # Any flat surface repeats well. Below the rim plane is the first thing to establish.
    if depth_mm is not None and depth_mm < max(MIN_DEPTH_MM, tolerance or 0.0):
        verdict, reasons = "not_inserted", ["support_at_rim_height"]
    elif check["reason"] == "advanced":
        verdict, reasons = "false_floor", ["moved_deeper_when_disturbed"]
    elif check["reason"] == "gripped":
        # At full depth a slightly tilted peg rests on one edge and still binds on the wall.
        at_depth = error is not None and datum == "contact" and abs(error) <= tolerance
        verdict, reasons = "bound_at_depth" if at_depth else "jam", ["part_grips_the_bore_on_lift"]
    elif check["reason"] != "completed":
        verdict, reasons = "inconclusive", [check["reason"]]
    else:
        if spread > REPEAT_MM:
            reasons.append("height_not_repeatable")
        if tension is not None and tension > PULL_N:
            reasons.append("part_grips_the_bore_on_lift")
        if max_compliance_mm_N is not None and compliance is not None and compliance > max_compliance_mm_N:
            reasons.append("support_too_soft")
        if reasons:
            verdict = "jam"
        elif error is not None and error < -tolerance:
            verdict, reasons = "false_floor", ["repeatable_support_above_expected_depth"]
        elif error is not None and error > tolerance:
            verdict, reasons = "inconclusive", ["deeper_than_expected_check_datum_or_grasp"]
        elif error is not None and datum == "contact":
            verdict, reasons = "seated_confirmed", ["repeatable_support_at_expected_depth"]
        else:
            verdict = "floor_like"
            reasons = ["repeatable_support", "no_contact_datum" if datum != "contact" else "unknown_hole_depth"]
    return dict(verdict=verdict, reasons=reasons, depth_mm=depth_mm, expected_depth_mm=expected_mm,
                depth_error_mm=error, depth_tolerance_mm=tolerance, datum=datum, repeat_spread_mm=spread,
                compliance_mm_N=compliance, compliance_limit_mm_N=max_compliance_mm_N,
                lift_tension_N=tension, completed_seats=len(rows))
