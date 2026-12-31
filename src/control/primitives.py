"""Force-guided primitives. Vectors use base axes. Distances mm, angles deg, time s."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import NamedTuple

import numpy as np

MIN_AXIAL_N, MAX_AXIAL_N = 0.4, 5.0
MAX_RADIUS_MM, MAX_TILT_DEG = 4.0, 3.0
DEFAULT_RADIUS_MM, DEFAULT_TILT_DEG = 0.5, 0.1
SLOW_PERIOD_S = 0.050
SLOW_PROBE_MM_S = 0.2
# Tip error left by the RGB-D shaft fit. Inside it a stop cannot be called a jam.
NEAR_TARGET_MM = 1.5
ALIGN_MIN_DEPTH_MM, ALIGN_DEADBAND_NMM, ALIGN_PATIENCE_S = 1.0, 4.0, 8.0
CONTACT_LIMITS = {"force_N": 10.0, "moment_Nm": 2.0, "lateral_N": 5.0}
MAX_CONTACT_LIMITS = {"force_N": 50.0, "moment_Nm": 5.0, "lateral_N": 30.0}
LEGACY_CONTACT_LIMITS = {"force_N": 6.0, "moment_Nm": 0.75, "lateral_N": 2.5}
# The upright fixture defines insertion along base -Z, independently of seek direction.
HOLE_AXIS = (0., 0., -1.)


def contact_limits(overrides=None, *, legacy=False, workpiece=None):
    """Local tared-wrench limits. A part can only tighten the station profile."""
    limits = CONTACT_LIMITS.copy()
    if overrides is not None:
        if not isinstance(overrides, dict) or overrides.keys() - limits.keys():
            raise ValueError("invalid contact_limits")
        for name, value in overrides.items():
            if type(value) not in (float, int) or not 0 < value <= MAX_CONTACT_LIMITS[name]:
                raise ValueError(f"invalid contact_limits.{name} (maximum {MAX_CONTACT_LIMITS[name]})")
            limits[name] = float(value)
    if legacy:
        for name, value in LEGACY_CONTACT_LIMITS.items():
            limits[name] = min(limits[name], value)
    if workpiece is not None:
        if not isinstance(workpiece, dict) or workpiece.keys() - limits.keys():
            raise ValueError("invalid workpiece contact_limits")
        for name, value in workpiece.items():
            if type(value) not in (float, int) or not 0 < value <= np.finfo(float).max:
                raise ValueError(f"invalid workpiece contact_limits.{name}")
            limits[name] = min(limits[name], float(value))
    return limits


def search_limits(m):
    """Caps on agent requests. Explicit zero disables that axis."""
    limits = []
    for key, default, maximum in (
        ("max_radius_mm", DEFAULT_RADIUS_MM, MAX_RADIUS_MM),
        ("max_tilt_deg", DEFAULT_TILT_DEG, MAX_TILT_DEG),
    ):
        value = m.get(key)
        if value is None:
            value = default
        if type(value) not in (int, float) or not 0 <= value <= maximum:
            raise ValueError(f"invalid motion.{key}")
        limits.append(value)
    return tuple(limits)


class MotionStop(RuntimeError):
    """Stop the motion session. No automatic retry after a guard trips."""


class ContactAbort(MotionStop):
    """End one contact action at a local limit. The session and the grasp stay alive.

    Each skill handles this within its supervised segment, applies its end policy
    and returns the reason. An uncaught abort remains a hard stop. Station limits,
    lost feedback or a lost grasp never use this class.
    """

    def __init__(self, reason, value=None, limit=None):
        self.info = dict(reason=reason, value=None if value is None else float(value),
                         limit=None if limit is None else float(limit))
        super().__init__(reason if value is None else f"{reason} ({value:.3g}, limit {limit:.3g})")


# A late packet delays the next increment. It does not enlarge it. The bound equals
# the age already accepted by the commissioned 20 Hz profile, independent of the rate.
MAX_FEEDBACK_GAP_S = 0.100


class Contact(NamedTuple):
    contacted: bool
    contact_pose: dict | None
    wrench: np.ndarray
    reason: str | None = None
    abort: dict | None = None


class Insertion(NamedTuple):
    success: bool
    inserted_depth: float
    force_trace_summary: dict


@dataclass(frozen=True)
class Compliance:
    radius: float = DEFAULT_RADIUS_MM
    pitch: float = 0.08
    tilt_deg: float = 0.0
    scan_mm_s: float = 0.6
    feed_mm_s: float = 1.0
    axial_damping: float = 0.60
    lateral_stiffness: float = 35.0
    lateral_damping: float = 2.0
    timeout_s: float = 55.0
    # Closed-loop tilt relief about the tip after entry. Zero leaves the attitude alone.
    align_deg: float = 0.0
    align_gain: float = 0.1  # mrad/s for each N mm of bending moment at the tip
    align_deg_s: float = 0.5

    def __post_init__(self):
        ranges = {
            "radius": (0, MAX_RADIUS_MM),
            "pitch": (0.02, 0.5),
            "tilt_deg": (0, MAX_TILT_DEG),
            "scan_mm_s": (0.05, 2),
            "feed_mm_s": (0.1, 1.6),
            "axial_damping": (0.4, 3),
            "lateral_stiffness": (8, 60),
            "lateral_damping": (1, 8),
            "timeout_s": (1, 120),
            "align_deg": (0, MAX_TILT_DEG),
            "align_gain": (0.01, 0.5),
            "align_deg_s": (0.05, 1.5),
        }
        for key, value in asdict(self).items():
            lo, hi = ranges[key]
            if type(value) not in (float, int) or not lo <= value <= hi:
                raise ValueError(f"{key} must be in [{lo}, {hi}]")


def unit_axis(axis):
    if isinstance(axis, str):
        if axis not in ("+x", "-x", "+y", "-y", "+z", "-z"):
            raise ValueError("use a signed base axis or a unit direction")
        return (1 if axis[0] == "+" else -1) * np.eye(3)["xyz".index(axis[1])]
    v = np.asarray(axis, dtype=float)
    if v.shape != (3,) or not np.isfinite(v).all() or not 0.999 <= np.linalg.norm(v) <= 1.001:
        raise ValueError("invalid unit axis")
    return v / np.linalg.norm(v)


def basis(a):
    u = np.eye(3)[np.argmin(abs(a))]
    u -= a * (a @ u)
    u /= np.linalg.norm(u)
    return np.array([u, np.cross(u, a)])


def insertion_start(depth, limit, pattern, resume):
    """Share the same mouth-relative start check in preview and at the first servo packet."""
    if resume and depth > 0:
        if pattern != "none" or depth >= limit:
            raise ValueError("resume straight inside the remaining insertion travel")
        return True
    if not -6 <= depth <= min(2.5, limit * 0.45):
        raise ValueError("start outside guarded insertion range")
    return False


class _Scan:
    """Arc-length limited spiral, or a slowly expanding rocking raster."""

    def __init__(self, p, pattern):
        self.p = p
        self.pattern = pattern
        self.theta = 0.0
        self.radius = 0.0
        self.finished = pattern == "none" or p.radius == 0

    def next(self, dt):
        p = self.p
        b = p.pitch / (2 * np.pi)
        # Integrate with short angular steps near the centre.
        remaining = dt * p.scan_mm_s
        while remaining > 1e-10 and not self.finished:
            dtheta = min(0.10, remaining / np.hypot(self.radius, b))
            self.theta += dtheta
            remaining -= dtheta * np.hypot(self.radius, b)
            self.radius = min(p.radius, b * self.theta)
            self.finished = self.radius >= p.radius
        phase = self.theta
        if self.pattern == "wiggle":
            xy = self.radius * np.array([np.sin(phase), 0.5 * np.sin(2 * phase)])
        else:
            xy = self.radius * np.array([np.cos(phase), np.sin(phase)])
        return xy


class ContactPrimitives:
    """The caller supplies a fresh robot observation and one paced incremental command."""

    max_depth_mm = 25.0
    max_seek_mm = 30.0

    def __init__(self, observe, command, *, period_s=0.01, entry_drop_mm=0.065, station_rates=False,
                 limits=None, protection_axis=HOLE_AXIS):
        if not (period_s is None and entry_drop_mm is None) and not (
            type(period_s) in (int, float)
            and (0.004 <= period_s <= 0.025 or period_s == SLOW_PERIOD_S)
        ):
            raise ValueError("contact controller requires a measured 4 to 25 ms or 50 ms period")
        if entry_drop_mm is not None and not 0.04 <= entry_drop_mm <= 0.5:
            raise ValueError("invalid drop threshold")
        self.entry_drop_mm = entry_drop_mm
        self.limits = contact_limits(limits)
        self.protection_axis = unit_axis(protection_axis)
        self.phase = "seek"
        self.station_rates = station_rates
        # The insertion workcell keeps its V6 physical rates at either servo period.
        self.station_limits = station_rates or period_s == SLOW_PERIOD_S
        self.fast_hold = None
        self.dt = period_s
        self.observe = observe
        self.command = command
        self.load = np.zeros(6)
        self.mouth_mm = None
        self.tilt_offset = np.zeros(3)
        self.touch = None
        self.near_target_mm = NEAR_TARGET_MM
        self.max_gap_s = None if period_s is None else max(2.5 * period_s, MAX_FEEDBACK_GAP_S)

    def compliance(self, params):
        p = params if isinstance(params, Compliance) else Compliance(**params)
        if self.station_limits:
            # Limit displacement per fresh packet. Re-sample before the next increment.
            p = replace(p, scan_mm_s=min(p.scan_mm_s, 0.2),
                        feed_mm_s=p.feed_mm_s if self.station_rates else min(p.feed_mm_s, 0.4))
        return p

    def _measure(self, s):
        """Tared wrench of a valid sample. Invalid feedback stops motion."""
        raw = np.asarray(s["wrench_world"])
        if (
            raw.shape != (6,)
            or np.shape(s["tcp_pos_m"]) != (3,)
            or np.shape(s["target_m"]) != (3,)
            or np.shape(s["tcp_quat_wxyz"]) != (4,)
            or abs(np.linalg.norm(s["tcp_quat_wxyz"]) - 1) > 0.01
        ):
            raise MotionStop("invalid robot state dimensions or orientation")
        w = raw - self.load
        if (
            w.shape != (6,)
            or not np.isfinite(w).all()
            or s["limited"]
            or not np.isfinite(
                np.r_[s["time_s"], s["tcp_pos_m"], s["target_m"], s["tcp_quat_wxyz"]]
            ).all()
        ):
            raise MotionStop("invalid measurement or tracking error")
        return w

    def excess(self, w, axis=None):
        """First local limit exceeded by this wrench, or None. The caller ends its action."""
        violations = self.excesses(w, axis)
        return violations[0] if violations else None

    def hole_load(self, w):
        """Signed compression and transverse magnitude in the fixed fixture frame."""
        axial = float(-self.protection_axis @ w[:3])
        return axial, float(np.linalg.norm(w[:3] + axial * self.protection_axis))

    def excesses(self, w, axis=None):
        """The optional motion axis never changes the physical protection frame."""
        force, moment = np.linalg.norm(w[:3]), np.linalg.norm(w[3:])
        rows = [("force_limit", force, self.limits["force_N"]),
                ("moment_limit", moment, self.limits["moment_Nm"]),
                ("lateral_limit", self.hole_load(w)[1], self.limits["lateral_N"])]
        return [ContactAbort(reason, value, limit) for reason, value, limit in rows if value > limit]

    def _reaction(self, s, axis=None):
        w = self._measure(s)
        abort = self.excess(w, axis)
        if abort is not None:
            raise abort
        return w

    def _step(self, s, dx, dr=None):
        """One command and its fresh sample. Local limits are left to the caller."""
        new = self.command(dx) if dr is None else self.command(dx, dr)
        if not 0 < new["time_s"] - s["time_s"] <= self.max_gap_s:
            raise MotionStop("non-increasing or stale robot feedback")
        self._measure(new)
        return new

    def _advance(self, s, dx, dr=None, axis=None):
        self._reaction(s, axis)
        new = self._step(s, dx, dr)
        self._reaction(new, axis)
        return new

    @staticmethod
    def tip_moment(s, w):
        """Shift the tared moment from the measured TCP to the held tip, in N m."""
        lever = s.get("tip_lever_m")
        return w[3:] if lever is None else w[3:] - np.cross(lever, w[:3])

    def move_until_contact(self, axis, speed, force_limit, max_dist):
        """Stop advancing on the first load crossing. Confirm on distinct samples."""
        self.phase = "seek"
        if self.entry_drop_mm is None:
            raise MotionStop("contact control unavailable")
        a = unit_axis(axis)
        if not (
            0.05 <= speed <= 2 and MIN_AXIAL_N <= force_limit <= MAX_AXIAL_N and 0 < max_dist <= self.max_seek_mm
        ):
            raise ValueError("invalid probe speed, force or distance")
        if self.dt == SLOW_PERIOD_S and not self.station_rates:
            speed = min(speed, SLOW_PROBE_MM_S)
        timeout_s = 2 * max_dist / speed + 1
        if not self.station_rates:
            timeout_s = min(60, timeout_s)
        s = self.observe()
        self.touch = None
        origin = np.array(s["tcp_pos_m"]) * 1000
        start = s["time_s"]
        commanded = 0.0
        contact_since = None
        settle = None
        while True:
            w = self._measure(s)
            travel = (s["tcp_pos_m"] * 1000 - origin) @ a
            abort = self.excess(w, a)
            if abort is None and travel > max_dist + 0.05:
                abort = ContactAbort("travel_limit", travel, max_dist + 0.05)
            if abort is not None:
                return Contact(False, None, w.copy(), abort.info["reason"], abort.info)
            if -w[:3] @ a >= force_limit:
                if contact_since is None:
                    contact_since = s["time_s"]
                if s["time_s"] - contact_since >= 0.019:
                    self.touch = (a.copy(), s["tcp_pos_m"].copy() * 1000)
                    return Contact(
                        True, {k: s[k].copy() for k in ("tcp_pos_m", "tcp_quat_wxyz")}, w.copy()
                    )
                step = 0.0
            else:
                contact_since = None
                step = min(speed * self.dt, max_dist - commanded)
                if step > 0 and self.fast_hold and self.fast_hold(force_limit):
                    step = 0.0  # A sub-cycle peak cannot by itself confirm contact.
            if commanded >= max_dist - 1e-8:
                if settle is None:
                    settle = s["time_s"]
                if s["time_s"] - settle > 0.15:
                    return Contact(False, None, w.copy())
            if s["time_s"] - start > timeout_s:
                return Contact(False, None, w.copy(), "timeout",
                               ContactAbort("timeout", s["time_s"] - start, timeout_s).info)
            s = self._step(s, step * a)
            commanded += step

    def guarded_insert(
        self, axis, f_down, compliance_params, search_pattern, z_target, *, travel_limit_mm=None, resume=False
    ):
        """Velocity feed with passive resistance limits and measured depth evidence.

        f_down is the axial resistance at which forward motion stops. It is
        never a request to restore pressure. A travel bound cannot prove seating.
        """
        from src.control.bottom_contact import BottomContact, FeedWindow

        if self.entry_drop_mm is None:
            raise MotionStop("contact control unavailable")
        p = self.compliance(compliance_params)
        unknown = z_target is None
        if unknown:
            if (
                type(travel_limit_mm) not in (float, int)
                or not 3 <= travel_limit_mm <= self.max_depth_mm
                or self.mouth_mm is None
            ):
                raise ValueError("unknown depth requires a measured mouth and a travel bound")
        detector = BottomContact(period_s=self.dt)
        limit = travel_limit_mm if unknown else z_target
        if not MIN_AXIAL_N <= f_down <= MAX_AXIAL_N or not 0.5 <= limit <= self.max_depth_mm:
            raise ValueError(f"force must be 0.4 to 5.0 N, target depth 0.5 to {self.max_depth_mm:g} mm")
        if search_pattern not in ("spiral", "wiggle", "none"):
            raise ValueError("unknown search pattern")
        a = unit_axis(axis)
        uv = basis(a)
        s = self.observe()
        start = s["time_s"]
        origin = s["tcp_pos_m"] * 1000
        plane = origin if self.mouth_mm is None else np.array(self.mouth_mm, dtype=float)
        surface_window = min(2.5, limit * 0.45)
        touch = self.touch
        self.touch = None
        if touch is not None:
            if not np.allclose(a, touch[0]) or np.linalg.norm(origin - touch[1]) > 0.25:
                raise ValueError("probe no longer matches the approach")
        initial = float(a @ (origin - plane))
        resumed = insertion_start(initial, limit, search_pattern, resume)
        center = s["target_m"] * 1000
        scan = _Scan(p, search_pattern)
        xy = np.zeros(2)
        tilt = np.zeros(2)
        velocity = np.zeros(2)
        peak_normal = peak_side = peak_torque = total = 0.0
        entry_depth = min(self.entry_drop_mm, limit * 0.20)
        searching = False
        search_start_depth = None
        entered = resumed
        first_touch = None
        stall_at = None
        stable = None
        stop_window = None
        samples = 0
        dt = self.dt
        slow = self.station_limits
        search_samples = 0
        measured_sweep = 0.0
        entry_at = None
        abort = None
        bend_peak = 0.0
        align_active = align_saturated = False
        turned_at = None  # Last time the attitude really moved, not a single deadband crossing.
        turn_ref = np.zeros(2)
        align_since, align_depth = None, -np.inf
        evidence = getattr(self, "evidence", None)
        self.phase = "feed"
        while True:
            w = self._measure(s)
            normal = float(-a @ w[:3])
            lateral = uv @ w[:3]
            side = float(np.linalg.norm(lateral))
            peak_normal = max(peak_normal, normal)
            peak_side = max(peak_side, side)
            moment = float(np.linalg.norm(w[3:]))
            peak_torque = max(peak_torque, moment)
            total += normal
            samples += 1
            now = s["time_s"]
            tcp = s["tcp_pos_m"] * 1000
            depth = float((tcp - plane) @ a)
            target = s["target_m"] * 1000
            if searching and search_samples:
                measured_sweep = max(measured_sweep, float(np.linalg.norm(uv @ (tcp - origin))))
            bend = 1000 * (uv @ self.tip_moment(s, w))
            bending = float(np.linalg.norm(bend))
            bend_peak = max(bend_peak, bending)
            abort = self.excess(w, a)
            envelope = max(np.linalg.norm(uv @ (tcp - origin)), np.linalg.norm(uv @ (target - center)))
            if abort is None and envelope > p.radius + 0.4:
                abort = ContactAbort("search_envelope", envelope, p.radius + 0.4)
            if abort is not None:
                reason = abort.info["reason"]
                break
            if unknown:
                travel = max((tcp - plane) @ a, (target - plane) @ a)
                if travel >= limit:
                    reason = "travel_limit"
                    break
            elif (
                depth > z_target + 0.45
                or (tcp - origin) @ a > z_target + 6.5
                or (target - center) @ a > z_target + 6.5
            ):
                reason = "past_target"
                break
            if now - start >= p.timeout_s:
                reason = "timeout"
                break
            # Before the first force evidence, visual Z is only a rough prior.
            # Free travel beyond the allowed surface uncertainty means that
            # a later force rise must not initiate a lateral rim search.
            if depth > surface_window and not searching:
                entered = True
            loaded = normal >= 0.45 * f_down
            if loaded and first_touch is None:
                first_touch = depth
            if not entered and not searching and loaded:
                if abs(depth) > surface_window:
                    reason = "unexpected_surface"
                    break
                # Entry uses the drop since contact. All absolute depths retain the selected zero.
                search_start_depth = depth
                searching = True
            if searching and depth - search_start_depth > entry_depth:
                entered = True
                searching = False
                # Drop the scan target. Under friction it can be well ahead of
                # the measured tip. Preserve the attained XY and relieve the load.
                xy = uv @ (tcp - origin)
                velocity[:] = 0.0
                stable = stall_at = None
            # The first touch starts a bounded sweep. A drop in force alone
            # neither suspends it nor proves entry. Entry requires measured travel.
            if searching and not scan.finished:
                xy = scan.next(dt)
                search_samples += 1
            if entered and entry_at is None:
                entry_at = depth
            if evidence is not None:
                evidence.phase = (
                    "insert" if entered else ("search" if search_samples else "contact")
                )
                evidence.last_contact = {
                    "time_s": now,
                    "depth_mm": depth,
                    "axial_delta_N": normal,
                    "lateral_N": side,
                    "search_radius_mm": scan.radius,
                    "measured_sweep_mm": measured_sweep,
                    "entered": entered,
                    "search_samples": search_samples,
                }
            if searching:
                goal_tilt = p.tilt_deg * np.array([np.sin(scan.theta), np.cos(scan.theta)])
            else:
                goal_tilt = np.zeros(2)
            correction = goal_tilt - tilt
            dr = correction * min(
                1.0, dt * (0.2 if slow else 0.8) / max(1e-10, np.linalg.norm(correction))
            )
            was_turning, align_active = align_active, False
            if p.align_deg and entered and not searching:
                # Yield along the measured bending moment about the tip. A passive contact
                # opposes motion, so this never needs a guessed correction sign.
                dr = np.zeros(2)
                if depth >= ALIGN_MIN_DEPTH_MM and bending > ALIGN_DEADBAND_NMM * (0.6 if was_turning else 1.0) and normal > 0.15 * f_down:
                    rate = np.rad2deg(p.align_gain * bend / 1000)
                    rate *= min(1.0, p.align_deg_s / max(1e-10, np.linalg.norm(rate)))
                    goal = tilt + rate * dt
                    size = np.linalg.norm(goal)
                    align_saturated = size > p.align_deg
                    dr = goal * min(1.0, p.align_deg / max(size, 1e-10)) - tilt
                    align_active = bool(np.linalg.norm(dr) > 0.02 * dt)
            if p.align_deg and np.linalg.norm(tilt - turn_ref) > 0.02:
                turned_at, turn_ref = now, tilt.copy()
            turning = align_active or (turned_at is not None and now - turned_at < 0.5)
            if not turning:
                align_since, align_depth = None, -np.inf

            stopped = detector.update(
                time_s=now,
                depth_mm=depth,
                entered=entered,
                searching=searching,
                axial_N=normal,
                lateral_N=side,
                moment_Nm=moment,
                turning=turning or (not p.align_deg and np.linalg.norm(tilt) > 0.03),
                setpoint_N=f_down,
            )
            # Near the target a quiet stop alone cannot distinguish a jam from seating.
            if stopped and (unknown or z_target - self.near_target_mm <= depth < z_target - 0.35):
                reason = "bottom_candidate"
                condition, stop_window = "quiet_stop", detector.window
                break
            if loaded and (entered or scan.finished):
                if stall_at is None:
                    stall_at = FeedWindow(now, depth)
                if (
                    not unknown
                    and entered
                    and depth >= z_target - 0.35
                    and (np.linalg.norm(tilt) < 0.01 or (p.align_deg and not turning))
                    and side < 0.45
                    and normal <= 1.6 * f_down
                ):
                    if stable is None or abs(depth - stable.start_depth_mm) > 0.06:
                        stable = FeedWindow(now, depth)
                    stable.record(normal, side, moment)
                    if now - stable.start_s >= 0.16:
                        reason = "seated"
                        condition, stop_window = "target_window", stable
                        break
                else:
                    stable = None
                if depth - stall_at.start_depth_mm > 0.03:
                    stall_at = FeedWindow(now, depth)
                patience = 0.65 if not unknown and depth >= z_target - 0.35 else 0.32
                if turning:
                    # Turning under load may free the part. Judge the stop only after it ends.
                    align_since = now if align_since is None else align_since
                    if depth - align_depth > 0.03:
                        align_since, align_depth = now, depth
                    if now - align_since <= ALIGN_PATIENCE_S:
                        stall_at = FeedWindow(now, depth)
                elif detector.pending:
                    patience = max(patience, 1.0)  # Let the quiet-stop window finish first.
                stall_at.record(normal, side, moment)
                if now - stall_at.start_s > patience:
                    reason = "jam" if entered else "search_exhausted"
                    if entered and not unknown and depth >= z_target - self.near_target_mm:
                        reason = "bottom_candidate"
                        condition, stop_window = "near_target_stall", stall_at
                    elif entered:
                        condition, stop_window = "advance_stall", stall_at
                    break
            else:
                stable = stall_at = None
            if entered and ((not loaded and depth < limit - 0.5) or side > 0.15):
                # Integrate sustained wall forces to shift the virtual spring centre.
                xy += dt * lateral / p.lateral_damping
                xy *= min(1.0, (p.radius + 0.25) / max(1e-9, np.linalg.norm(xy)))
            error = xy - uv @ (target - center)
            request = (lateral + p.lateral_stiffness * error) / p.lateral_damping
            velocity += min(1.0, dt * 40) * (request - velocity)
            velocity *= min(1.0, (0.3 if slow else 2.0) / max(1e-10, np.linalg.norm(velocity)))
            # Slow down before the expected blind floor.
            feed_limit = min(p.feed_mm_s, 0.30) if depth >= limit - 0.50 else p.feed_mm_s
            if unknown and (not self.station_rates or normal > 0.15 * f_down):
                # Slow on rising load even before the full contact threshold.
                feed_limit = min(feed_limit, 0.30 if normal > 0.15 * f_down else 0.60)
            self.phase = "spiral" if searching and not scan.finished else "feed"
            if slow and (searching or loaded):
                feed_limit = min(feed_limit, 0.2)
            # One rule at the rim and in the bore. High resistance can only
            # slow or pause the stroke. Lateral compliance remains active.
            feed = feed_limit
            if normal >= f_down:
                feed = 0.
            elif normal >= .8 * f_down:
                feed = min(feed_limit, .1)
            if unknown:
                feed = min(feed, (limit - travel) / dt)
            if feed > 0 and not loaded and not searching and self.fast_hold and self.fast_hold(0.45 * f_down):
                feed = 0.0
            s = self._step(s, dt * (feed * a + velocity @ uv), dr @ uv)
            tilt += dr
            self.tilt_offset = tilt @ uv
        # A quiet-stop pulse can precede a different stop. Report only the
        # window that actually ended the feed, using its own start and extrema.
        observation = None
        if stop_window is not None:
            observation = dict(
                condition=condition, time_s=now, depth_mm=depth,
                target_gap_mm=None if unknown else z_target - depth,
                axial_N=normal, lateral_N=side, moment_Nm=moment,
                window_s=now - stop_window.start_s, window_samples=stop_window.samples,
                window_start_depth_mm=stop_window.start_depth_mm,
                depth_change_mm=depth - stop_window.start_depth_mm,
                axial_min_N=stop_window.axial_min_N, axial_max_N=stop_window.axial_max_N,
                lateral_peak_N=stop_window.lateral_peak_N, moment_peak_Nm=stop_window.moment_peak_Nm,
            )
        return Insertion(
            reason == "seated",
            depth,
            {
                "reason": reason,
                "resumed": resumed,
                "force_reference": "delta_from_frozen_load",
                "target_depth_mm": z_target,
                "travel_limit_mm": travel_limit_mm,
                "bottom_evidence": detector.summary(),
                "stop_observation": observation,
                "abort": None if abort is None else abort.info,
                "peak_tip_bending_nmm": bend_peak,
                "final_tip_bending_nmm": bending,
                "align_limit_deg": p.align_deg,
                "align_saturated": bool(align_saturated),
                "samples": samples,
                "elapsed_s": now - start,
                "feed_mm_s": p.feed_mm_s,
                "timeout_s": p.timeout_s,
                "first_contact_mm": first_touch,
                "pattern": search_pattern,
                "search_started": bool(search_samples),
                "search_samples": search_samples,
                "measured_sweep_mm": measured_sweep,
                "entry_depth_mm": entry_at,
                "feed_after_entry_mm": depth - entry_at if entry_at is not None else None,
                "requested_radius_mm": p.radius,
                "axial_control": "passive_feed",
                "axial_resistance_N": f_down,
                "peak_axial_n": peak_normal,
                "mean_axial_n": total / samples,
                "peak_lateral_n": peak_side,
                "peak_moment_nm": peak_torque,
                "radius_mm": scan.radius,
                "entered": entered,
                "final_offset_mm": uv @ (tcp - origin),
                "tilt_deg": tilt.copy(),
            },
        )
