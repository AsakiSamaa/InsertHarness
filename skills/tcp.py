"""Local force references and the station's paced contact primitives."""
import time
from contextlib import closing, contextmanager, nullcontext
from dataclasses import replace
from threading import Lock

import numpy as np
from src.control.adaptive import HeldPoint, check_free, free_gaps_ok
from src.vision.capture import ObservationUnavailable, require_capture
from src.vision.circle_fit import measure_circle, project_box
from src.vision.hole_depth import measure_hole_depth
from src.control.primitives import (
    CONTACT_LIMITS, MAX_AXIAL_N, MIN_AXIAL_N, SLOW_PERIOD_S, SLOW_PROBE_MM_S, Compliance, ContactPrimitives,
    MotionStop, contact_limits as resolve_contact_limits, insertion_start, search_limits, unit_axis,
)
from src.control.bottom_check import STOP_N as BOTTOM_STOP_N, bottom_check
from src.control.unload import MODES, UnloadStop, unload_limits
from skills.contact_end import EndPolicy, finish_contact
from src.vision.inhand import rotation
from src.calibration.rig import array

from harness.kernel.host import CallFailed
from src.safety.table_guard import fallback_region, guard_wrench, region_for
from tools.contact.wrench import active_tcp_wrench, tared_wrench

# Only for a stationary reference. The JAKA status stream averages 20 Hz,
# with consecutive receive intervals such as 32 ms and 71 ms.
REFERENCE_MAX_GAP_S = .080


def _bottom_measurements(result, rim_z, datum, expected_depth_mm, threshold):
    """Compact agent view. Preserve full packets and target poses in the local record."""
    def segment(row):
        fields = ("direction", "direction_base", "stop", "commanded_mm", "measured_mm",
                  "normal_N", "side_N", "resistance_N", "threshold_N",
                  "threshold_reached", "below_threshold", "recontacted", "peak_axial_N", "peak_lateral_N")
        data = {k: row[k] for k in fields if k in row}
        if row.get("return_motion"):
            data["return_motion"] = segment(row["return_motion"])
        return data

    presses = result["presses"]

    def depth(index):
        if datum is not None and index < len(presses) and presses[index]["threshold_reached"]:
            return float(rim_z + presses[index]["z_down_mm"])
        return None

    first, second = depth(0), depth(1)
    # An already loaded second start is not an independent measurement.
    repeated = second is not None and presses[1]["recontacted"]
    return dict(
        execution_status=result["reason"], elapsed_s=result["elapsed_s"],
        datum=datum, rim_z_mm=float(rim_z) if datum else None, depth_source="active_tcp",
        expected_depth_mm=expected_depth_mm, force_limit_N=threshold,
        first_contact_depth_mm=first, second_contact_depth_mm=second if repeated else None,
        depth_difference_mm=second - first if repeated and first is not None else None,
        peak_force_N=result["peak_force_N"], peak_axial_N=result["peak_axial_N"],
        peak_lateral_N=result["peak_lateral_N"], peak_moment_Nm=result["peak_moment_Nm"],
        peak_tip_moment_Nm=result["peak_tip_moment_Nm"],
        **{name: [segment(row) for row in result[name]] for name in ("presses", "releases", "shifts")},
    )


class ContactPeaks:
    """Consume recent 10004 compression peaks once. Only 10000 confirms contact."""

    def __init__(self, port, axis, *, conservative=False):
        self.port, self.axis = port, axis
        self.conservative = conservative
        self.lock = Lock()
        self.pending = []
        self.peak, self.holds = None, 0

    def receive(self, frame, stamp):
        from src.control.controller import packet

        p = self.port
        if not p.contact:
            return
        w = p.wrench_of(packet(frame, stamp))
        try:
            guard_wrench(p.m, w, p.reference, True, conservative=self.conservative)
        except MotionStop as exc:
            if p.contact:
                p.trip(exc)
            raise
        normal = float(-self.axis @ (w - p.reference)[:3])
        with self.lock:
            self.peak = normal if self.peak is None else max(self.peak, normal)
            self.pending.append((stamp, normal))

    def hold(self, threshold):
        with self.lock:
            pending, self.pending = self.pending, []
        now = time.monotonic()
        if any(0 <= now - t <= self.port.dt and value >= threshold for t, value in pending):
            self.holds += 1
            return True
        return False


# Rim contact away from the opening. Lateral reach, and how far below the RGB-D mouth it may look.
DATUM_REACH_MM, DATUM_BELOW_MM = 25., 3.


class Contact:
    datum = None  # Rim plane touched with the current grasp.
    workpiece = None
    primitive_type = ContactPrimitives

    def seek_limit_mm(self, axis):
        return 25.0

    def effective_contact_limits(self):
        part = self.workpiece
        return resolve_contact_limits(self.port.m.get("contact_limits"), legacy=not self._insertion_station,
                                      workpiece=None if part is None else part.contact_limits)

    def check_contact_force(self, method, params):
        """Reject incompatible targets before tare or motion. Bottom probes use a stop threshold only."""
        m, part = self.port.m, self.workpiece
        top = min(MAX_AXIAL_N, m.get("max_down_N", MAX_AXIAL_N))
        if part is not None:
            top = part.limit_target_force(top)
        measured = self.effective_contact_limits()["force_N"]

        def check(value, phase):
            if not MIN_AXIAL_N <= value <= top:
                raise ValueError(f"{phase} target {value:g} N outside station or workpiece "
                                 f"max_target_force_N range [{MIN_AXIAL_N:g}, {top:g}] N")
            if value > measured or value >= m.get("contact_stop_N", np.inf):
                raise ValueError(f"{phase} target {value:g} N incompatible with contact_limits.force_N "
                                 "or station force protection")

        if method == "guarded_insert":
            force = params.get("f_down", 2.)
            check(force, "feed")
        elif method == "verify_bottom":
            threshold = min(BOTTOM_STOP_N, top)
            check(threshold, "bottom probe")
            return threshold
        elif method in ("move_until_contact", "probe_contact", "apply_correction"):
            check(params.get("force_limit", 2.) if method == "move_until_contact" else 1., "seek")

    def _read_wrench(self):
        p = self.port
        s = p.read()
        w = s["wrench_world"]
        tared = tared_wrench(p, s)
        close = p.last_close
        change = None
        if (close and close["comparable"] and s["holding"] and w is not None
                and np.allclose(s["qpos_rad"], close["before"]["q_rad"], rtol=0, atol=.0005)):
            change = w - np.asarray(close["before"]["world"])
        return dict(time_s=s["time_s"], raw=s["force"]["raw"], contact=s["force"]["contact"],
                    world=w, delta=None if tared is None else np.r_[tared["force_N"], tared["moment_Nm"]],
                    active_tcp=active_tcp_wrench(p, s, tared),
                    tared=tared, reference_valid=tared is not None, close_wrench=close,
                    change_since_close_start=change, grip_evidence=p.grip_evidence(s),
                    wrench_packets=p.wrench_packets, raw_updates=p.raw_updates,
                    mass_kg=p.fit.get("mass_kg"), fit_passed=p.fit.get("residual_acceptance", {}).get("passed"),
                    holdout_passed=p.m.get("wrench_validation", {}).get("passed"),
                    frame="base_axes_at_jaw_center" if w is not None else None,
                    units="N,N,N,Nm,Nm,Nm", payload=p.profile)

    def _reference_wrench(self, duration_s=None):
        if duration_s is None:
            duration_s = self.port.m.get("tare_duration_s", .4)
        if not .25 <= duration_s <= 3:
            raise ValueError("duration_s must be between 0.25 and 3")
        p = self.port
        samples = []
        resets = 0
        max_gap = max_pair = 0.
        start = time.monotonic()
        while time.monotonic() - start <= duration_s + 2:
            s = p.read()
            if s["wrench_world"] is None or getattr(p, "fault", None) or s.get("fault"):
                raise MotionStop("local reference requires a live calibrated wrench")
            guard_wrench(p.m, s["wrench_world"], p.reference, False)
            stamp = s["time_s"]
            if not np.isfinite(stamp) or (samples and stamp < samples[-1]["time_s"]):
                raise MotionStop("invalid force reference timestamp")
            if samples:
                gap = stamp - samples[-1]["time_s"]
                if gap == 0:  # Reading the same cached packet earns no sample.
                    time.sleep(.005)
                    continue
                pair = stamp - samples[-2]["time_s"] if len(samples) >= 2 else 0.
                max_gap, max_pair = max(max_gap, gap), max(max_pair, pair)
                if not free_gaps_ok(gap, pair, max_gap_s=REFERENCE_MAX_GAP_S):
                    samples.clear()
                    resets += 1
            samples.append(s)
            if len(samples) >= 10 and stamp - samples[0]["time_s"] >= duration_s:
                break
            time.sleep(.005)
        else:
            raise MotionStop(f"no stationary force window (samples={len(samples)}, "
                             f"timing_resets={resets}, max_gap_ms={max_gap*1000:.1f}, "
                             f"max_pair_ms={max_pair*1000:.1f})")
        previous = p.reference
        if previous is None:
            previous = np.median([s["wrench_world"] for s in samples[:5]], axis=0)
        mean, sigma = check_free(samples, previous, max_gap_s=REFERENCE_MAX_GAP_S)
        if any(row.get("holding") != samples[0].get("holding") for row in samples):
            raise MotionStop("grasp changed while taking the free-space reference")
        offset = getattr(p, "offset", None)
        p.tare_info = dict(time_s=samples[-1]["time_s"], samples=len(samples),
                           holding=samples[-1].get("holding"), std_N_Nm=sigma,
                           hand_to_tip_mm=None if offset is None else np.asarray(offset).copy(),
                           jaw_quat_wxyz=samples[-1].get("tcp_quat_wxyz"))
        p.reference = mean.copy()
        return dict(reference=mean, std=sigma, samples=len(samples),
                    span_s=samples[-1]["time_s"] - samples[0]["time_s"],
                    timing_resets=resets, observed_max_gap_ms=max_gap*1000,
                    observed_max_pair_ms=max_pair*1000)

    def _measure_insert_depth(self):
        hole = self.geometry.get("hole")
        if not hole:
            raise ValueError("measure the hole rim first")
        self.sync()
        require_capture(self.cameras)
        self.depth_report = measure_hole_depth(
            self.cameras.frames, hole["center_mm"], hole["radius_mm"], self.tolerance,
            support_z_mm=self.geometry.get("peg", {}).get("support_z_mm"))
        if self.port.offset is not None:
            z = self.datum_height_mm()
            self.depth_report["tip_depth_mm"] = float((hole["center_mm"][2] if z is None else z)
                                                      - self.port.tcp()[2, 3]*1000)
        if self.insertion:
            self.depth_report["inserted_depth_mm"] = self.insertion["inserted_depth"]
        return self.depth_report

    def contact_limits(self, travel_limit_mm=None, radius_mm=1.0, *, seek=False):
        p = self.port
        self.sync()
        if p.reference is None:
            raise ValueError("call reference_wrench at rest before contact")
        tip = p.tcp()[:3, 3] * 1000
        p.region = region_for(self.geometry.get("hole"), self.geometry.get("peg"), self.tolerance)
        fallback = p.region is None or p.offset is None
        if fallback:
            req = 25. if travel_limit_mm is None else float(travel_limit_mm)
            p.region = fallback_region(tip, radius_mm, req, self.tolerance)
        mouth = p.region.mouth
        if not fallback and not seek and np.linalg.norm((tip - mouth)[:2]) > p.region.radius:
            raise ValueError("align above the measured mouth first")
        clearance = p.pose[2, 3]*1000 - tip[2]
        bounds = [25.]
        if p.region.support_z is not None:
            bounds.append(mouth[2] - p.region.support_z - self.tolerance)
        if p.m.get("workspace_axes", "xyz") == "xyz":
            jaw_travel = mouth[2] + clearance - p.m["workspace_mm"][0][2]
            bounds.append(jaw_travel - self.tolerance)
        if p.offset is not None:
            bounds.append(clearance - self.tolerance)
        return min(bounds)

    def _unload_contact(self, mode="combined"):
        """Use the latest contact axis, frozen reference and approved tip region."""
        from tools.contact.wrench import tare_delta

        p = self.port
        p.require_motion()
        with self._contact_setup():
            if mode not in MODES:
                raise ValueError("unload mode must be axial, lateral or combined")
            state = self.sync()
            if p.offset is None or not state["holding"] or tare_delta(p, state) is None:
                raise ValueError("unload requires a held tip and its current force reference")
            if p.region is None:
                self.contact_limits()
            axis = self._last_approach if getattr(self, "_approach_reference", None) is p.reference else "-z"
        return self.contact_action(None, approach=axis, end_policy=EndPolicy.EXPLICIT, mode=mode)

    def contact_action(self, run, *, approach=None, end_policy=EndPolicy.POSITION, mode=None, bottom=False):
        p = self.port
        if not isinstance(end_policy, EndPolicy) or (end_policy is EndPolicy.EXPLICIT) != (run is None):
            raise ValueError("invalid contact end policy")
        if (run is None and mode not in MODES) or (run is not None and mode is not None):
            raise ValueError("only unload_contact selects an unload mode")
        limits = unload_limits(p.m.get("unload_limits"))
        axis = unit_axis("-z" if approach is None else approach)
        read, advance = p.read, p.increment
        if getattr(self, "record_contact", False):
            # Observe the original jaw packets before HeldPoint shifts the TCP.
            # No serialization, fitting, camera work or model calls on the servo path.
            samples = self.contact_samples = []
            recording = True

            def capture(row):
                if recording and (not samples or row["time_s"] != samples[-1]["time_s"]):
                    samples.append(row)
                return row

            def read():
                return capture(p.read())

            def advance(*args, **kwargs):
                return capture(p.increment(*args, **kwargs))

        measured_limits = self.effective_contact_limits()
        if bottom:
            # Keep the previous diagnostic envelope on higher-load stations.
            measured_limits = resolve_contact_limits(measured_limits, workpiece=CONTACT_LIMITS)
        primitive = self.primitive_type(read, advance, period_s=p.dt, entry_drop_mm=p.m["entry_drop_mm"],
                                        station_rates=self._insertion_station, limits=measured_limits)
        primitive.mouth_mm = np.array(p.region.mouth, dtype=float)
        height = self.datum_height_mm()
        if height is not None:
            primitive.mouth_mm[2] = height
            primitive.near_target_mm = .5
        # The pre-unload samples and the controller share one immutable origin per action.
        p.contact_origin_mm = primitive.mouth_mm.copy()
        primitive.load = p.reference.copy()
        point = HeldPoint(primitive) if p.offset is not None else primitive
        stream = None
        # The 8 ms profile already owns the primary 10004 connection.
        if (p.dt == SLOW_PERIOD_S and approach is not None and primitive.station_rates
                and p.m.get("status_10004") is True):
            from src.drivers.status_10004 import Status10004

            peaks = ContactPeaks(p, axis, conservative=bottom)
            primitive.fast_hold = peaks.hold
            stream = Status10004(p.supervisor.station.robot_ip, peaks.receive).start()
        # Shut the socket down only after the servo has stopped, including on exceptions.
        with closing(stream) if stream else nullcontext(), p.action(contact=True, bottom=bottom):
            if p.offset is not None:
                point.attach(p.offset)
            result = dict(run(primitive)._asdict()) if run is not None else dict(mode=mode)
            recording = False
            result["abort"] = result.get("abort") or (result.get("force_trace_summary") or {}).get("abort")
            result["end_policy"] = end_policy.value
            self._last_approach, self._approach_reference = axis.copy(), p.reference
            try:
                report = finish_contact(p, primitive, point, axis, end_policy, mode, limits, result,
                                        conservative=bottom)
            except UnloadStop as exc:
                exc.result.update(result)
                raise
            result.update(unloaded_mm=report["commanded_mm"], tip_after_mm=report["after_tcp_base_mm"],
                          unload=report, replan_required=report["replan_required"] or bool(result.get("abort")))
        if stream:
            result["status_10004"] = dict(**stream.stats(), peak_axial_N=peaks.peak, holds=peaks.holds,
                                          error=str(stream.error) if stream.error else None)
        self.sync()
        return result

    @property
    def _insertion_station(self):
        return self.port.m.get("motion_profile") == "insertion"

    def check_probe(self, axis="-z", speed=SLOW_PROBE_MM_S, force_limit=2., max_dist=3., *, reacquire=False):
        self.check_contact_force("move_until_contact", dict(force_limit=force_limit))
        a = unit_axis(axis)
        seek = self._insertion_station and not reacquire
        limit = self.contact_limits(travel_limit_mm=max_dist, seek=seek)
        z, limit = self._depth_bounds(limit)
        gap = self.port.tcp()[2, 3]*1000 - z
        if reacquire:
            # A local cycle can recover its preload below the rim, but never restart the stroke there.
            if gap > max_dist:
                raise ValueError("Mouth beyond contact recovery reach")
            trace = (getattr(self, "insertion", None) or {}).get("force_trace_summary") or {}
            limit = min(limit, trace.get("target_depth_mm") or trace.get("travel_limit_mm") or limit)
            max_dist = min(max_dist, limit + gap)
        # Only the downward component consumes vertical clearance. guard_pose still checks each pose.
        if ((not seek and not np.allclose(a, [0, 0, -1])) or not .05 <= speed <= 2
                or not .4 <= force_limit <= 5 or not 0 < max_dist <= self.seek_limit_mm(a)
                or (a[2] < 0 and -a[2] * max_dist > limit + gap)):
            raise ValueError("invalid approach direction, speed, force or available travel")
        return max_dist

    @contextmanager
    def _contact_setup(self):
        """Before the first command, a rejected request leaves the previous contact frame intact."""
        previous_region = getattr(self.port, "region", None)
        try:
            yield
        except ValueError as exc:
            self.port.region = previous_region
            if self._insertion_station:
                raise CallFailed("NotExecuted", str(exc)) from exc
            raise

    def datum_height_mm(self):
        """Base Z of an explicitly selected touch for this grasp and TCP, if any."""
        d, p = self.datum, self.port
        if d is None or p.offset is None:
            return None
        return float(d["jaw_mm"][2] + (d["rotation"] @ p.offset)[2])

    def _depth_bounds(self, visual_limit):
        """Changing the depth zero cannot lower the existing physical travel floor."""
        visual_z = self.port.region.mouth[2]
        z = self.datum_height_mm()
        if z is None:
            return visual_z, visual_limit
        return z, min(visual_limit, visual_limit + z - visual_z)

    def _datum_region(self):
        p = self.port
        region, tip = p.region, p.tcp()[:3, 3] * 1000
        hole = self.geometry.get("hole") or {}
        side = float(np.linalg.norm(tip[:2] - region.mouth[:2]))
        if not hole.get("radius_mm") or not 1.5 * hole["radius_mm"] <= side <= DATUM_REACH_MM:
            raise ValueError("datum needs a measured hole and a tip over the rim plane, "
                             f"1.5 hole radii to {DATUM_REACH_MM:g} mm from its centre (now {side:.1f} mm)")
        floor = region.mouth[2] - DATUM_BELOW_MM - region.tolerance
        support = floor if region.support_z is None else max(floor, region.support_z)
        p.region = replace(region, radius=DATUM_REACH_MM + 1., support_z=float(support))

    def _move_until_contact(self, axis="-z", speed=SLOW_PROBE_MM_S, force_limit=2., max_dist=3., *, datum=False):
        with self._contact_setup():
            self.check_probe(axis, speed, force_limit, max_dist)
            if datum:
                if not np.allclose(unit_axis(axis), [0, 0, -1]):
                    raise ValueError("a depth datum is taken along -Z")
                self._datum_region()
                gap = self.port.tcp()[2, 3] * 1000 - self.port.region.mouth[2]
                max_dist = min(max_dist, max(.1, gap + DATUM_BELOW_MM))
        result = self.contact_action(lambda c: c.move_until_contact(axis, speed, force_limit, max_dist),
                                     approach=axis, end_policy=EndPolicy.PRELOAD if datum else EndPolicy.POSITION)
        if datum and result["contacted"] and not result.get("abort"):
            # Use the confirmed contact packet, never the arm's position after unloading.
            pose = result["contact_pose"]
            r = rotation(pose["tcp_quat_wxyz"])
            tip = np.asarray(pose["tcp_pos_m"]) * 1000
            result["datum"] = dict(
                jaw_mm=tip - r @ self.port.offset, rotation=r,
                force_N=float(-np.dot(result["wrench"][:3], unit_axis(axis))),
                rim_z_mm=float(tip[2]), visual_error_mm=float(tip[2] - self.port.region.mouth[2]),
            )
        if self._insertion_station:
            result.update(direction=unit_axis(axis), speed_mm_s=speed)
        return result

    def _verify_bottom(self, expected_depth_mm=None):
        """Probe the held part. Expected depth is metadata only."""
        p, part = self.port, self.workpiece
        if expected_depth_mm is None and part is not None:
            expected_depth_mm = part.hole_depth_mm
        if expected_depth_mm is not None and not (0 < expected_depth_mm < np.inf):
            raise ValueError("expected_depth_mm must be positive and finite")
        with self._contact_setup():
            if p.offset is None or not self.holding:
                raise ValueError("bottom check needs a held part and an active tip")
            z, limit = self._depth_bounds(self.contact_limits())
            gap = p.tcp()[2, 3] * 1000 - z
            reach = min(2., limit + gap)
            threshold = self.check_contact_force("verify_bottom", {})
            if reach < .1:
                raise ValueError("no room for a bottom check within the measured depth or force limits")
            datum = "contact" if self.datum_height_mm() is not None else "visual" if self.geometry.get("hole") else None

        def inside(tip):
            return p.region.contains(tip, contact=True)

        # Axial relief belongs to each probe. Do not append a third relief stroke.
        result = self.contact_action(lambda c: bottom_check(c, reach, force_limit_N=threshold, inside=inside),
                                     approach="-z", end_policy=EndPolicy.POSITION, bottom=True)
        result["bottom"] = _bottom_measurements(result, z, datum, expected_depth_mm, threshold)
        return result

    def insertion_plan(self, f_down=2., *, search_pattern="spiral", z_target=None,
                       travel_limit_mm=None, radius_mm=1., pitch_mm=.08, tilt_deg=0., timeout_s=None,
                       align_deg=0., resume=False):
        self.check_contact_force("guarded_insert", dict(f_down=f_down, search_pattern=search_pattern, radius_mm=radius_mm))
        limit = self.contact_limits(travel_limit_mm=travel_limit_mm or z_target, radius_mm=radius_mm)
        z, limit = self._depth_bounds(limit)
        m = self.port.m
        radius, tilt = search_limits(m)
        pattern = "none" if search_pattern == "straight" else search_pattern
        if (pattern not in ("none", "spiral", "wiggle") or not .4 <= f_down <= min(5., m["max_down_N"])
                or not 0 <= radius_mm <= radius or not 0 <= tilt_deg <= tilt or not 0 <= align_deg <= tilt):
            raise ValueError("invalid search pattern, force, radius or tilt")
        if align_deg and self.port.offset is None:
            raise ValueError("align_deg needs an active tip")
        if travel_limit_mm is not None:
            if not 0 < travel_limit_mm <= self.primitive_type.max_depth_mm:
                raise ValueError("invalid travel limit")
            limit = min(limit, travel_limit_mm)
        if z_target is None:
            if limit < 3.:
                raise ValueError("less than 3 mm independent travel available")
            travel = float(limit)
        else:
            if not .5 <= z_target <= limit:
                raise ValueError("depth exceeds measured clearance or travel limit")
            travel = None
        if self.port.offset is None and tilt_deg > 0:
            raise ValueError("tilt_deg > 0 requires an active tip (call estimate_tip or set_tip first)")
        depth = z - self.port.tcp()[2, 3]*1000
        insertion_start(depth, z_target or limit, pattern, resume)
        params = Compliance(radius=radius_mm, pitch=pitch_mm, tilt_deg=tilt_deg, align_deg=align_deg,
                            feed_mm_s=m.get("feed_mm_s", 1.) if self._insertion_station else 1.,
                            timeout_s=55. if timeout_s is None else timeout_s)
        if timeout_s is None and self._insertion_station:
            # Budget unladen approach and the remaining stroke at loaded speed. Keep the controller cap.
            free_s = max(0., -depth) / params.feed_mm_s
            loaded_s = ((z_target or limit) - max(0., depth)) / min(params.feed_mm_s, .2)
            params = replace(params, timeout_s=min(120., max(55., float(free_s + loaded_s + 1.))))
        return params, pattern, travel

    def _guarded_insert(self, f_down=2., *, search_pattern="spiral", z_target=None,
                        travel_limit_mm=None, radius_mm=1., pitch_mm=.08, tilt_deg=0., timeout_s=None, align_deg=0.):
        resume = getattr(self, "_resuming", False)
        with self._contact_setup():
            params, pattern, travel = self.insertion_plan(
                f_down, search_pattern=search_pattern, z_target=z_target, travel_limit_mm=travel_limit_mm,
                radius_mm=radius_mm, pitch_mm=pitch_mm, tilt_deg=tilt_deg, timeout_s=timeout_s, align_deg=align_deg,
                resume=resume)
        self.insertion = None
        hole = self.geometry.get("hole")
        z = self.datum_height_mm()
        if hole and z is not None:
            hole = dict(hole, center_mm=[*hole["center_mm"][:2], z])
        self.insert_geometry = hole, self.geometry.get("peg")
        self.insertion = self.contact_action(lambda c: c.guarded_insert(
            "-z", f_down, params, pattern, z_target, travel_limit_mm=travel, resume=resume),
            approach="-z", end_policy=EndPolicy.POSITION)
        return self.insertion

    def _verify(self, *, evidence_only=False):
        s = self.sync()
        if evidence_only:
            from tools.vision.vision_evidence import measure_feature

            # A later seek or adjustment retires the feed for verification, not for travel accounting.
            feed = self.insertion if self.insert_geometry is not None else None
            result = dict(hand=s["hand"], holding=s["holding"], insertion=feed)
            hole, peg = self.insert_geometry or (None, None)
            depth = (feed or {}).get("inserted_depth")
            if depth is None or not hole or not peg or peg.get("peg_length_mm") is None:
                return dict(result, visual_issue="no_cap_prediction")
            # Observing the cap is optional. A missing view cannot erase a force trace.
            try:
                require_capture(self.cameras)
                frames = self.cameras.frames
                mouth = array(hole["center_mm"], (3,))
                predicted = mouth + [0., 0., peg["peg_length_mm"] - depth]
                boxes = {}
                for role, frame in frames.items():
                    try:
                        boxes[role] = project_box(frame, predicted, peg["radius_mm"])
                    except ValueError:
                        continue
                cap = measure_feature(frames, dict(target="peg", boxes=boxes), "top_face",
                                      radius_hint_mm=peg["radius_mm"])
                result["cap"] = cap
                if cap["center_mm"] is not None:
                    result["visual_depth_mm"] = float(mouth[2] + peg["peg_length_mm"] - cap["center_mm"][2])
                else:
                    result["visual_issue"] = "cap_not_observed"
            except ObservationUnavailable as exc:
                result["visual_issue"] = exc.result.reason
            except MotionStop:
                raise
            except (OSError, ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
                result["visual_issue"] = str(exc)[:180]
            return result
        # The legacy release-task API expects a verdict and per-view evidence.
        require_capture(self.cameras)
        result = dict(verified=False, hand=s["hand"], holding=s["holding"], insertion=self.insertion,
                      wrench=self._read_wrench(), views={})
        if not self.insertion:
            return dict(result, reason="no insertion evidence")
        hole, peg = self.insert_geometry or (None, None)
        if not hole or not peg or peg.get("peg_length_mm") is None:
            return dict(result, reason="no pre-measured hole/peg geometry; verify visually with robot.look()")
        mouth = array(hole["center_mm"], (3,))
        predicted = mouth.copy()
        predicted[2] += peg["peg_length_mm"] - self.insertion["inserted_depth"]
        for role, frame in self.cameras.frames.items():
            try:
                box = project_box(frame, predicted, peg["radius_mm"])
                cap = measure_circle(frame, box, "peg", include_support=False)
                center = cap["center_mm"]
                cap["depth_mm"] = float(mouth[2] + peg["peg_length_mm"] - center[2])
                cap["xy_error_mm"] = float(np.linalg.norm((center - mouth)[:2]))
                cap["consistent"] = bool(cap["xy_error_mm"] <= self.tolerance
                    and abs(cap["radius_mm"] - peg["radius_mm"]) <= self.tolerance
                    and abs(cap["depth_mm"] - self.insertion["inserted_depth"]) <= self.tolerance)
                cap["overlay"] = self.cameras.overlay(role, box, None, cap, "verify")
                result["views"][role] = cap
            except ValueError as exc:
                result["views"][role] = dict(consistent=False, reason=str(exc))
        result["verified"] = bool(self.insertion["success"] and s["open"]
                                  and np.linalg.norm(s["wrench_world"][:3]) < self.port.m["free_stop_N"]
                                  and all(v["consistent"] for v in result["views"].values()))
        return result
