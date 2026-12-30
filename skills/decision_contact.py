"""Measured, per-action contact records for the decision session.

Sensor projections and evidence use the simulation's pure assembly tools. All timing,
command generation, validity checks and actuator ownership belong to the station.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
from scipy.spatial.transform import Rotation

from tools.contact.probe_evidence import signed_response
from tools.contact.response_tools import ResponseTools, U, make_packet, ordered, ref, tip_sample, unavailable
from tools.contact.state_tools import evaluate_contact_state
from tools.contact.rotation_window import RotationLeg, plateau_size, rotation_evidence
from tools.contact.wrench import tare_delta

# Diagnostic spread in mm, mrad, N and N mm, matching the shadow adapter.
# These are neither servo limits nor a calibration of the force sensor.
SPREAD = np.array([0.013] * 3 + [0.23] * 3 + [0.13] * 3 + [4.0] * 3)
# One agent-sized correction. The default step stays small, larger ones need a reason.
MAX_CORRECTION = dict(mm=0.20, mrad=10.0)
AXES = ("x_mm", "y_mm", "rx_mrad", "ry_mrad")
CHANNELS = dict(zip(AXES, ("Fx_N", "Fy_N", "Mx_Nmm", "My_Nmm"), strict=True))


def returned_leg(item):
    return bool(
        item.get("stable_start")
        and item.get("stable_outbound")
        and (item.get("return_drift") or {}).get("stable")
    )


def local_model(axis, evidence, reason):
    """Fit only this completed pair. Never pool different preload acquisitions."""
    output = CHANNELS[axis]
    if reason != "returned" or len(evidence) != 2:
        return unavailable(reason or "incomplete_probe_pair", [axis], [output])
    x = [item["actual_H_mm_mrad"] for item in evidence]
    y = [item["response"]["delta_wrench_H_N_Nmm"] for item in evidence]
    # The same resolution checks as E. Diagnostic only, excluded from controller gains.
    config = dict(
        inputs=[axis],
        outputs=[output],
        motion_scale=[0.02] * 3 + [1.0] * 3,
        unmodeled_max=[0.035] * 3 + [0.7] * 3,
        min_scaled_singular=0.18,
        max_condition=20.0,
        min_fraction=0.4,
        rmse_max=[0.3] * 3 + [7.0] * 3,
        min_output_change=[0.05] * 3 + [0.8] * 3,
    )
    try:
        model = ref.fit_response(x, y, config)
    except np.linalg.LinAlgError:
        # The diagnostic fit can fail after a measured motion has completed.
        return unavailable("response_fit_failed", [axis], [output])
    if model.get("J") is not None:
        model["status"] = "provisional_contact_unverified"
    return model


def _sample(row, port):
    w = tare_delta(port, row)
    if w is None:
        raise ValueError("Invalid free-space reference or jaw wrench")
    jaw = row["tcp_pos_m"]
    q = np.asarray(row["tcp_quat_wxyz"])
    if not row["holding"] or row["limited"] or abs(np.linalg.norm(q) - 1) > 1e-5:
        raise ValueError("invalid jaw measurement")
    return tip_sample(
        row["time_s"],
        jaw,
        q[[1, 2, 3, 0]],
        jaw,
        port.offset,
        w[:3],
        w[3:],
        origin_m=np.asarray(getattr(port, "contact_origin_mm", port.region.mouth)) / 1000,
    )


def _end(samples):
    """Do not blend samples across a model or operator pause."""
    t, p, r, w = zip(*samples[-plateau_size(samples):])
    ts = np.asarray(t)
    gap = np.diff(ts)
    if (
        len(ts) < 10
        or ts[-1] - ts[0] < 0.4 - 1e-9
        or np.any(gap <= 0)
        or np.max(gap) > 0.080000001
        or np.max(ts[2:] - ts[:-2]) > 0.120000001
    ):
        return dict(p=p[-1], r=r[-1], w=w[-1], stable=False, spread=None)
    cfg = dict(window_s=ts[-1] - ts[0] + 1e-6, min_samples=10, max_gap_s=dict(ft=0.080), stable_abs95=SPREAD)
    estimate = ref.plateau((ts, np.array(p), Rotation.from_quat([v.as_quat() for v in r]), np.array(w)), ts[-1], cfg)
    if not estimate["stable"]:
        # At first touch most of the interval can still be free space.
        # A median there erases the load which actually triggered the stop.
        estimate.update(p=p[-1], r=r[-1], w=w[-1])
    return estimate


class ContactLog:
    def __init__(self):
        self.revision = 0
        self.aborts = 0  # Consecutive local limits. Survives clear(), since the cause usually does too.
        self.clear()

    def clear(self):
        self.response = self.state = None
        self.last_seek = None
        self.bottom = None  # Verdict of the latest action only. Any later motion retires it.
        self.rotation_trace = None
        self.history, self.probes = [], []
        self.previous = None

    def query(self, name):
        result = self.response if name == "get_contact_response" else self.state
        return result or dict(status="unavailable", reason="no_completed_contact_observation")

    def current_probe(self):
        """Return the signed observations and pair quality for this revision."""
        legs = [p for p in self.probes if p["revision"] == self.revision]
        paired = (
            len(legs) == 2
            and self.state["motion_evidence"]["stop_reason"] == "returned"
            and all(map(returned_leg, legs))
        )
        return legs, paired

    def brief(self):
        """Expose the latest measured segment once. Full signed history stays available on demand."""
        if not self.state:
            return self.query("evaluate_contact_state")
        ev = self.state
        segment = ev["motion_evidence"]
        trace = segment.get("axial_trace") or {}
        data = dict(
            status=ev["status"],
            revision=ev["revision"],
            frame="pre-unload, tip H=(base X,-Y,-Z), environment on peg",
            skill=segment["skill"],
            stop_reason=segment["stop_reason"] or trace.get("reason"),
            stable=ev["stable"],
            tip_H_mm=ev["tip_H_mm"],
            current_contact=ev["current_contact"],
            measured_dz_mm=segment["measured_dz_mm"],
            end_dz_last_120ms_mm=segment["end_dz_last_120ms_mm"],
            peak_compression_N=segment["peak_compression_N"],
            unloaded_mm=segment["unloaded_mm"],
            unload_status=segment["unload_status"],
            consecutive_aborts=self.aborts,
        )
        if segment["abort"]:
            data["abort"] = segment["abort"]
        if trace:
            data["controller"] = dict(
                success=segment["success"],
                inserted_depth_mm=segment["inserted_depth_mm"],
                entered=trace.get("entered"),
                resumed=trace.get("resumed", False),
                target_depth_mm=trace.get("target_depth_mm"),
                feed_after_entry_mm=trace.get("feed_after_entry_mm"),
            )
        if segment["contacted"] is not None:
            data["contacted"] = segment["contacted"]
        if segment["bottom"]:
            data["bottom"] = segment["bottom"]
        if segment["cycle"]:
            data.update(executed=segment["executed"], observation_available=segment["observation_available"])
        if segment["skill"] == "probe_contact":
            legs, paired = self.current_probe()
            data["probe"] = dict(
                paired=paired,
                matrix_status=ev["local_response"]["status"],
                legs=[
                    dict(
                        axis=p["axis"],
                        commanded=p["commanded"],
                        actual=p["actual_H_mm_mrad"][U.index(p["axis"])],
                        lateral_force_change_N=p["response"]["lateral_force_change_N"],
                        bending_moment_change_Nmm=p["response"]["bending_moment_change_Nmm"],
                        axial_progress_mm=p["response"]["axial_progress_mm"],
                    )
                    for p in legs
                ],
            )
        return data

    def record(self, host, name, result, cycle=None):
        p = host.port
        samples = [_sample(row, p) for row in host.contact_samples]
        if len(samples) < 2 or np.any(np.diff([v[0] for v in samples]) <= 0):
            raise ValueError("incomplete contact packet sequence")
        self.revision += 1
        self.aborts = self.aborts + 1 if result.get("abort") else 0
        self.bottom = result.get("bottom")
        self.rotation_trace = None
        self.last_seek = None
        loads = np.array([-row[3][2] for row in samples])
        if name == "move_to_contact":
            # The confirmed packet precedes unload. A tail median may still describe free space.
            hit, abort = result["contacted"], result.get("abort")
            _, tip, _, wrench = samples[-1]
            axis_h = np.asarray(result["direction"]) * [1., -1., -1.]
            seek_peak = max(-row[3][:3] @ axis_h for row in samples)
            if not hit:
                self.clear()  # Motion evidence remains useful, but no current contact or signed probe.
            self.last_seek = ref.clean(dict(
                result="contact" if hit else "aborted" if abort else "no_contact",
                **(dict(stop_reason=abort["reason"], abort=abort) if abort else {}),
                direction=result["direction"],
                speed_mm_s=result["speed_mm_s"],
                travel_mm=(tip - samples[0][1]) @ axis_h,
                position_frame="base",
                contact_pose_mm=np.asarray(result["contact_pose"]["tcp_pos_m"]) * 1000 if hit else None,
                contact_wrench=dict(frame="H", origin="peg_tip", force_N=wrench[:3], moment_Nmm=wrench[3:])
                if hit or abort else None,
                relative_to_mouth_mm=tip[2] if hit else None,
                peak_axial_N=seek_peak,
                unloaded_mm=result["unloaded_mm"],
                actual_tcp_mm=p.tcp()[:3, 3] * 1000,
                **(dict(datum=result["datum"]) if "datum" in result else {}),
            ))
            if not hit:
                return self.last_seek
        start = _end(samples[:1])
        end = _end(samples)
        du = ref.diff_pose(start, end)
        self.history.append(
            ref.clean(dict(id=self.revision, phase=name, stable=end["stable"], **ordered(du, end["w"] - start["w"])))
        )
        # A travel ceiling is not commanded progress. Preserve that distinction.
        if name in ("attempt_insertion", "act_on_contact", "recover_contact"):
            self.previous = ref.clean(
                dict(
                    commanded_depth_mm=None,
                    actual_depth_mm=du[2],
                    progress_ratio=None,
                    axial_force_before_N=start["w"][2],
                    axial_force_after_N=end["w"][2],
                )
            )
        model = unavailable("no_validated_same_contact_matrix")
        if cycle is not None and cycle.name == "probe_contact":
            evidence = []
            for cmd, a, b, c in cycle.legs:
                item = signed_response(
                    cycle.axis, cmd, _end(samples[:a]), _end(samples[:b]), _end(samples[:c]) if c else None
                )
                evidence.append(dict(revision=self.revision, **item))
            self.probes.extend(evidence)
            model = local_model(cycle.axis, evidence, result["reason"])
        times = np.asarray([row[0] for row in samples])
        z = np.array([row[1][2] for row in samples])
        tail = np.searchsorted(times, times[-1] - 0.12, side="right") - 1
        segment = ref.clean(
            dict(
                skill=name,
                seconds=times[-1] - times[0],
                measured_dz_mm=du[2],
                peak_compression_N=loads.max(),
                end_dz_last_120ms_mm=z[-1] - z[tail] if tail >= 0 else None,
                actual_tail_s=times[-1] - times[tail] if tail >= 0 else None,
                axial_trace=result.get("force_trace_summary"),
                contacted=result.get("contacted"),
                success=result.get("success"),
                inserted_depth_mm=result.get("inserted_depth"),
                executed=result.get("executed"),
                observation_available=result.get("observation_available"),
                post_unload_tip_base_mm=result["tip_after_mm"],
                unloaded_mm=result["unloaded_mm"],
                cycle=result.get("cycle"),
                stop_reason=result.get("reason"),
                abort=result.get("abort"),
                bottom=result.get("bottom"),
                seats=result.get("seats"),
                unload_status=(result.get("unload") or {}).get("status"),
            )
        )
        packet = make_packet(
            end["w"],
            end["stable"],
            model,
            source="JAKA pre-unload, completed skill only",
            time_s=times[-1],
            revision=self.revision,
            tip_basis="two-view hand offset",
            axis_mapping="H=(base X, -base Y, -base Z)",
            measurement_quality=dict(
                samples=len(samples),
                spread=end["spread"],
                basis="stationary tail median" if end["stable"] else "unconfirmed stability",
                max_gap_s=np.max(np.diff(times)),
                load="delta from free jaw reference",
            ),
        )
        self.response = ResponseTools(packet, self.history[-10:], self.previous).get_contact_response()
        self.response.update(probe_history=self.probes[-8:], motion_evidence=segment)
        self.state = evaluate_contact_state(
            self.response, measured_tip_h_mm=end["p"], visible_reach_mm=np.linalg.norm(p.offset), history=segment
        )
        self.state.update(
            probe_history=self.probes[-8:],
            entry_caveat="Net lateral force cannot identify a single wall or contact count.",
        )
        if cycle is not None and cycle.rotations:
            # The action is already over, so this never competes with servo timing.
            try:
                window, traces = rotation_evidence(samples, cycle.axis, cycle.rotations, _end)
            except (ValueError, np.linalg.LinAlgError) as exc:
                # Retain measured endpoints even when a finer time window cannot be reconstructed.
                window = dict(status="unavailable", reason=str(exc), axis=cycle.axis)
            else:
                self.rotation_trace = dict(revision=self.revision, skill=name, axis=cycle.axis, legs=traces)
            window.update(revision=self.revision, skill=name, completion=result["reason"])
            self.response["rotation_response"] = self.state["rotation_response"] = window
        return self.state


class CycleResult(NamedTuple):
    cycle: str
    executed: bool
    observation_available: bool
    reason: str
    required_condition: str | None = None
    abort: dict | None = None


class ContactCycle:
    """One review covers exactly one bounded contact diagnostic OR one correction.

    Reacquisition belongs to this controller transaction. A signed probe never promotes
    itself into a correction.
    """

    def __init__(self, name, args):
        self.name = name
        self.params = dict(args)
        self.legs = []
        self.rotations = []
        self.min_turn_steps = 1
        self.probing = name == "probe_contact"
        if self.probing:
            self.axis = args["axis"]
            self.sign = 1
        else:
            direction = args["direction"]
            self.sign = 1 if direction[0] == "+" else -1
            key = direction[1:]
            self.axis = key + ("_mrad" if key.startswith("r") else "_mm")
        self.rotating = self.axis.startswith("r")
        self.requested = None if self.probing else args.get("amount")

    def parse(self, task, action):
        if (
            task != "peg_in_hole"
            or self.name not in ("probe_contact", "apply_correction")
            or self.axis not in AXES
            or action != dict(method=self.name, **self.params)
        ):
            raise ValueError("Invalid local contact objective")
        return self.name, self.params.copy()

    def check(self, h, name, params):
        from src.control.primitives import search_limits

        self.parse("peg_in_hole", dict(method=name, **params))
        h.check_preserve_grasp(name, params)
        p = h.port
        p.require_motion()
        if not getattr(h, "record_contact", False):
            raise ValueError("Contact recording required for live preload measurement")
        if self.rotating and self.min_turn_steps > 1:
            # The optional slow RCM profile originally used six 50 ms intervals.
            self.min_turn_steps = int(np.ceil(0.30 / p.dt))
        # Confirm contact once. The following legs hold the axial setpoint
        # even if the measured reaction falls away.
        self.reach = h.check_probe(force_limit=1.0, max_dist=getattr(self, "reach", 1.0), reacquire=True)
        radius, tilt = search_limits(p.m)
        # Conservative station micro-steps, independent of the simulated 30-degree range.
        limit = np.deg2rad(tilt) * 1000 if self.rotating else radius
        params = p.m.get("probe_rcm", {})
        key = ("probe" if self.probing else "correction") + ("_mrad" if self.rotating else "_mm")
        default = (1.0 if self.rotating else 0.02) * (1 if self.probing else 2)
        amount = min(limit, params.get(key, default))
        if self.requested is not None:
            cap = min(limit, MAX_CORRECTION["mrad" if self.rotating else "mm"])
            if not 0 < self.requested <= cap:
                raise ValueError(f"correction amount must be in (0, {cap:g}] {'mrad' if self.rotating else 'mm'}")
            amount = float(self.requested)
        self.settle_min_s = params.get("settle_min_s", 0.5)
        self.settle_max_s = params.get("settle_max_s", 1.5)
        if amount <= 0 or p.m["rotation_speed_deg_s"] <= 0:
            raise ValueError("This contact direction is disabled")
        if hasattr(self, "amount") and self.amount != amount:
            raise ValueError("Motion limit changed during review")
        self.amount = amount

    def description(self):
        operation = "正负双向试探，各自回程" if self.probing else "单向微调"
        sampling = f"每段旋转至少 {self.min_turn_steps} 个控制周期。" if self.rotating else ""
        return (
            f"沿 −Z 寻触，最多 {self.reach:g} mm，接触阈值 1 N。随后保持轴向位置，"
            f"{operation}，H 轴 {self.axis}，每次幅值 {self.amount:g}。{sampling}"
        )

    def execute(self, h):
        from harness.kernel.host import Stop
        from skills.contact_end import EndPolicy
        from src.control.unload import UnloadStop

        p = h.port
        p.require_motion()
        try:
            policy = EndPolicy.PRELOAD if self.probing else EndPolicy.POSITION
            return h.contact_action(lambda c: self._run(c, h), end_policy=policy)
        except UnloadStop:
            raise
        except RuntimeError as exc:
            if p.fault or p.stopped:
                raise Stop(p.over_reason()) from exc
            raise

    def _run(self, c, h):
        from src.control.primitives import ContactAbort

        self.moved = False
        try:
            return self._cycle(c, h)
        except ContactAbort as exc:
            # The skill's end policy can still use the existing supervised segment.
            return CycleResult(self.name, self.moved, self.moved, exc.info["reason"], None, exc.info)

    def _cycle(self, c, h):
        from src.control.primitives import SLOW_PROBE_MM_S, MotionStop

        outcome = c.move_until_contact("-z", SLOW_PROBE_MM_S, 1.0, self.reach)
        refused = CycleResult(self.name, False, False, "insufficient_axial_preload", "stable_axial_contact")
        if outcome.abort:
            return CycleResult(self.name, False, False, outcome.reason, "stable_axial_contact", outcome.abort)
        if not outcome.contacted:
            return refused
        s = c.observe()
        zero = np.zeros(3)
        basis = np.array([1.0, 0.0, 0.0]) if self.axis.startswith(("x", "rx")) else np.array([0.0, -1.0, 0.0])

        def step(dx=zero, dr=zero):
            nonlocal s
            s = c._advance(s, dx, dr, axis=np.array([0.0, 0.0, -1.0]))
            if not s["holding"]:
                raise MotionStop("Lost hold in contact cycle")

        def stationary_sample():
            # A paired probe needs comparable samples. A one-way rotation
            # records a single measurement window even if the load varies.
            begin = s["time_s"]
            data = []
            while s["time_s"] - begin < self.settle_max_s - c.dt + 1e-9:
                step()
                # Project each new packet once, outside the plateau estimator.
                data.append(_sample(h.contact_samples[-1], h.port))
                if s["time_s"] - begin >= self.settle_min_s - 1e-9:
                    end = _end(data)
                    if not self.probing or end["stable"]:
                        return end
            return None

        def travel(amount):
            self.moved = True
            if self.rotating:
                deg = np.rad2deg(amount / 1000)
                n = max(
                    self.min_turn_steps, int(np.ceil(abs(deg) / (min(1.5, h.port.m["rotation_speed_deg_s"]) * c.dt)))
                )
                for _ in range(n):
                    step(dr=basis * (deg / n))
            else:
                n = max(1, int(np.ceil(abs(amount) / (SLOW_PROBE_MM_S * c.dt))))
                for _ in range(n):
                    step(dx=basis * (amount / n))

        if not self.probing:
            if self.rotating:
                stationary_sample()
            a = len(h.contact_samples)
            travel(self.sign * self.amount)
            if self.rotating:
                turn_end = len(h.contact_samples)
                stationary_sample()
                self.rotations.append(RotationLeg(self.sign * self.amount, a, turn_end, len(h.contact_samples)))
            return CycleResult(self.name, True, True, "returned")
        anchor = stationary_sample()
        if anchor is None:
            return CycleResult(self.name, False, False, "unstable_contact_window", "stable_measurement")
        for sign in (1, -1):
            a = len(h.contact_samples)
            travel(sign * self.amount)
            turn_end = len(h.contact_samples)
            out = stationary_sample()
            b = len(h.contact_samples)
            travel(-sign * self.amount)
            back_end = len(h.contact_samples)
            back = stationary_sample()
            self.legs.append((sign * self.amount, a, b, len(h.contact_samples)))
            if self.rotating:
                self.rotations.append(RotationLeg(sign * self.amount, a, turn_end, b, back_end, len(h.contact_samples)))
            if back is None or out is None:
                return CycleResult(self.name, True, True, "unstable_contact_window")
            if np.any(abs(ref.diff_pose(anchor, back)) > [0.04, 0.04, 0.035, 0.6, 0.6, 0.6]) or np.any(
                abs(back["w"] - anchor["w"]) > [0.5, 0.5, 0.6, 10.0, 10.0, 10.0]
            ):
                return CycleResult(self.name, True, True, "return_drift_exceeded")
        return CycleResult(self.name, True, True, "returned")
