"""Two pure Agent queries over completed, time-aligned motion observations.

The adapter owns acquisition, tip calibration and actuator permissions. This module
only consumes past measurements. It has no backend or action callbacks.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from numbers import Real
from pathlib import Path

import numpy as np
from tools.contact import wrench_tool as ref
from scipy.spatial.transform import Rotation

U, W = tuple(ref.U), tuple(ref.W)
# H is a proper rotation. Reflecting Z alone would invert torque handedness.
HOLE_FROM_WORLD = Rotation.from_matrix(np.diag([1.0, -1.0, -1.0]))
FRAME = dict(
    reference_frame="fixed_hole_frame",
    moment_reference="peg_tip",
    positive_z="insertion_direction",
    force_convention="environment_on_peg",
)
VALIDITY = "local_same_contact_only"
QUERY_NAMES = ("get_contact_response", "evaluate_candidate_motion")


def schemas():
    return [
        dict(
            name=QUERY_NAMES[0],
            description="Read past contact only. Returns the current tip wrench, previous axial command and measured advance, motion responses and a local Jacobian or explicit missing evidence. Does not move or probe.",
            parameters=dict(type="object", properties={}, additionalProperties=False),
        ),
        dict(
            name=QUERY_NAMES[1],
            description="Read-only. Propose your own relative peg-tip motion in fixed hole axes. Supply exactly all identified inputs (include zeros). Returns conditional endpoint load changes only within measured support, or unavailable. This neither accepts nor executes anything.",
            parameters=dict(type="object", properties={k: dict(type="number") for k in U}, additionalProperties=False),
        ),
    ]


def tip_sample(
    t,
    tcp_m,
    quat_xyzw,
    sensor_m,
    lever_tcp_mm,
    force_world_N,
    torque_world_Nm,
    origin_m=(0.0, 0.0, 0.0),
    hole_from_world=HOLE_FROM_WORLD,
):
    """World-frame tared environmental wrench about the wrist -> moment about moving tip."""
    rot = Rotation.from_quat(quat_xyzw)
    tip = np.asarray(tcp_m) * 1000 + rot.apply(lever_tcp_mm)
    arm = tip - np.asarray(sensor_m) * 1000
    moment = np.asarray(torque_world_Nm) * 1000 - np.cross(arm, force_world_N)
    p = hole_from_world.apply(tip - np.asarray(origin_m) * 1000)
    w = np.r_[hole_from_world.apply(force_world_N), hole_from_world.apply(moment)]
    if not np.isfinite(np.r_[t, p, w]).all():
        raise ValueError("nonfinite_measurement")
    return (float(t), p, hole_from_world * rot, w)


def describe_wrench(values):
    fx, fy, fz, mx, my, mz = values

    def xy(x, y):
        return dict(x=x, y=y, magnitude=np.hypot(x, y))

    return dict(lateral_force_N=xy(fx, fy), axial_force_N=fz, bending_moment_Nmm=xy(mx, my), torsional_moment_Nmm=mz)


def ordered(du, dw):
    return {
        **{"delta_" + k: v for k, v in zip(U, du, strict=True)},
        **{"delta_" + k: v for k, v in zip(W, dw, strict=True)},
    }


def unavailable(reason, axes=(), outputs=(), **extra):
    return dict(
        status="unavailable",
        reason=reason,
        inputs=list(axes),
        outputs=list(outputs),
        unestimated_inputs=[k for k in U if k not in axes],
        J=None,
        n_outbound=0,
        **extra,
    )


def make_packet(w, stable, model, probes=(), **info):
    return ref.clean(
        dict(
            now=dict(w_tip=dict(zip(W, w, strict=True)), stable=bool(stable)),
            local_response=model,
            probes_in_model_order=list(probes),
            **info,
        )
    )


@dataclass
class ResponseTools:
    packet: dict
    history: list
    insertion: dict | None = None

    @classmethod
    def from_log(cls, folder: str | Path, *, auto=False):
        # Pass only completed events/samples through the decision point.
        pkt, ledger = ref.analyze(folder, auto=auto)
        prev = pkt["last_commanded_advance"]
        insertion = (
            None
            if not prev
            else dict(
                commanded_depth_mm=prev["cmd_z_mm"],
                actual_depth_mm=prev["actual_z_mm"],
                progress_ratio=prev["progress_ratio"],
                axial_force_before_N=prev["Fz_N"][0],
                axial_force_after_N=prev["Fz_N"][1],
            )
        )
        probes = {v["id"] for v in pkt["probes_in_model_order"]}
        history = [
            dict(
                id=s["id"],
                phase="outbound" if s["id"] in probes else "other",
                stable=s["stable"],
                **ordered(s["actual_du"], s["dw_tip"]),
            )
            for s in ledger["segments"]
        ]
        return cls(pkt, history, insertion)

    def get_contact_response(self):
        pkt = self.packet
        model = deepcopy(pkt["local_response"])
        model["samples"] = model.pop("n_outbound", 0)
        model["validity"] = VALIDITY
        model.setdefault("rank", None)
        model.setdefault("condition_scaled", None)
        now = pkt.get("now")
        contact = None if not now else describe_wrench([now["w_tip"][k] for k in W])
        info = {
            k: pkt[k]
            for k in (
                "time_s",
                "source",
                "tip_basis",
                "revision",
                "axis_mapping",
                "contact_evidence",
                "measurement_quality",
            )
            if k in pkt
        }
        return ref.clean(
            dict(
                **FRAME,
                **info,
                current_contact=contact,
                current_stable=bool(now and now["stable"]),
                previous_insertion=deepcopy(self.insertion),
                motion_response_history=deepcopy(self.history),
                local_response=model,
            )
        )

    def evaluate_candidate_motion(self, **proposal):
        # The reference implementation tests membership of the *joint* convex hull.
        if (
            not proposal
            or set(proposal) - set(U)
            or any(isinstance(x, bool) or not isinstance(x, Real) or not np.isfinite(x) for x in proposal.values())
        ):
            return dict(status="unavailable", reason="invalid_motion")
        p = self.packet
        m = p["local_response"]
        if m.get("J") is None or m.get("status") not in ("local_estimate", "provisional_contact_unverified"):
            return dict(status="unavailable", reason=m.get("reason") or "no_supported_model")
        if not p.get("now") or not p["now"]["stable"]:
            return dict(status="unavailable", reason="unstable_current_pose")
        if set(proposal) != set(m["inputs"]):
            return dict(status="unavailable", reason="specify_all_and_only_identified_axes", required=m["inputs"])
        if not p.get("probes_in_model_order"):
            return dict(status="unavailable", reason="missing_observed_motion_hull")
        ans = ref.evaluate_candidate(p, proposal)
        if ans["status"] != "conditional_prediction_only":
            return ans
        return dict(
            status=ans["status"],
            predicted_change=ans["delta"],
            predicted_endpoint=ans["endpoint"],
            model_status=ans["model_status"],
            validity=VALIDITY,
            warning=ans["warning"],
        )

    def call(self, name, args):
        if not isinstance(args, dict):
            raise ValueError("expected_object")
        if name == QUERY_NAMES[0] and not args:
            return self.get_contact_response()
        if name == QUERY_NAMES[1]:
            return self.evaluate_candidate_motion(**args)
        raise ValueError("unknown_query_or_arguments")
