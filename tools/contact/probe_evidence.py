"""Sensor-only records of signed probe excursions. Matrix validity is a separate field."""

import numpy as np

from tools.contact.response_tools import U, ref


def signed_response(axis, command, start, out, returned):
    """H pose and wrench deltas. The return residual is relative to the SAME leg's start."""
    du = ref.diff_pose(start, out)
    dw = out["w"] - start["w"]
    i = U.index(axis)
    norm = np.linalg.norm
    item = dict(
        axis=axis,
        commanded=command,
        actual_H_mm_mrad=du,
        response=dict(
            delta_wrench_H_N_Nmm=dw,
            lateral_force_change_N=norm(out["w"][:2]) - norm(start["w"][:2]),
            bending_moment_change_Nmm=norm(out["w"][3:5]) - norm(start["w"][3:5]),
            axial_progress_mm=du[2],
        ),
        stable_start=bool(start["stable"]),
        stable_outbound=bool(out["stable"]),
        return_drift=None,
    )
    if i >= 3:
        item.update(probe_type="rotation", actual_rotation_deg=np.rad2deg(du[i] / 1000))
    else:
        item.update(probe_type="translation", actual_translation_mm=du[i])
    if returned is not None:
        drift = ref.diff_pose(start, returned)
        load = returned["w"] - start["w"]
        item["return_drift"] = dict(
            position_mm=norm(drift[:3]),
            rotation_deg=np.rad2deg(norm(drift[3:]) / 1000),
            force_N=norm(load[:3]),
            moment_Nmm=norm(load[3:]),
            axial_progress_mm=drift[2],
            stable=bool(returned["stable"]),
        )
    return ref.clean(item)


def matrix_status(model):
    """Never discard the measurements or promote an invalid fit."""
    ok = model.get("J") is not None
    return dict(
        available=ok,
        status=model["status"],
        reason=None if ok else model.get("reason", "unavailable"),
        issues=list(model.get("issues", ())),
    )


def no_probe(plane, reason, *, stable, compression):
    """A refused request has no probe observation. An earlier fit does not belong to this request."""
    required = None
    if reason == "need_stable_axial_contact":
        required = "stable_axial_contact"
        reason = "insufficient_axial_preload" if compression <= 0.35 else "unstable_axial_contact"
    invalid = reason in ("invalid_probe_arguments", "one_tool_per_turn", "call_evaluate_contact_state_first")
    return dict(
        plane=plane,
        event="tool_error" if invalid else "probe_rejected",
        executed=False,
        observation_available=False,
        reason=reason,
        required_condition=required,
        stable=stable,
        compression_N=compression,
        trials=[],
        local_matrix=None,
    )
