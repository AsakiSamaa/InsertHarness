"""Read-only contact evidence. Inputs are sensor summaries, never simulator contacts or success."""

from copy import deepcopy

import numpy as np

from tools.contact.response_tools import ref


def moment_balance(model, bend):
    """Local angular zero-load intercept. Only an apparent tilt, not observed part orientation."""
    if model.get("J") is None or model.get("status") not in ("local_estimate", "provisional_contact_unverified"):
        return dict(available=False, reason=model.get("reason", "unavailable"))
    if model.get("inputs") != ["rx_mrad", "ry_mrad"] or model.get("outputs") != ["Mx_Nmm", "My_Nmm"]:
        return dict(available=False, reason="need_biaxial_rotation_response")
    J = np.asarray(model["J"], float)
    if J.shape != (2, 2) or not np.all(np.isfinite(J)) or np.linalg.cond(J) > 25:
        return dict(available=False, reason="ill_conditioned_moment_response")
    # Restoring contact must oppose motion. A torque bias must not be interpreted as known tilt.
    if np.max(np.linalg.eigvalsh((J + J.T) / 2)) >= 0:
        return dict(available=False, reason="not_restoring")
    apparent = np.linalg.solve(J, np.asarray(bend, float))
    return ref.clean(
        dict(
            available=True,
            apparent_angular_error_mrad=apparent,
            meaning="local load imbalance under linear restoring contact, not a calibrated tilt angle",
        )
    )


def evaluate_contact_state(packet, *, measured_tip_h_mm, visible_reach_mm, history):
    """Project the measured wrench and motion history into the tip frame."""
    w = packet["current_contact"]
    if w is None:
        return dict(status="unavailable", reason="no_completed_contact")
    m = deepcopy(packet["local_response"])
    axial = -float(w["axial_force_N"])
    lateral = w["lateral_force_N"]["magnitude"]
    bend = w["bending_moment_Nmm"]
    z = float(measured_tip_h_mm[2])
    reach = float(visible_reach_mm)
    if not np.isfinite([z, reach]).all() or reach < 0:
        raise ValueError("invalid_measured_geometry")
    # Tip lever is estimated by RGB-D; it is not a nominal insertion length.
    result = dict(
        status="evidence_only",
        revision=packet["revision"],
        frame="estimated mouth H, positive Z down, environment on part",
        tip_H_mm=measured_tip_h_mm,
        estimated_advance_below_mouth_mm=z,
        fraction_of_visible_reach=z / reach if reach else None,
        depth_caveat="Fixed tip TCP has no observed jaw-to-tip reach" if not reach else "visual estimate with grasp/calibration uncertainty, fraction is not fraction of full insertion",
        stable=packet["current_stable"],
        current_contact=w,
        previous_insertion=packet["previous_insertion"],
        support=dict(
            compression_N=axial,
            transverse_to_compression=lateral / axial if axial > 0.25 else None,
            bending_over_compression_mm=bend["magnitude"] / axial if axial > 0.25 else None,
        ),
        motion_evidence=deepcopy(history),
        local_response=m,
        angular_balance=moment_balance(m, [bend["x"], bend["y"]]),
        recent_changes=deepcopy(packet["motion_response_history"][-4:]),
    )
    return ref.clean(result)
