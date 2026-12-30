"""Software tare of load-compensated jaw readings in base axes."""

import numpy as np
from scipy.spatial.transform import Rotation


def active_tcp_wrench(port, state, tared):
    """Report the instantaneous compensated wrench about the current task TCP.

    The controller has already shifted the raw moment to the jaw. Apply only
    jaw -> measured tip here, using this packet's orientation. Contact tools
    independently start from the jaw packet and report in hole axes.
    """
    if state["wrench_world"] is None:
        return None
    offset = getattr(port, "offset", None)
    tip = offset is not None
    if tip and not state["holding"]:
        return None
    arm = np.zeros(3)
    if tip:
        q = np.asarray(state["tcp_quat_wxyz"], dtype=float)
        offset = np.asarray(offset, dtype=float)
        if (q.shape != (4,) or not np.isfinite(q).all() or abs(np.linalg.norm(q) - 1) > 1e-5
                or offset.shape != (3,) or not np.isfinite(offset).all()):
            return None
        arm = Rotation.from_quat(q[[1, 2, 3, 0]]).apply(offset) * 0.001
    w = np.asarray(state["wrench_world"], dtype=float)
    jaw = np.asarray(state.get("tcp_pos_m"), dtype=float)
    if w.shape != (6,) or jaw.shape != (3,) or not np.isfinite(np.r_[jaw, w]).all():
        return None
    delta = None
    if tared is not None:
        force = tared["force_N"]
        delta = dict(force_N=force, moment_Nm=tared["moment_Nm"] - np.cross(arm, force))
    return dict(time_s=state["time_s"], axes="base", about="peg_tip" if tip else "jaw_center",
                position_m=jaw + arm, hand_to_tip_mm=offset,
                force_N=w[:3], moment_Nm=w[3:] - np.cross(arm, w[:3]),
                tared=delta, origin_verified=getattr(port, "fit", {}).get("geometry_origin_verified") is True)


def tare_delta(port, state):
    """Subtract the compensated free-space wrench once at the same jaw origin."""
    ref = port.reference
    if (
        ref is None
        or state["wrench_world"] is None
        or getattr(port, "fault", None)
        or state.get("limited", False)
        or state.get("fault")
    ):
        return None
    diff = np.asarray(state["wrench_world"]) - ref
    if diff.shape != (6,) or not np.isfinite(diff).all():
        return None
    info = getattr(port, "tare_info", None)
    if info is not None and info["holding"] != state["holding"]:
        return None
    if info is not None and "hand_to_tip_mm" in info:
        if not np.array_equal(info["hand_to_tip_mm"], getattr(port, "offset", None)):
            return None
    if info is not None and info.get("time_s") is not None:
        if not np.isfinite(state["time_s"]) or state["time_s"] < info["time_s"]:
            return None
    return diff


def tared_wrench(port, state):
    diff = tare_delta(port, state)
    if diff is None:
        return None
    info = getattr(port, "tare_info", None)
    angle = age = None
    if info is not None and info.get("time_s") is not None:
        age = state["time_s"] - info["time_s"]
    if info is not None and info.get("jaw_quat_wxyz") is not None:
        dot = np.dot(info["jaw_quat_wxyz"], state["tcp_quat_wxyz"])
        angle = float(np.rad2deg(2 * np.arccos(np.clip(abs(dot), 0, 1))))
    return dict(
        force_N=diff[:3],
        moment_Nm=diff[3:],
        axes="base",
        about="jaw_center",
        origin_verified=getattr(port, "fit", {}).get("geometry_origin_verified") is True,
        rotation_since_tare_deg=angle,
        age_s=age,
        reference=info,
        force_norm_N=float(np.linalg.norm(diff[:3])),
        moment_norm_Nm=float(np.linalg.norm(diff[3:])),
    )
