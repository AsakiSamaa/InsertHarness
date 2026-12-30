"""Cross-check a measured peg lift against gripper feedback, with no load model."""

import numpy as np

from src.vision.inhand import rotation
from src.calibration.rig import array, transform


def _pose(state):
    point = array(state["tcp_pos_m"], (3,)) * 1000.0
    quat = array(state["tcp_quat_wxyz"], (4,))
    if not np.isclose(np.linalg.norm(quat), 1.0):
        raise ValueError("invalid measured jaw orientation")
    return point, rotation(quat)


def _source_depth_change(frame, top):
    """Depth behind (+) or in front of (-) the old top. Occlusion is possible."""
    if "measured_depth_m" not in frame:
        return None
    pose = transform(frame["T_world_camera"])
    local = pose[:3, :3].T @ (top - pose[:3, 3] * 1000)
    if local[2] <= 0:
        return None
    uvz = array(frame["K"], (3, 3)) @ local
    u, v = np.rint(uvz[:2] / local[2]).astype(int)
    z = frame["measured_depth_m"]
    if not (0 <= v < z.shape[0] and 0 <= u < z.shape[1]):
        return None
    patch = np.s_[max(0, v - 1) : v + 2, max(0, u - 1) : u + 2]
    depth = z[patch]
    valid = np.isfinite(depth) & (depth > 0)
    if "filled_mask" in frame:
        valid &= ~frame["filled_mask"][patch]
    if not np.any(valid):
        return None
    return float(1000.0 * np.median(depth[valid]) - local[2])


def verify_visual_lift(
    closing_state,
    lifted_state,
    peg_top_mm,
    support_z_mm,
    tip_report,
    *,
    frames=None,
    lifted_at=None,
):
    """Compare two observed lower ends with the motion of the *bare* jaws.

    Call on the first accepted two-camera fit before attaching a tip or moving
    over the hole. The peg initially stands on the measured support. Its bottom
    centre is the point below the measured top, with no assumed part length.
    The tip fit already checks real depth returns, coverage and agreement.
    """
    result = {"confirmed": False, "status": "inconclusive", "views": {}}
    try:
        before, after = array([closing_state["time_s"], lifted_state["time_s"]], (2,))
        if after <= before:
            raise ValueError("need two distinct, ordered gripper poses")
        if not closing_state["open"] or closing_state["holding"]:
            raise ValueError("missing open-jaw reference before closing")
        if not lifted_state["holding"] or lifted_state["open"]:
            result["status"] = "not_held"
            raise ValueError("no gripper object feedback after lifting")
        start, initial_rotation = _pose(closing_state)
        end, final_rotation = _pose(lifted_state)
        top = array(peg_top_mm, (3,))
        base = array([*top[:2], support_z_mm], (3,))
        if top[2] <= base[2]:
            raise ValueError("initial top is not above the measured support")

        predicted = end + final_rotation @ initial_rotation.T @ (base - start)
        result.update(
            hand_delta_mm=(end - start).tolist(),
            source_bottom_mm=base.tolist(),
            predicted_tip_mm=predicted.tolist(),
        )
        if end[2] <= start[2] or predicted[2] <= base[2]:
            result["status"] = "not_lifted"
            raise ValueError("no measured upward hand movement")

        for role in ("external", "wrist"):
            row = result["views"][role] = {}
            if frames is not None:
                frame = frames[role]
                stamp = float(frame["time_s"])
                if (
                    not np.isfinite(stamp)
                    or stamp <= before
                    or (lifted_at is not None and stamp < lifted_at)
                ):
                    raise ValueError(f"{role}: stale image from before the lift")
                row["source_depth_change_mm"] = _source_depth_change(frame, top)
        # Keep the measured source and hand motion when neither tip is visible.
        if tip_report is None:
            raise ValueError("no reliable held tip measurement")
        tips = []
        for role, row in result["views"].items():
            fit = tip_report["views"][role]
            if fit["endpoint"] not in ("lower_edge", "cap_and_lower_edge"):
                raise ValueError(f"{role}: missing measured lower edge")
            tip = array(fit["tip_mm"], (3,))
            tips.append(tip)
            row.update(
                rise_mm=float(tip[2] - base[2]),
                motion_residual_mm=float(np.linalg.norm(tip - predicted)),
            )

        separation = float(np.linalg.norm(tips[0] - tips[1]))
        result["peg_delta_mm"] = (np.mean(tips, axis=0) - base).tolist()
        result["tip_disagreement_mm"] = separation
        # The observed rise must distinguish motion with the jaws from a
        # stationary peg. Use the measured motion and disagreement as scales.
        if all(row["rise_mm"] <= 0 for row in result["views"].values()):
            result["status"] = "not_lifted"
            raise ValueError("observed peg remained at the support")
        for role, row in result["views"].items():
            if row["rise_mm"] <= separation or row["motion_residual_mm"] >= min(
                row["rise_mm"], predicted[2] - base[2]
            ):
                raise ValueError(f"{role}: peg motion does not clearly follow the hand")
        result.update(
            confirmed=True, status="lifted", reason="gripper and two measured peg ends follow lift"
        )
    except (KeyError, TypeError, ValueError, IndexError, ArithmeticError) as exc:
        result["reason"] = str(exc)
    return result
