"""Presentation-only adapters. No controls, simulated state or inferred contact labels."""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation


def feed_trace(trace):
    """Project measurements before deriving receipts, queries and alignment history.

    Internal diagnostics remain in the local action record. Legacy traces may
    lack the measurements needed to distinguish two ways of stopping.
    """
    if not trace:
        return None
    fields = (
        "resumed", "force_reference", "target_depth_mm", "travel_limit_mm", "abort",
        "peak_tip_bending_nmm", "final_tip_bending_nmm", "align_limit_deg", "align_saturated",
        "samples", "elapsed_s", "feed_mm_s", "timeout_s", "first_contact_mm", "pattern",
        "search_started", "search_samples", "measured_sweep_mm", "requested_radius_mm",
        "axial_control", "axial_resistance_N", "peak_axial_n", "mean_axial_n",
        "peak_lateral_n", "peak_moment_nm", "radius_mm", "final_offset_mm", "tilt_deg",
    )
    measured = {k: trace[k] for k in fields if k in trace}
    reason = trace.get("reason")
    observation = trace.get("stop_observation")
    if reason in ("seated", "bottom_candidate", "jam"):
        measured["reason"] = (observation or {}).get("condition", "feed_stopped")
        measured["stop_observation"] = observation
    else:
        measured["reason"] = "load_outside_surface_window" if reason == "unexpected_surface" else reason
    return measured


def feed_record(feed):
    """Keep the measured part of the last feed when changing reference frames."""
    if not feed:
        return None
    fields = ("inserted_depth", "tip_after_mm", "unloaded_mm", "end_policy", "abort", "replan_required")
    return dict({k: feed[k] for k in fields if k in feed},
                force_trace_summary=feed_trace(feed.get("force_trace_summary")))


def wrench_report(row):
    active = row.get("active_tcp")

    def components(force, moment):
        if force is None or moment is None:
            return None
        return dict(force_N=np.asarray(force).tolist(), torque_Nmm=(np.asarray(moment) * 1000).tolist())

    world = row.get("world")
    if active:
        value = components(active["force_N"], active["moment_Nm"])
        tared = active.get("tared")
    else:
        value = components(world[:3], world[3:]) if world is not None else None
        tared = row.get("tared")
    return dict(
        timestamp=row.get("time_s"),
        frame="base" if value else None,
        axes="base +X,+Y,+Z",
        origin=active["about"] if active else ("jaw_center" if value else None),
        position_m=active.get("position_m") if active else None,
        source="active_tcp" if active else "world",
        source_units="N,Nm",
        raw_sensor=row.get("raw"),
        raw_origin="sensor",
        raw_units=row.get("raw_units"),
        raw_source="force.raw before payload model",
        origin_verified=active.get("origin_verified") if active else None,
        valid=value is not None,
        issues=[] if value else ["no_compensated_wrench"],
        tared=components(tared["force_N"], tared["moment_Nm"]) if tared else None,
        reference_valid=bool(tared and row.get("reference_valid")),
        **(value or dict(force_N=None, torque_Nmm=None)),
    )


def contact_report(host, log, ref_id, cycle=None, result=None):
    """Project existing windows only. Never inject an old probe into a refused attempt."""
    from tools.contact.response_tools import U, W
    from skills.decision_contact import _sample, returned_leg

    response = log.query("get_contact_response")
    previous = response.get("motion_evidence", {})
    rows = list(getattr(host, "contact_samples", []) or [])
    delta = log.history[-1] if log.history and log.history[-1]["id"] == log.revision else {}
    history = dict(
        history_ref=ref_id,
        revision=log.revision,
        frame="H=(base X,-Y,-Z), origin at mouth",
        moment_origin="peg_tip",
        units="mm,mrad,N,Nmm",
        axis_order=["x", "y", "z", "rx", "ry", "rz"],
        actual_delta_pose=[delta["delta_" + k] for k in U] if delta else None,
        delta_wrench=[delta["delta_" + k] for k in W] if delta else None,
        issues=[] if log.state else ["no_completed_contact_observation"],
        window=[rows[0]["time_s"], rows[-1]["time_s"]] if rows else None,
        motion=previous,
        response=response,
        validity="completed_pre_unload" if log.state else "unavailable",
    )
    trace = previous.get("axial_trace")
    if trace:
        history.update(stop_reason=trace["reason"], stop_observation=trace.get("stop_observation"))
    if not cycle or cycle.name != "probe_contact":
        return history
    result = result or {}
    reason = result.get("reason")
    legs = []

    def sample(index):
        if not index or index < 1 or index > len(rows):
            return None
        raw = rows[index - 1]
        t, p, r, w = _sample(raw, host.port)
        return dict(
            timestamp=t,
            jaw_base_m=raw["tcp_pos_m"],
            jaw_quat_wxyz=raw["tcp_quat_wxyz"],
            tip_H_mm=p,
            rotation_H_xyzw=r.as_quat(),
            tip_wrench_H_N_Nmm=w,
        )

    observed = [v for v in log.probes if v["revision"] == log.revision]
    for i, (cmd, a, b, c) in enumerate(cycle.legs):
        info = observed[i] if i < len(observed) else {}
        start, end, back = sample(a), sample(b), sample(c)
        valid = bool(start and end and back and reason == "returned" and returned_leg(info))
        legs.append(
            dict(
                direction="+" if cmd > 0 else "-",
                command=cmd,
                axis=cycle.axis,
                start=start,
                end=end,
                back=back,
                actual_delta_pose=info.get("actual_H_mm_mrad"),
                delta_wrench=(info.get("response") or {}).get("delta_wrench_H_N_Nmm"),
                return_error=info.get("return_drift") if back else None,
                validity="paired" if valid else "not_comparable",
                issues=[]
                if valid
                else [
                    "missing_return"
                    if not back
                    else reason
                    if reason and reason != "returned"
                    else "unstable_or_missing_evidence"
                ],
                delta_source="existing plateau or terminal sample",
                sample_source="actual last packet per leg",
            )
        )
    history.update(
        probe_id=ref_id,
        executed=bool(result.get("executed")),
        observation_available=bool(legs),
        stop_reason=reason,
        required_condition=result.get("required_condition"),
        legs=legs,
        validity="paired" if len(legs) == 2 and all(x["validity"] == "paired" for x in legs) else "not_comparable",
    )
    if history["validity"] != "paired":
        history["issues"].append(reason if reason and reason != "returned" else "incomplete_or_unstable_pair")
        history["response"] = dict(
            response, local_response=dict(status="unavailable", J=None, reason=history["issues"][-1])
        )
    return history


def compact_contact_receipt(receipt):
    """Send one summary per action. Keep the unmodified public receipt for inspect."""
    if not receipt or receipt["skill"] in ("get_contact_response", "inspect"):
        return receipt
    raw = receipt["data"]
    if "history_ref" not in raw or "motion" not in raw:
        return receipt
    data = {k: v for k, v in raw.items() if k not in ("response", "motion", "legs")}
    if "legs" in raw:
        data["legs"] = []
        for leg in raw["legs"]:
            small = dict(leg)
            for point in ("start", "end", "back"):
                sample = leg[point]
                if sample:
                    small[point] = dict(timestamp=sample["timestamp"], tip_wrench_H_N_Nmm=sample["tip_wrench_H_N_Nmm"])
            data["legs"].append(small)
    return dict(receipt, data=data)


def _vector(value):
    xyz = np.asarray(value, dtype=float)
    return xyz if xyz.shape == (3,) and np.isfinite(xyz).all() else None


def shaft_evidence(report, jaw_rotation, tolerance=None):
    """Keep the axis and endpoint independent. Disagreement is reported in mm."""
    directions, quality = [], {}
    for role, view in report.get("views", {}).items():
        quality[role] = dict(view)
        a = _vector(view.get("axis_down"))
        if a is not None and np.linalg.norm(a):
            directions.append(a / np.linalg.norm(a))
            quality[role]["tilt_from_vertical_deg"] = float(np.rad2deg(np.arctan2(np.linalg.norm(a[:2]), -a[2])))
    axis = None
    if directions:
        mean = np.mean(directions, axis=0)
        if np.linalg.norm(mean):
            axis = jaw_rotation.T @ (mean / np.linalg.norm(mean))
    lever = _vector(report.get("hand_to_tip_mm"))
    issues = []
    if lever is None:
        issues.append("tip_unobserved")
    if axis is None:
        issues.append("axis_unobserved")
    return dict(
        status="measured" if lever is not None else "axis_only" if axis is not None else "unmeasured",
        issues=issues,
        views=quality,
        rejected=report.get("rejected", {}),
        frame="jaw",
        reference="lower shaft end center",
        source="fit_shaft",
        axis=axis,
        hand_to_tip_mm=lever,
        difference_mm=report.get("difference_mm"),
    )


def alignment(jaw, grasp, hole):
    """Project only observable components. Seeing the tip does not establish engagement."""
    H = np.diag([1.0, -1.0, -1.0])
    out = dict(
        engaged=None, insert_depth_mm=None, tip_offset_xy_mm=None, signed_tip_s_mm=None,
        tilt_deg=None, axis=None, axis_at_mouth_xy_mm=None, tip_base_mm=None,
        reference="lower shaft end center", issues=[], frame="H=(base X,-Y,-Z) horizontal mouth assumption",
        source="jaw FK + measured hand transform", observed_bore_axis=None, bore_yaw=None,
        engagement_issues=["no_independent_engagement_evidence"],
    )
    lever = _vector((grasp or {}).get("hand_to_tip_mm"))
    axis = _vector((grasp or {}).get("axis"))
    mouth = _vector((hole or {}).get("center_mm"))
    if lever is None:
        out["issues"].append("need_current_grasp_transform")
    else:
        out["tip_base_mm"] = jaw[:3, 3] * 1000 + jaw[:3, :3] @ lever
    if axis is None:
        out["issues"].append("need_axis")
    else:
        axis = H @ jaw[:3, :3] @ axis
        out.update(axis=axis, tilt_deg=np.rad2deg(np.arctan2(np.linalg.norm(axis[:2]), axis[2])))
    if mouth is None:
        out["issues"].append("need_measured_mouth")
    elif lever is not None:
        d = H @ (out["tip_base_mm"] - mouth)
        out.update(tip_offset_xy_mm=d[:2], signed_tip_s_mm=d[2])
        if axis is not None and abs(axis[2]) > 1e-9:
            out["axis_at_mouth_xy_mm"] = d[:2] - axis[:2] * d[2] / axis[2]
    return out


def verification(sample):
    """Report observations, without scoring the agent or assuming a stop means seating."""
    feed = sample.get("insertion") or {}
    trace = feed_trace(feed.get("force_trace_summary")) or {}
    lost = (sample.get("hand") or {}).get("dm_grasp") == 3
    cap = sample.get("cap") or {}
    depth = feed.get("inserted_depth")
    return dict(
        holding=False if lost else sample.get("holding"),
        slip_detected=True if lost else None,
        stop_reason=trace.get("reason"),
        stop_observation=trace.get("stop_observation"),
        target_depth_mm=trace.get("target_depth_mm"),
        insert_depth_mm=depth,
        depth_source="last_guarded_feed" if depth is not None else None,
        visual_depth_mm=sample.get("visual_depth_mm"),
        visual_issue=sample.get("visual_issue"),
        cap_center_mm=cap.get("center_mm"),
        confidence=cap.get("confidence"),
        issues=["drop_reported"] if lost else [],
    )


def jaw_pose(state):
    pose = np.eye(4)
    pose[:3, :3] = Rotation.from_quat(np.asarray(state["tcp_quat_wxyz"])[[1, 2, 3, 0]]).as_matrix()
    pose[:3, 3] = state["tcp_pos_m"]
    return pose
