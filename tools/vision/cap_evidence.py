"""Measure a cap in an existing RGB-D pair. Kinematics only locate the crop."""

from __future__ import annotations

import numpy as np

from src.vision.circle_fit import project_box
from tools.vision.vision_evidence import measure_feature


def cap_prediction(jaw, grasp, length):
    """Approximate the cap at exposure from the last measured shaft in jaw axes."""
    if length is None or grasp.get("axis") is None or grasp.get("hand_to_tip_mm") is None:
        return None
    jaw = np.asarray(jaw)
    lever = np.asarray(grasp["hand_to_tip_mm"]) - length * np.asarray(grasp["axis"])
    return jaw[:3, 3] * 1000 + jaw[:3, :3] @ lever


def _fit(obs, predicted, radius):
    # The wrist shape fitter already measured the cap for pre-held FINEST parts.
    shaft = obs.measurements.get("shape", {}).get("held") or {}
    if shaft.get("cap_mm") is not None:
        return dict(center_mm=shaft["cap_mm"], source="wrist_rgbd", views=["wrist"])
    if predicted is None or not radius:
        return dict(issues=["no_cap_prediction"])
    boxes = {}
    for name, frame in obs.frames.items():
        try:
            box = project_box(frame, predicted, radius)
        except ValueError:
            continue
        h, w = frame["rgb"].shape[:2]
        if box[0] < w and box[1] < h and box[2] > 0 and box[3] > 0:
            boxes[name] = box
    if not boxes:
        return dict(issues=["cap_outside_views"])
    return measure_feature(obs.frames, dict(target="peg", boxes=boxes), "top_face",
                           radius_hint_mm=radius)


def cap_evidence(obs, hole, peg, predicted, *, unavailable=None):
    """Report the vertical distance above a previously measured visual rim plane."""
    rim = hole.get("center_mm")
    length = peg.get("peg_length_mm")
    problems = []
    data = dict(
        obs_id=obs.id if obs else None, cap_center_mm=None, source=None, views=[], confidence=None,
        rim_center_mm=None if rim is None else np.asarray(rim).tolist(),
        rim_obs_id=hole.get("obs_id"), rim_measurement_id=hole.get("result_id"),
        peg_id=peg.get("id"), peg_length_mm=None if length is None else float(length),
        length_source=peg.get("length_source"), visible_length_mm=None, visual_depth_mm=None,
        cap_offset_xy_mm=None, issues=problems,
    )
    if unavailable or obs is None:
        problems.append(unavailable or "no_observation")
        return data
    if rim is None:
        problems.append("no_selected_visual_rim")
    if length is None:
        problems.append("no_measured_peg_length")
    try:
        fit = _fit(obs, predicted, peg.get("radius_mm"))
    except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
        problems.append(str(exc)[:160])
        return data
    problems.extend(fit.get("issues", []))
    if fit.get("center_mm") is None:
        if not problems:
            problems.append("cap_not_observed")
        return data
    cap = np.asarray(fit["center_mm"])
    data.update(cap_center_mm=cap.tolist(), views=list(fit["views"]),
                source=fit["source"], confidence=fit.get("confidence"))
    if rim is not None:
        delta = cap - rim
        data["cap_offset_xy_mm"] = delta[:2].tolist()
        # A separate peg standing next to the fixture has no exposed length
        # relative to this aperture, even when both heights are measurable.
        if (hole.get("radius_mm") and peg.get("radius_mm")
                and np.linalg.norm(delta[:2]) > hole["radius_mm"] + peg["radius_mm"]):
            problems.append("cap_and_rim_disjoint")
        else:
            data["visible_length_mm"] = float(delta[2])
            if length is not None:
                data["visual_depth_mm"] = float(length - delta[2])
    return data
