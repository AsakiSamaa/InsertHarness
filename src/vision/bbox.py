"""Visual tool catalog, image prompts and RGB-D measurements for upright peg pickup."""

from __future__ import annotations

import hashlib
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from src.calibration.rig import array, transform

ROLES = ("external", "wrist")
BOXES = (
    "[external_left,top,right,bottom,wrist_left,top,right,bottom] tight XYXY boxes "
    "in native rectified pixels, right/bottom exclusive. Requires both views. "
)
PARTS = {
    "coarse_bbox": "peg",
    "coarse_hole": "hole",
    "bbox_grasp": "peg",
    "circle_peg": "peg",
    "bbox_hole": "hole",
    "circle_hole": "hole",
}
BOX_TOOLS = {
    "coarse_bbox": BOXES
    + "Fast raw RGB-D at peg top, no SAM. Observation only. Cannot authorize grasp.",
    "coarse_hole": BOXES
    + "Fast raw RGB-D around the hole mouth, no SAM. Preview only. Cannot authorize transfer.",
    "bbox_grasp": BOXES + "SAM 2.1 + depth on the peg TOP face only. Measure, no motion.",
    "bbox_hole": BOXES
    + "SAM 2.1 + rim depth. Measure the opening centre and diameter after peg measurement.",
    "circle_peg": BOXES
    + "Fit peg TOP circle from RGB edges on the measured plane. No SAM or motion.",
    "circle_hole": BOXES + "Fit the fixture aperture circle and rim height after peg measurement.",
    "inspect_alignment": "[] above_unreferenced only. Reproject the previously measured hole, "
    "refit the visible rim in both views and report XY correction or visibility loss. No motion.",
    "align_xy": "[] above_unreferenced after accepted inspect_alignment. Recheck and correct "
    "at most 0.5 mm horizontally while clear, without pressing. Reinspect with fresh frames before each correction.",
    "observe_closer": "[distance_mm] when offered. Choose 2..view_plan.approach_limit_mm. "
    "One decision can span multiple locally checked moves. Reassess from the new image.",
    "change_view": "[direction, distance_mm] when offered in view_plan.change_view. "
    "Select an available direction (1 +X, 2 -X, 3 +Y, 4 -Y, 5 +Z in base) and "
    "2..its max_step_mm. Translate open jaws for parallax or a wider view, then redetect.",
    "continue_view": "[step_mm] from 2 to the latest max_step_mm, only when can_continue=true. "
    "Keep the previous peg localization for one open-hand segment if new images agree with it. "
    "Choose a fresh measurement to relocalize and adjust. New boxes are required before grasp.",
}
CHECKSUM = "6d1aa6f30de5c92224f8172114de081d104bbd23dd9dc5c58996f0cad5dc4d38"


@dataclass(frozen=True)
class Target:
    center_mm: np.ndarray
    radius_mm: float  # measured on the horizontal top or rim plane


class SAM2Small:
    """One local SAM 2.1 predictor per harness, running outside the servo loop."""

    def __init__(self, root=".models", device="cuda"):
        root = Path(root).resolve()
        checkpoint = root / "sam2.1_hiera_small.pt"
        digest = hashlib.sha256()
        with checkpoint.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != CHECKSUM:
            raise ValueError("unexpected SAM 2.1 Small checkpoint")
        sys.path.insert(0, str(root / "sam2-source"))
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor

        model = build_sam2(
            "configs/sam2.1/sam2.1_hiera_s.yaml",
            str(checkpoint),
            device=device,
            apply_postprocessing=False,
        )
        self.predictor = SAM2ImagePredictor(model)

    def __call__(self, rgb, box):
        import torch

        # A small wrist feature can be twelve pixels across. Encode a local crop.
        l, t, r, b = box
        size = max(80, 6 * max(r - l, b - t))
        x = max(0, (l + r - size) // 2)
        y = max(0, (t + b - size) // 2)
        crop = np.ascontiguousarray(rgb[y : y + size, x : x + size])
        with torch.inference_mode():
            self.predictor.set_image(crop)
            masks, scores, _ = self.predictor.predict(
                box=np.array([l - x, t - y, r - x, b - y]), multimask_output=False
            )
        result = np.zeros(rgb.shape[:2], bool)
        result[y : y + size, x : x + size] = masks[0] > 0
        return result, float(scores[0])


def boxes_for(frames, args):
    if (
        not isinstance(args, (tuple, list))
        or len(args) != 8
        or not all(type(x) in (int, float) and 0 <= x <= 10000 and int(x) == x for x in args)
    ):
        raise ValueError("expected two complete XYXY boxes in integer pixels")
    boxes = {}
    for k, role in enumerate(ROLES):
        h, w = frames[role]["rgb"].shape[:2]
        l, t, r, b = map(int, args[4 * k : 4 * k + 4])
        if not (0 < l < r < w and 0 < t < b < h and min(r - l, b - t) >= 6):
            raise ValueError(f"{role} box is outside the image, clipped or too small")
        boxes[role] = (l, t, r, b)
    return boxes


def _points(frame, pixels):
    v, u = np.nonzero(pixels)
    z = frame["measured_depth_m"][v, u]
    ok = np.isfinite(z) & (z > 0)
    if "filled_mask" in frame:
        ok &= ~frame["filled_mask"][v, u]
    if ok.sum() < 10 or ok.sum() < pixels.sum() * 0.35:
        raise ValueError("insufficient measured depth")
    k = array(frame["K"], (3, 3))
    pose = transform(frame["T_world_camera"])
    rays = np.column_stack((u[ok], v[ok], np.ones(ok.sum()))) @ np.linalg.inv(k).T
    xyz = (pose[:3, 3] + (rays * z[ok, None]) @ pose[:3, :3].T) * 1000
    return xyz


def _mask_footprint(frame, u, v, height):
    """Back-project pixel cells onto the horizontal plane and integrate area in mm²."""
    pose = transform(frame["T_world_camera"])
    origin = pose[:3, 3] * 1000
    k = array(frame["K"], (3, 3))
    mapping = pose[:3, :3] @ np.linalg.inv(k)
    rays = np.column_stack((u, v, np.ones(len(u)))) @ mapping.T
    dz = height - origin[2]
    if np.any(abs(rays[:, 2]) < 1e-6) or np.any(rays[:, 2] * dz <= 0):
        raise ValueError("invalid mask plane")
    points = origin + rays * (dz / rays[:, 2:3])
    # The area Jacobian varies across an oblique mask. A constant pixel scale
    # or an image-space centroid would bias the radius and the centre.
    weights = abs(np.linalg.det(mapping)) * dz**2 / abs(rays[:, 2]) ** 3
    center = np.average(points, axis=0, weights=weights)
    radius = float(np.sqrt(weights.sum() / np.pi))
    pixel = k @ (pose[:3, :3].T @ (center - origin))
    return center, radius, pixel[:2] / pixel[2]


def peg_support(frame, center, radius):
    """Find the tabletop in an XY annulus around the observed upright shaft.

    A long peg viewed obliquely can put its base well outside the top crop.
    Project the measured depth to base XY first, without guessing a base pixel
    from a nominal peg length. Recover Z only for the surrounding raw returns.
    """
    pose = transform(frame["T_world_camera"])
    origin = pose[:3, 3] * 1000
    mapping = pose[:3, :3] @ np.linalg.inv(array(frame["K"], (3, 3)))
    z = frame.get("measured_depth_m")
    if z is None:
        raise ValueError("no raw depth for support")
    valid = np.isfinite(z) & (z > 0)
    if "filled_mask" in frame:
        valid &= ~frame["filled_mask"]
    if "valid_mask" in frame:
        valid &= frame["valid_mask"]
    v, u = np.ogrid[: z.shape[0], : z.shape[1]]
    distance2 = np.zeros(z.shape)
    with np.errstate(invalid="ignore"):
        for axis in (0, 1):
            a, b, c = mapping[axis]
            distance2 += ((a * u + b * v + c) * z * 1000 + origin[axis] - center[axis]) ** 2
    # Start just outside the observed shaft. Where edge pixels mix the shaft
    # and desk, widen the local sample according to the observed height spread.
    v, u = np.nonzero(valid & (distance2 > radius**2))
    a, b, c = mapping[2]
    heights = origin[2] + (a * u + b * v + c) * z[v, u] * 1000
    below = heights < center[2]
    if not below.any():
        raise ValueError("no observed support below cap")
    heights = heights[below]
    distance = np.sqrt(distance2[v[below], u[below]])
    near = distance.min()
    initial = heights[distance <= near + 2 * radius]
    spread = np.median(abs(initial - np.median(initial)))
    reach = near + 2 * (radius + spread)
    support = heights[distance <= reach]
    level = float(np.median(support))
    return {
        "support_z_mm": level,
        "support_mad_mm": float(np.median(abs(support - level))),
        "support_pixels": len(support),
        "support_nearest_mm": float(near),
        "support_reach_mm": float(reach),
        "exposed_length_mm": float(center[2] - level),
    }


def _measure(frame, box, target, segment, masks, role):
    l, t, r, b = box
    rgb = frame["rgb"]
    prompt = np.zeros(rgb.shape[:2], bool)
    prompt[t:b, l:r] = True
    if segment is None:
        mask, score = prompt, None
    else:
        mask, score = segment(rgb, box)
        if mask.shape != prompt.shape or mask.dtype != bool or not np.isfinite(score):
            raise ValueError("invalid segmentation result")
    if masks is not None:
        masks[role] = mask
    v, u = np.nonzero(mask)
    if len(u) < 16 or (mask & prompt).sum() < max(0.30 * prompt.sum(), 0.80 * len(u)):
        raise ValueError("mask missing, sparse or spilling outside prompt")
    cx, cy = float(u.mean()), float(v.mean())
    if not mask[round(cy), round(cx)] or (score is not None and score < 0.75):
        raise ValueError("unreliable target mask")
    if target == "peg":
        region = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    else:
        # The depth at the center of an opening may be from the bottom.
        d = max(2, round(min(r - l, b - t) * 0.35))
        region = (
            cv2.dilate(mask.astype(np.uint8), np.ones((2 * d + 1, 2 * d + 1), np.uint8)) > 0
        ) & ~mask
    xyz = _points(frame, region)
    z = np.median(xyz[:, 2])
    if segment is None:
        # The box gives an approach direction, without assuming a filled disk.
        pose = frame["T_world_camera"]
        ray = pose[:3, :3] @ np.linalg.solve(frame["K"], [cx, cy, 1])
        origin = pose[:3, 3] * 1000
        if abs(ray[2]) < 1e-6 or (z - origin[2]) / ray[2] <= 0:
            raise ValueError("invalid center depth")
        center = origin + ray * ((z - origin[2]) / ray[2])
    else:
        center, radius, (cx, cy) = _mask_footprint(frame, u, v, z)
    result = {
        "box": box,
        "center_px": [cx, cy],
        "mask_pixels": len(u),
        "score": score,
        "center_mm": center,
        "measured_pixels": len(xyz),
        "height_mad_mm": np.median(abs(xyz[:, 2] - z)),
    }
    if segment is not None:
        result.update(radius_mm=radius, diameter_mm=2 * radius)
        if target == "peg":
            result.update(peg_support(frame, center, radius))
    return result


def propose(frames, target, args, job, segment, *, masks=None):
    """Camera-local checks followed by independent 3-D agreement. Never sends a command."""
    if target not in ("peg", "hole"):
        raise ValueError("unknown target")
    boxes = boxes_for(frames, args)
    views, issues = {}, []
    for role in ROLES:
        try:
            item = _measure(frames[role], boxes[role], target, segment, masks, role)
        except (ValueError, np.linalg.LinAlgError) as exc:
            issues.append(f"{role}: {exc}")
            continue
        views[role] = item
    if job is None or segment is None:
        result = {"views": views, "issues": issues, "accepted": False, "method": "bbox"}
        if len(views) == 2:
            a, b = [views[k]["center_mm"] for k in ROLES]
            result["difference_mm"] = float(np.linalg.norm(a - b))
        return result
    report = compare_views(views, issues, target, job)
    report["method"] = "sam2"
    return report


def compare_views(views, issues, target, job):
    """Apply the same depth, workpiece and independent-view checks to each method."""
    tol = job["max_view_disagreement_mm"]
    nominal_diameter = job.get(target + "_diameter_mm")
    nominal_length = job.get("peg_length_mm")
    for role, item in views.items():
        if nominal_diameter is not None and abs(item["radius_mm"] - nominal_diameter / 2) > tol:
            issues.append(f"{role}: radius inconsistent with work order")
        if item["height_mad_mm"] > tol:
            issues.append(f"{role}: unreliable target height")
        if target == "peg":
            if item["support_mad_mm"] > tol:
                issues.append(f"{role}: unreliable support height")
            length = item["exposed_length_mm"]
            if length <= tol:
                issues.append(f"{role}: peg top indistinguishable from support")
            if nominal_length is not None and abs(length - nominal_length) > tol:
                issues.append(f"{role}: inconsistent exposed peg length")
    result = {"views": views, "issues": issues, "accepted": False}
    if len(views) != 2:
        return result
    a, b = [views[k] for k in ROLES]
    delta = a["center_mm"] - b["center_mm"]
    result.update(xy_difference_mm=np.linalg.norm(delta[:2]), difference_mm=np.linalg.norm(delta))
    if result["difference_mm"] > tol:
        issues.append("inconsistent camera estimates")
    if abs(a["radius_mm"] - b["radius_mm"]) > tol:
        issues.append("inconsistent fitted radii")
    if target == "peg":
        if abs(a["support_z_mm"] - b["support_z_mm"]) > tol:
            issues.append("inconsistent support estimates")
        if abs(a["exposed_length_mm"] - b["exposed_length_mm"]) > tol:
            issues.append("inconsistent measured peg lengths")
    if not issues:
        radius = (a["radius_mm"] + b["radius_mm"]) / 2
        result.update(
            accepted=True,
            center_mm=(a["center_mm"] + b["center_mm"]) / 2,
            radius_mm=radius,
            diameter_mm=2 * radius,
        )
        if target == "peg":
            result["support_z_mm"] = (a["support_z_mm"] + b["support_z_mm"]) / 2
            result["peg_length_mm"] = float(result["center_mm"][2] - result["support_z_mm"])
    return result
