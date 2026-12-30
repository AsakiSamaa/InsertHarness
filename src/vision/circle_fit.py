"""Horizontal circle estimation from calibrated stereo RGB or one RGB-D frame, in base mm."""

import cv2
import numpy as np

from src.vision.bbox import ROLES, boxes_for, compare_views, peg_support
from src.calibration.rig import array, transform

# The apparent ellipse changes with camera pose. Sample a circle in the metric
# plane, project to the image for edge localization, then fit centre AND radius.
_angles = np.arange(96) * (2 * np.pi / 96)
_DIRECTIONS = np.column_stack((np.cos(_angles), np.sin(_angles)))


def _project(frame, points):
    pose = transform(frame["T_world_camera"])
    xyz = (points - 1000 * pose[:3, 3]) @ pose[:3, :3]
    if np.any(xyz[..., 2] <= 0):
        raise ValueError("circle behind camera")
    pixel = xyz @ array(frame["K"], (3, 3)).T
    return pixel[..., :2] / pixel[..., 2:]


def project_box(frame, center, radius):
    ring = center + np.column_stack((_DIRECTIONS * radius, np.zeros(len(_angles))))
    uv = _project(frame, ring)
    return [*np.floor(uv.min(0)).astype(int).tolist(), *np.ceil(uv.max(0)).astype(int).tolist()]


def _edges(frame, center, radius, z, radius_hint_mm=None):
    # Take one RGB discontinuity per azimuth. A flat or obscured sector
    # contributes no point. Repeated samples of one pixel are not independent.
    distances = np.linspace(0.57, 1.43, 69) * radius
    xy = center + _DIRECTIONS[:, None, :] * distances[None, :, None]
    uv = _project(frame, np.dstack((xy, np.full(xy.shape[:2], z))))
    h, w = frame["rgb"].shape[:2]
    inside = ((uv >= 1) & (uv < [w - 2, h - 2])).all(axis=(1, 2))
    colors = cv2.remap(frame["rgb"], uv.astype(np.float32), None, cv2.INTER_LINEAR)
    # About one image pixel on each side of an edge, including small distant boxes.
    spacing = np.linalg.norm(np.diff(uv, axis=1), axis=2).mean(axis=1)
    stride = np.clip(np.rint(0.8 / np.maximum(spacing, 1e-6)), 1, 12).astype(int)
    mid = np.arange(12, len(distances) - 12)
    rows = np.arange(len(_angles))[:, None]
    delta = colors[rows, mid + stride[:, None]].astype(float) - colors[rows, mid - stride[:, None]]
    slope = np.linalg.norm(delta, axis=2)
    if radius_hint_mm is None:
        deviation = (distances[mid] / radius - 1) / 0.18
    else:
        # During verification the bore rim competes with the cap. Weight
        # gradients by distance to the observed cap radius, in units of one
        # gradient footprint. Keep the search range and all XYZ/R variables free.
        footprint = 2 * stride[:, None] * (distances[1] - distances[0])
        deviation = (distances[mid] - radius_hint_mm) / footprint
    strength = slope * np.exp(-0.5 * deviation**2)
    i = strength.argmax(axis=1)
    good = inside & (i > 0) & (i < len(mid) - 1)
    idx = np.flatnonzero(good)
    if not len(idx):
        raise ValueError("insufficient visible rim contrast")
    j = i[idx]
    a, b, c = (strength[idx, j + offset] for offset in (-1, 0, 1))
    sub = 0.5 * (c - a) / np.maximum(2 * b - a - c, 1e-6)
    r = distances[mid[j]] + sub * (distances[1] - distances[0])
    unique = np.unique(np.rint(uv[idx, mid[j]]).astype(int), axis=0, return_index=True)[1]
    return (center + r[:, None] * _DIRECTIONS[idx])[unique]


def _solve(residual, initial):
    """Scale a robust loss from this observation. Expose poor conditioning to the caller."""
    from scipy.optimize import least_squares

    scale = max(float(np.median(abs(residual(initial)))), np.sqrt(np.finfo(float).eps))
    solution = least_squares(residual, initial, loss="soft_l1", f_scale=scale)
    if (
        not solution.success
        or not np.isfinite(solution.x).all()
        or solution.x[-1] <= 0
        or np.linalg.matrix_rank(solution.jac) < len(initial)
    ):
        raise ValueError("circle geometry not identifiable")
    return solution


def _fit(points, origin, radius):
    """Planar fit. Coverage, radius change and residuals are diagnostics only."""
    if not len(points) or np.linalg.matrix_rank(points - points[0]) < 2:
        raise ValueError("degenerate circle")
    fit = _solve(lambda x: np.linalg.norm(points - x[:2], axis=1) - x[2], np.r_[origin, radius])
    return _metrics(points, fit.x[:2], float(fit.x[2]))


def _metrics(points, xy, radius):
    d = points - xy
    sectors = np.floor((np.arctan2(d[:, 1], d[:, 0]) + np.pi) * 6 / np.pi) % 12
    rms = np.sqrt(np.mean((np.linalg.norm(d, axis=1) - radius) ** 2))
    return xy, radius, float(rms), len(d), len(np.unique(sectors))


def _ray(frame, box):
    l, t, r, b = box
    if r <= l or b <= t:
        raise ValueError("empty circle box")
    pose = transform(frame["T_world_camera"])
    pixel = [(l + r - 1) / 2, (t + b - 1) / 2, 1]
    direction = pose[:3, :3] @ np.linalg.solve(frame["K"], pixel)
    if direction[2] == 0:
        raise ValueError("ray parallel to horizontal face")
    return pose[:3, 3] * 1000, direction / direction[2]


def _heights(frame, box, target):
    """Registered raw samples for monocular scale or a stereo depth diagnostic."""
    depth = frame.get("measured_depth_m")
    if depth is None:
        return np.array([])
    l, t, r, b = box
    width, height = r - l, b - t
    dx, dy = (width // 2, height // 2) if target == "hole" else (0, 0)
    h, w = depth.shape
    y, x = np.mgrid[max(0, t - dy) : min(h, b + dy), max(0, l - dx) : min(w, r + dx)]
    rho = np.hypot((2 * x - l - r + 1) / width, (2 * y - t - b + 1) / height)
    mask = rho < 0.65 if target == "peg" else (rho > 1.32) & (rho < 1.95)
    d = depth[y, x]
    mask &= np.isfinite(d) & (d > 0)
    if "filled_mask" in frame:
        mask &= ~frame["filled_mask"][y, x]
    if "valid_mask" in frame:
        mask &= frame["valid_mask"][y, x]
    pose = frame["T_world_camera"]
    a, b, c = pose[2, :3] @ np.linalg.inv(frame["K"])
    return (pose[2, 3] + (a * x[mask] + b * y[mask] + c) * d[mask]) * 1000


def _rim(frame, box, ray, z, radius_hint_mm=None):
    origin, direction = ray
    p = origin + (z - origin[2]) * direction
    basis = np.eye(3)[:2]
    jac = (_project(frame, p + basis) - _project(frame, p - basis)) / 2
    widths = np.subtract(box[2:], box[:2])
    radius = float(np.mean(widths / (2 * np.linalg.norm(jac, axis=0))))
    edges = _edges(frame, p[:2], radius, z, radius_hint_mm)
    return p, radius, edges


def _view(frame, box, p, initial, points, samples, shared_radius=None):
    if shared_radius is None:
        source = "raw"
        xy, radius, rms, count, coverage = _fit(points, p[:2], initial)
    else:
        # Estimate the per-view XY discrepancy with one linearized step.
        # A sparse arc can still contribute to the joint fit even if it
        # cannot independently constrain a centre in the common plane.
        source = "stereo_rgb"
        d = points - p[:2]
        lengths = np.linalg.norm(d, axis=1)
        normals = d / np.maximum(lengths[:, None], np.finfo(float).eps)
        delta, _, rank, _ = np.linalg.lstsq(normals, lengths - shared_radius, rcond=None)
        if rank < 2:
            source = "joint_projection"
            delta = np.zeros(2)
        xy, radius, rms, count, coverage = _metrics(points, p[:2] + delta, shared_radius)
    center = np.r_[xy, p[2]]
    level = float(np.median(samples)) if len(samples) else None
    return {
        "box": list(box),
        "center_mm": center,
        "center_px": _project(frame, center),
        "radius_mm": radius,
        "diameter_mm": 2 * radius,
        "radius_ratio": radius / initial,
        "rms_mm": rms,
        "edges": count,
        "sectors_of_12": coverage,
        "source": source,
        "measured_pixels": len(samples),
        "raw_height_mm": level,
        "height_mad_mm": float(np.median(abs(samples - level))) if len(samples) else None,
    }


def measure_circle(frame, box, target, *, include_support=True, radius_hint_mm=None):
    """Single camera fallback. A horizontal plane needs raw depth to set metric scale."""
    ray = _ray(frame, box)
    samples = _heights(frame, box, target)
    if not len(samples):
        raise ValueError("missing raw top or rim depth")
    rim = _rim(frame, box, ray, float(np.median(samples)), radius_hint_mm)
    result = _view(frame, box, *rim, samples)
    if target == "peg" and include_support:
        result.update(peg_support(frame, result["center_mm"], result["radius_mm"]))
    return result


def _stereo(frames, boxes, target, radius_hint_mm):
    """Fit one horizontal circle to edge rays from both images, in base mm."""
    rays = [_ray(frames[k], boxes[k]) for k in ROLES]
    (o, u), (p, v) = rays
    lengths, _, rank, _ = np.linalg.lstsq(np.column_stack((u, -v)), p - o, rcond=None)
    if rank < 2:
        raise ValueError("no stereo parallax")
    a, b = o + lengths[0] * u, p + lengths[1] * v
    center = (a + b) / 2
    rims = [
        _rim(frames[k], boxes[k], ray, center[2], radius_hint_mm) for k, ray in zip(ROLES, rays)
    ]
    # Move each RGB contour along its original camera rays as the common plane changes.
    slopes = [
        (edges - origin[:2]) / (center[2] - origin[2])
        for (origin, _), (_, _, edges) in zip(rays, rims)
    ]

    def contours(z):
        return [o[:2] + (z - o[2]) * slope for (o, _), slope in zip(rays, slopes)]

    def residual(x):
        return np.concatenate([np.linalg.norm(xy - x[:2], axis=1) - x[3] for xy in contours(x[2])])

    fit = _solve(residual, np.r_[center, np.mean([r for _, r, _ in rims])])
    center, radius = fit.x[:3], float(fit.x[3])
    # Per-view XY diagnostics share the same plane. They are not independent Z estimates.
    views = {}
    for k, xy, (_, initial, _) in zip(ROLES, contours(center[2]), rims):
        samples = _heights(frames[k], boxes[k], target)
        views[k] = _view(frames[k], boxes[k], center, initial, xy, samples, radius)
    confidence = {
        "model": "shared_horizontal_circle",
        "joint_rms_mm": float(np.sqrt(np.mean(fit.fun**2))),
        "condition": float(np.linalg.cond(fit.jac)),
        "seed_ray_gap_mm": float(np.linalg.norm(a - b)),
    }
    return center, radius, views, confidence


def measure_joint(frames, boxes, target, *, radius_hint_mm=None):
    """Measure paired RGB boxes or return available monocular RGB-D evidence."""
    views, issues, confidence = {}, [], {}
    center = radius = None
    if all(k in boxes and k in frames for k in ROLES):
        try:
            center, radius, views, confidence = _stereo(frames, boxes, target, radius_hint_mm)
        except (ValueError, np.linalg.LinAlgError) as exc:
            issues.append(f"stereo: {exc}")
    joint = center is not None
    if not joint:
        for k, box in boxes.items():
            if k not in frames:
                continue
            try:
                views[k] = measure_circle(
                    frames[k], box, target, include_support=False, radius_hint_mm=radius_hint_mm
                )
            except (ValueError, np.linalg.LinAlgError) as exc:
                issues.append(f"{k}: {exc}")
        if views:
            center = np.mean([v["center_mm"] for v in views.values()], axis=0)
            radius = float(np.mean([v["radius_mm"] for v in views.values()]))
    if radius_hint_mm is not None:
        confidence["radius_hint_mm"] = radius_hint_mm
    centers = [v["center_mm"] for v in views.values() if v["source"] != "joint_projection"]
    delta = np.subtract(*centers) if len(centers) == 2 else None
    return {
        "method": "joint_circle" if joint else "circle",
        "label": target,
        "views": views,
        "issues": issues,
        "center_mm": center.tolist() if center is not None else None,
        "source": "stereo_rgb" if joint else "raw" if views else "rgb_only",
        "radius_mm": radius,
        "diameter_mm": 2 * radius if radius is not None else None,
        "xy_difference_mm": float(np.linalg.norm(delta[:2])) if delta is not None else None,
        "difference_mm": float(np.linalg.norm(delta)) if delta is not None and not joint else None,
        "confidence": confidence,
    }


def fit_circles(frames, target, args, job):
    if target not in ("peg", "hole"):
        raise ValueError("unknown circular target")
    boxes = boxes_for(frames, args)
    views, issues = {}, []
    for role in ROLES:
        try:
            views[role] = measure_circle(frames[role], boxes[role], target)
        except (ValueError, np.linalg.LinAlgError) as exc:
            issues.append(f"{role}: {exc}")
    # Compare against the work order only after independent estimation.
    report = compare_views(views, issues, target, job)
    report["method"] = "circle"
    return report
