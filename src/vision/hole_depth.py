"""Measure visible blind-hole depth along base Z using independent raw RGB-D views."""

import cv2
import numpy as np

from src.vision.bbox import ROLES
from src.vision.circle_fit import project_box
from src.calibration.rig import array, transform


class _DepthConflict(ValueError):
    """An observation contradicts the assumed blind hole or rim position."""


def _level(z, name, tolerance):
    if len(z) < 10:
        raise ValueError(f"insufficient measured {name}")
    level = float(np.median(z))
    if np.percentile(abs(z - level), 90) > tolerance:
        raise ValueError(f"ambiguous {name} plane")
    return level


def _rays(frame, center, radius, include_table=False):
    z = frame["measured_depth_m"]
    h, w = z.shape
    pose = transform(frame["T_world_camera"])
    origin = 1000 * pose[:3, 3]
    if origin[2] <= center[2]:
        raise ValueError("camera is below the rim")
    inv_k = np.linalg.inv(array(frame["K"], (3, 3)))
    # Include nearby exposed table when a support observation is unavailable.
    l, t, r, b = project_box(frame, center, radius * (6.5 if include_table else 2.2))
    y, x = np.mgrid[max(0, t) : min(h, b), max(0, l) : min(w, r)]
    valid = np.isfinite(z[y, x]) & (z[y, x] > 0)
    if "filled_mask" in frame:
        valid &= ~frame["filled_mask"][y, x]
    x, y = x[valid], y[valid]
    pixels = np.column_stack((x, y, np.ones(len(x))))
    rays = pixels @ inv_k.T @ pose[:3, :3].T
    down = rays[:, 2] < -1e-6
    rays = rays[down]
    xyz = origin + rays * (1000 * z[y[down], x[down], None])
    xy = xyz[:, :2] - center[:2]
    rho = np.linalg.norm(xy, axis=1) / radius
    return origin, rays, xyz, xy, rho


def _interior(origin, rays, center, radius, rho, rim_z):
    hit = origin + rays * ((rim_z - origin[2]) / rays[:, 2, None])
    enters = np.linalg.norm(hit[:, :2] - center[:2], axis=1) < 0.9 * radius
    return enters & (rho < 0.8)


def visible_depth(frames, center_mm, radius_mm):
    """Raw returns below the observed rim. A return may be on the table beyond a through hole."""
    center = array(center_mm, (3,))
    views = {}
    values = []
    for role, frame in frames.items():
        try:
            origin, rays, xyz, _, rho = _rays(frame, center, radius_mm)
            # Difference heights in the same RGB-D image so a common Z bias cancels.
            rim = xyz[(rho > 1.22) & (rho < 1.9), 2]
            rim_z = float(np.median(rim)) if len(rim) else center[2]
            inside = _interior(origin, rays, center, radius_mm, rho, rim_z)
            depths = rim_z - xyz[inside, 2]
            depths = depths[depths > 0]
        except (ValueError, np.linalg.LinAlgError) as exc:
            views[role] = dict(reason=str(exc))
            continue
        if not len(depths):
            views[role] = dict(reason="no_measured_return_below_rim")
            continue
        value = float(np.median(depths))
        values.append(value)
        views[role] = dict(depth_mm=value, pixels=len(depths), mad_mm=float(np.median(abs(depths - value))),
                           rim_z_mm=rim_z, rim_source="raw" if len(rim) else "circle")
    return dict(depth_mm=float(np.median(values)) if values else None, views=views,
                source="raw_interior_returns", bottom_confirmed=None,
                difference_mm=float(np.ptp(values)) if len(values) > 1 else None)


def _measure(frame, center, radius, tolerance, support):
    # Legacy API that uses an accepted floor as an automatic feed target.
    origin, rays, xyz, xy, rho = _rays(frame, center, radius, support is None)
    rim = (rho > 1.22) & (rho < 1.9)
    rim_z = _level(xyz[rim, 2], "rim", tolerance)
    if abs(rim_z - center[2]) > tolerance:
        raise _DepthConflict("rim height changed")

    # Rays must both enter the aperture and terminate well inside the bore.
    # A single wall, a peripheral arc or a depth discontinuity cannot prove a floor.
    inside = _interior(origin, rays, center, radius, rho, rim_z)
    floor_z = _level(xyz[inside, 2], "floor", tolerance)
    floor = inside & (abs(xyz[:, 2] - floor_z) <= tolerance)
    hull = cv2.convexHull(xy[floor].astype(np.float32))
    if not np.any(floor & (rho < 0.3)) or cv2.contourArea(hull) < 0.15 * np.pi * radius**2:
        raise ValueError("insufficient central floor coverage")
    if rim_z - floor_z <= tolerance:
        raise ValueError("floor not distinguishable from rim")
    if support is None:
        outside = (rho > 2.5) & (rho < 6.5) & (xyz[:, 2] < rim_z - tolerance)
        support = _level(xyz[outside, 2], "surrounding support", tolerance)
    if floor_z - support <= tolerance:
        raise _DepthConflict("through hole or floor indistinguishable from support")
    return {
        "accepted": True,
        "rim_z_mm": rim_z,
        "floor_z_mm": floor_z,
        "depth_mm": rim_z - floor_z,
        "support_z_mm": support,
        "floor_pixels": int(floor.sum()),
        "rim_pixels": int(rim.sum()),
    }


def measure_hole_depth(frames, center_mm, radius_mm, tolerance_mm, *, support_z_mm=None):
    """Return optical evidence only. Missing or conflicting data gives no depth target.

    The optional support is the measured work surface below the fixture. When the
    table is hidden, a planar return alone cannot distinguish a through hole.
    """
    views = {}
    report = {"accepted": False, "views": views}
    try:
        center = array(center_mm, (3,))
        radius, tol = map(float, array([radius_mm, tolerance_mm], (2,)))
        if min(radius, tol) <= 0:
            raise ValueError("radius and tolerance must be positive")
        support = None if support_z_mm is None else float(array(support_z_mm, ()))
    except (TypeError, ValueError) as exc:
        return {**report, "reason": str(exc), "conflict": True}
    for role in ROLES:
        try:
            views[role] = _measure(frames[role], center, radius, tol, support)
        except (KeyError, TypeError, ValueError, IndexError, np.linalg.LinAlgError) as exc:
            views[role] = {"accepted": False, "reason": str(exc)}
            if isinstance(exc, _DepthConflict):
                report["conflict"] = True
    errors = [f"{role}: {v['reason']}" for role, v in views.items() if not v["accepted"]]
    if errors:
        return {**report, "reason": ", ".join(errors)}
    for name in ("rim_z_mm", "floor_z_mm", "depth_mm", "support_z_mm"):
        if np.ptp([v[name] for v in views.values()]) > tol:
            return {**report, "reason": f"camera disagreement on {name}", "conflict": True}
    report.update(
        accepted=True,
        depth_mm=float(np.mean([v["depth_mm"] for v in views.values()])),
        reason="two measured floors agree above the support",
    )
    return report
