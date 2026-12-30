"""Estimate the held, initially upright cylinder using registered sensor returns, in mm."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def rotation(q):
    w, x, y, z = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def hand_offset(state, point_mm):
    return rotation(state["tcp_quat_wxyz"]).T @ (point_mm - 1000 * state["tcp_pos_m"])


def base_point(state, offset_mm):
    return state["tcp_pos_m"] * 1000 + rotation(state["tcp_quat_wxyz"]) @ offset_mm


def _returns(frame, prior, length, radius):
    """Crop the measured cloud in base coordinates. No table or length is needed below a cap."""
    T = frame["T_world_camera"]
    depth = frame["measured_depth_m"] if "measured_depth_m" in frame else frame["depth_m"]
    valid = np.isfinite(depth) & (depth > 0)
    if "filled_mask" in frame:
        valid &= ~frame["filled_mask"]
    u, v = np.arange(depth.shape[1]), np.arange(depth.shape[0])[:, None]
    rays = T[:3, :3] @ np.linalg.inv(frame["K"])
    origin = T[:3, 3] * 1000 - prior
    # Project one component at a time instead of materializing a full XYZ image.
    for a, b, c, t in np.column_stack((rays[:2], origin[:2])):
        valid &= np.abs((a * u + b * v + c) * depth * 1000 + t) < radius + 5
    rows, cols = np.nonzero(valid)
    xyz = np.column_stack((cols, rows, np.ones(len(rows)))) @ rays.T
    xyz = xyz * (depth[rows, cols, None] * 1000) + origin
    if length is None:
        return xyz[xyz[:, 2] < 0]
    return xyz[(xyz[:, 2] > -radius) & (xyz[:, 2] < length + radius)]


@dataclass(frozen=True)
class TipFit:
    tip_mm: np.ndarray | None
    axis_down: np.ndarray
    radial_rms_mm: float
    visible_span_mm: float
    points: int
    endpoint: str | None
    condition_number: float | None = None
    lateral_offset_mm: float | None = None
    end_spread_mm: float | None = None


def _edge_heights(frame, world, height, anchor, up, radius):
    """At the lower rim the next ray along the shaft sees background, not a nearer occluder."""
    T, K = frame["T_world_camera"], frame["K"]
    depth = frame["measured_depth_m"] if "measured_depth_m" in frame else frame["depth_m"]
    cam = (world - T[:3, 3] * 1000) @ T[:3, :3]
    pix = cam @ K.T
    uv = pix[:, :2] / pix[:, 2:]
    down = -K @ T[:3, :3].T @ up
    shift = down[:2] - uv * down[2]
    norm = np.linalg.norm(shift, axis=1)
    step = np.divide(shift, norm[:, None], out=np.zeros_like(shift), where=norm[:, None] > 0)
    u, v = np.rint(uv + step).astype(int).T
    seen = (u >= 0) & (v >= 0) & (u < depth.shape[1]) & (v < depth.shape[0])
    u, v = u[seen], v[seen]
    # For a tilted shaft, even a step along its image axis can round to a pixel
    # outside the side silhouette. Count only rays that cross the extended wall.
    rays = np.column_stack((u, v, np.ones(len(u)))) @ np.linalg.inv(K).T @ T[:3, :3].T
    origin = T[:3, 3] * 1000 - anchor
    radial = origin - up * (origin @ up)
    transverse = rays - (rays @ up)[:, None] * up
    a = (transverse**2).sum(axis=1)
    b = transverse @ radial
    disc = b**2 - a * (radial @ radial - radius**2)
    measured = 1000 * depth[v, u]
    # The neighboring pixel must sample the interior of the projected wall.
    # At a silhouette a pixel can straddle the shaft and background.
    footprint = cam[seen, 2] / min(K[0, 0], K[1, 1])
    interior = np.maximum(radius - footprint, 0)
    edge = ((a > 0) & (disc > a * (radius**2 - interior**2)) & np.isfinite(measured)
            & (measured * a > -b + np.sqrt(np.maximum(disc, 0))))
    if "filled_mask" in frame:
        edge &= ~frame["filled_mask"][v, u]
    return height[seen][edge]


def fit_shaft(frame, prior_mm, length, radius):
    """Fit a known-radius cylindrical wall. The prior is the cap if length is unknown, else the tip."""
    prior = np.asarray(prior_mm, dtype=float)
    if (prior.shape != (3,) or not np.isfinite(prior).all() or not np.isfinite(radius) or radius <= 0
            or (length is not None and (not np.isfinite(length) or length <= 0))):
        raise ValueError("invalid cylinder prior")
    pts = _returns(frame, prior, length, radius)
    side = pts if length is None else pts[(pts[:, 2] > 0) & (pts[:, 2] < length)]
    if not len(side) or not np.ptp(side[:, 2]):
        raise ValueError("no axial extent")
    span = np.ptp(side[:, 2])
    params = np.zeros((2, 2))
    # IRLS over perpendicular distances. The residual scale influences the fit, never its admission.
    for _ in range(8):
        axis = np.r_[params[1], span]
        rel = side - np.r_[params[0], 0.]
        ratio = (rel @ axis / (axis @ axis))[:, None]
        d = rel - ratio * axis
        dist = np.linalg.norm(d, axis=1)
        normals = np.divide(d[:, :2], dist[:, None], out=np.zeros_like(d[:, :2]), where=dist[:, None] > 0)
        A = np.column_stack((normals, normals * ratio))
        residual = dist - radius
        weight = 1 / np.hypot(0.35, residual)
        delta, _, rank, singular = np.linalg.lstsq(A * weight[:, None], residual * weight, rcond=None)
        if rank < 4 or not np.isfinite(delta).all():
            raise ValueError("shaft axis is underdetermined")
        params += delta.reshape(2, 2)
    up = np.r_[params[1], span]
    up /= np.linalg.norm(up)
    anchor = np.r_[params[0], 0.]
    rel = pts - anchor
    height = rel @ up
    radial = np.linalg.norm(rel - height[:, None] * up, axis=1)
    wall = np.abs(radial - radius) < 0.75
    edge = np.array([])
    if "measured_depth_m" in frame or "depth_m" in frame:
        edge = _edge_heights(frame, pts[wall] + prior, height[wall], prior + anchor, up, radius)
    elif length is not None and wall.any():
        # Unorganized point clouds have no neighboring rays. Only report a sampled
        # lower edge when the observed wall reaches the expected end within its own spacing.
        z = np.sort(height[wall])
        if abs(z[0]) <= np.max(np.diff(z), initial=0.):
            edge = z[:1]
    tip = prior + anchor + np.median(edge) * up if len(edge) else None
    return TipFit(
        tip, -up, float(np.sqrt(np.mean(residual**2))), float(span), len(side),
        "lower_edge" if tip is not None else None, float(singular[0] / singular[-1]),
        float(np.linalg.norm(params[0])), float(np.ptp(edge)) if len(edge) else None,
    )


class HeldViewMissing(ValueError):
    """A fresh view is needed. Do not use an old tip fit to authorize a move."""


def estimate_held(frames, prior, length, radius):
    fits = {}
    rejected = {}
    for role, frame in frames.items():
        try:
            fit = fit_shaft(frame, prior, length, radius)
            if fit.tip_mm is None:
                raise ValueError("lower shaft end not visible")
            fits[role] = fit
        except ValueError as exc:
            rejected[role] = str(exc)
    if not fits:
        raise HeldViewMissing(f"cannot observe both shaft and endpoint: {rejected}")
    best = min(fits.values(), key=lambda f: f.radial_rms_mm)
    return best, fits, rejected
