"""Fit a declared polygon section to a horizontal rim or cap. Returns centre and yaw in base axes.

The circle fit supplies plane height and a starting centre. The section itself is known
from the workpiece file, so three numbers per observation remain: x, y and yaw, plus one
uniform margin for the clearance of a hole or a chamfer edge.
"""

import numpy as np
from scipy.optimize import least_squares

from src.vision.circle_fit import _edges

MAX_MARGIN_MM = 1.5
MIN_POINTS = 24


def _signed_distance(points, outline):
    """Distance to the closest side, positive outside. Outline runs counter-clockwise."""
    a = outline
    edge = np.roll(outline, -1, axis=0) - a
    rel = points[:, None] - a[None]
    t = np.clip(np.einsum("nij,ij->ni", rel, edge) / np.sum(edge**2, axis=1), 0, 1)
    d = np.linalg.norm(rel - t[..., None] * edge, axis=2)
    i = d.argmin(axis=1)
    # Even-odd crossing gives the inside test for concave outlines as well.
    x, y = points[:, None, 0], points[:, None, 1]
    b = a + edge
    crosses = (a[:, 1] > y) != (b[:, 1] > y)
    with np.errstate(divide="ignore", invalid="ignore"):
        at = a[:, 0] + (y - a[:, 1]) * edge[:, 0] / edge[:, 1]
    inside = np.sum(crosses & (x < at), axis=1) % 2 == 1
    return np.where(inside, -1.0, 1.0) * d[np.arange(len(points)), i]


def fit_section(points, outline_mm, symmetry, center_mm):
    """Global yaw search over one symmetry period, then robust refinement of x, y, yaw and margin."""
    points = np.asarray(points, float)
    if len(points) < MIN_POINTS:
        raise ValueError(f"section needs {MIN_POINTS} edge points, got {len(points)}")
    period = 2 * np.pi / symmetry
    size = float(np.linalg.norm(outline_mm, axis=1).max())

    def residual(x):
        c, s = np.cos(x[2]), np.sin(x[2])
        local = (points - x[:2]) @ np.array([[c, -s], [s, c]])
        return _signed_distance(local, outline_mm) - x[3]

    fits = []
    bounds = ([center_mm[0] - size, center_mm[1] - size, -np.inf, -MAX_MARGIN_MM],
              [center_mm[0] + size, center_mm[1] + size, np.inf, MAX_MARGIN_MM])
    for yaw in np.arange(12) * period / 12:
        fits.append(least_squares(residual, [*center_mm, yaw, 0.0], bounds=bounds, loss="soft_l1", f_scale=0.1))
    fits.sort(key=lambda f: f.cost)
    best = fits[0]
    yaw = float(best.x[2] % period)

    def apart(other):
        return abs((other.x[2] - best.x[2] + period / 2) % period - period / 2)

    # A nearly round outline or poor coverage leaves a second yaw almost as good.
    rivals = [f.cost for f in fits[1:] if apart(f) > np.deg2rad(5)]
    error = np.abs(residual(best.x))
    d = points - best.x[:2]
    sectors = len(np.unique(((np.arctan2(d[:, 1], d[:, 0]) + np.pi) // (np.pi / 6)) % 12))
    issues = []
    if sectors < 9:
        issues.append("section_partly_visible")
    if np.mean(error < 0.3) < 0.7:
        issues.append("section_mismatch")
    if rivals and min(rivals) < 1.5 * best.cost + 1e-6:
        issues.append("yaw_ambiguous")
    return dict(center_mm=best.x[:2].tolist(), yaw_deg=float(np.rad2deg(yaw)), margin_mm=float(best.x[3]),
                rms_mm=float(np.sqrt(np.mean(np.minimum(error, 1.0) ** 2))), points=len(points), sectors=sectors,
                inlier_fraction=float(np.mean(error < 0.3)), issues=issues)


def _mean_radius(outline):
    """Radius of the edge sampler that sees both flats and corners."""
    a = np.linspace(0, 2 * np.pi, 360, endpoint=False)
    rays = np.column_stack((np.cos(a), np.sin(a)))
    p, e = outline, np.roll(outline, -1, axis=0) - outline
    den = rays[:, None, 0] * e[None, :, 1] - rays[:, None, 1] * e[None, :, 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        r = (p[None, :, 0] * e[None, :, 1] - p[None, :, 1] * e[None, :, 0]) / den
        u = (p[None, :, 0] * rays[:, None, 1] - p[None, :, 1] * rays[:, None, 0]) / den
    r = np.where((u >= -1e-9) & (u <= 1 + 1e-9) & (r > 0), r, np.inf).min(axis=1)
    return float(r.min() + r.max()) / 2


def measure_section(frames, report, part):
    """Refine an RGB-D circle report. Views are fitted together, then checked one by one."""
    if part is None or part.outline_mm is None or report.get("center_mm") is None:
        return None
    center = np.asarray(report["center_mm"], float)
    radius = _mean_radius(part.outline_mm)
    start = center[:2]
    for _ in range(3):
        points, issues = {}, []
        for role, frame in frames.items():
            try:
                points[role] = _edges(frame, start, radius, center[2])
            except ValueError as exc:
                issues.append(f"{role}: {exc}")
        if not points:
            raise ValueError("no visible section edge")
        fit = fit_section(np.concatenate(list(points.values())), part.outline_mm, part.symmetry, start)
        # A circle fit is biased on odd outlines. Sample again from the section centre.
        moved = np.linalg.norm(np.subtract(fit["center_mm"], start))
        start = np.asarray(fit["center_mm"])
        if moved < 0.3:
            break
    views = {}
    for role, xy in points.items():
        try:
            views[role] = fit_section(xy, part.outline_mm, part.symmetry, fit["center_mm"])
        except ValueError as exc:
            issues.append(f"{role}: {exc}")
    if len(views) == 2:
        a, b = views.values()
        fit["view_yaw_difference_deg"] = abs(part.yaw_error_deg(a["yaw_deg"], b["yaw_deg"]))
        if fit["view_yaw_difference_deg"] > 2.0:
            fit["issues"].append("views_disagree_on_yaw")
    return dict(fit, center_mm=[*fit["center_mm"], float(center[2])], views=views, issues=fit["issues"] + issues,
                frame="base", yaw_period_deg=part.yaw_period_deg, source="declared_section_rgb_edges")
