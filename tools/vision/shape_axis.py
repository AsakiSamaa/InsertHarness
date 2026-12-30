"""FINEST wrist-camera alignment and shape axis fit, in millimetres.

Extracted from Fast-RUA experiments/servo_insertion/axis_fit.py. These
appearance priors describe the rendered fingers, connectors and gold pegs.
"""

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

UP = np.array([0.0, 0.0, 1.0])


def unit(x):
    norm = np.linalg.norm(x)
    if not np.isfinite(norm) or not norm:
        raise ValueError("degenerate direction")
    return x / norm


def fit_table(depth, K, R):
    """Refine the direction of gravity using a dominant *horizontal* work surface."""
    v, u = np.mgrid[0 : depth.shape[0] : 7, 0 : depth.shape[1] : 7]
    d = depth[v, u]
    valid = d > 0
    d = d[valid]
    if d.size < 500:
        raise ValueError("Insufficient depth")
    rays = np.c_[u[valid], v[valid], np.ones(len(d))] @ np.linalg.inv(K).T
    h = d * (rays @ R[2])
    hist, bins = np.histogram(h, bins=np.arange(np.floor(h.min()), np.ceil(h.max()) + 2))
    level = bins[np.convolve(hist, np.ones(min(len(hist), 13)), mode="same").argmax()] + 0.5
    keep = abs(h - level) < 7
    for eps in (3, 1.8, 1.8, 1.8):
        coeff = np.linalg.lstsq(rays[keep], 1 / d[keep], rcond=None)[0]
        keep = np.abs(d - 1 / (rays @ coeff)) < eps
    if keep.sum() < 500:
        raise ValueError("No plane")
    normal = unit(R @ -coeff)
    cross = np.cross(normal, UP)
    align = (
        Rotation.from_rotvec(unit(cross) * np.arctan2(np.linalg.norm(cross), normal @ UP))
        if cross.any()
        else Rotation.identity()
    )
    return align.as_matrix() @ R


def stripe(bgr):
    """Segment synthetic golden pegs, use only the exposed length below the fingers."""
    b, g, r = cv2.split(bgr.astype("float32"))
    mask = ((r > 1.3 * b) & (g > 1.2 * b) & (r > 50)).astype("uint8")
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if len(stats) < 2:
        return None
    i = 1 + stats[1:, 4].argmax()
    x, y, w, h, _ = stats[i]
    if h < 100:
        return None
    rows = np.arange(y + int(0.46 * h), y + int(0.80 * h))
    pixels = labels[rows] == i
    bounds = np.c_[pixels.argmax(1) - 0.5, pixels.shape[1] - 0.5 - pixels[:, ::-1].argmax(1)]
    return rows, bounds


def axis(depth, K, rows, bounds):
    """Use perspective generators of a straight extrusion and optical depth."""
    v0 = rows.mean()
    A = np.c_[rows - v0, np.ones(len(rows))]
    fit = np.linalg.lstsq(A, bounds, rcond=None)[0]
    ok = np.ones(len(rows), bool)
    for _ in range(4):
        ok = np.max(abs(A @ fit - bounds), axis=1) < 1.4
        if ok.sum() < 0.20 * len(rows):
            raise ValueError("Occluded or nonparallel sides")
        fit = np.linalg.lstsq(A[ok], bounds[ok], rcond=None)[0]
    left, right = (A @ fit).T
    if (right - left).min() < 6 or right.max() >= depth.shape[1]:
        raise ValueError("Insufficient width")
    y, x = np.mgrid[0 : len(rows), max(0, int(left.min())) : int(right.max() + 1)]
    s = (x - left[y]) / (right - left)[y]  # fraction between two projected axial lines
    z = depth[rows[y], x]
    keep = (s > 0.16) & (s < 0.84) & (z > 0) & ok[y]
    if keep.sum() < 200:
        raise ValueError("Insufficient surface points")
    dv = rows[y[keep]] - v0
    z, s = z[keep], s[keep]
    # At constant s, 1/Z is affine in v. All generators share their vanishing point.
    # Approximate the unknown transverse profile by a linear spline.
    knots = np.linspace(0.16, 0.84, 14)
    B = np.maximum(0.0, 1 - abs(s[:, None] - knots) / (knots[1] - knots[0]))
    rate = 0.0
    good = np.ones(len(z), dtype=bool)
    for _ in range(6):
        M = B * (1 + rate * dv[:, None])
        shape = np.linalg.lstsq(M[good], 1 / z[good], rcond=None)[0]
        inv = B @ shape
        err = 1 / z - inv * (1 + rate * dv)
        scale = max(float(np.median(abs(err - np.median(err)))), 1.0e-10)
        good = abs(err) < 5 * scale
        jac = inv * dv
        rate += jac[good] @ err[good] / (jac[good] @ jac[good])
    slope, u0 = fit.mean(1)
    direction = np.linalg.solve(K, np.array([slope, 1, 0]) - rate * np.array([u0, v0, 1]))
    return -unit(direction)


def fit_yaw(bgr, depth, K, R, grip_axes):
    """Assume the two visible pad fronts are coplanar and separated along the closing axis."""
    b, g, r = cv2.split(bgr)
    pads = ((b >= 30) & (b <= 34) & (b == r) & (r == g)).astype("uint8")
    eroded = cv2.erode(pads, np.ones((5, 5), "uint8"))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(eroded)
    ids = 1 + np.argsort(-stats[1:, 4])[:2]
    if len(ids) != 2 or np.min(stats[ids, 4]) < 200:
        raise ValueError("Finger pads missing")
    centres = []
    for i in ids:
        v, u = np.where((labels == i) & (depth > 0))
        if len(u) < 100:
            raise ValueError("Too little finger pad depth")
        rays = np.c_[u, v, np.ones(len(v))] @ np.linalg.inv(K).T
        p = rays * depth[v, u, None] @ R.T
        centres.append(p.mean(axis=0))
    direction = centres[0] - centres[1]
    if np.linalg.norm(direction[:2]) < 1:
        raise ValueError("Pad centres too close")
    target = np.array(grip_axes[1])
    if direction @ target < 0:
        direction = -direction
    alpha = np.arctan2(target[1], target[0]) - np.arctan2(direction[1], direction[0])
    return Rotation.from_euler("z", alpha).as_matrix() @ R


def casing(bgr):
    """Use rendered casing appearance and a fixed image region near the grasp."""
    b, g, r = cv2.split(bgr.astype(float))
    for mask in [(b > r + 3) & (b >= 178) & (b < 226), (b > r * 1.16) & (b >= 58) & (b < 76)]:
        _, labels, stats, cents = cv2.connectedComponentsWithStats(mask.astype("uint8"))
        for i in 1 + np.argsort(-stats[1:, 4]):
            x, y, w, h, area = stats[i]
            if h < 70 or w < 15 or not (730 < cents[i, 0] < 870 and 340 < cents[i, 1] < 500):
                continue
            rows = np.arange(y + int(0.15 * h), y + int(0.85 * h))
            pixels = labels[rows] == i
            bounds = np.c_[pixels.argmax(1) - 0.5, pixels.shape[1] - 0.5 - pixels[:, ::-1].argmax(1)]
            return rows, bounds
    raise ValueError("no visible casing")


def align_camera(bgr, depth, cal, pose):
    """Use only the public wrist frame, approximate calibration and gripper pose.

    Return three camera rotations. No hole, task ID, CAD or fixture metadata needed.
    """
    K = np.array(cal["K"])
    R = np.array(cal["right_down_forward"]).T
    table = fit_table(depth, K, R)
    both = fit_yaw(bgr, depth, K, table, pose["grip_axes"])
    return [R, table, both]
