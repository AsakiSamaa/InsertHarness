"""Local RGB-D surface samples and optional LingBot-Depth on isolated copies."""

from __future__ import annotations

import time

import numpy as np


class SceneDepth:
    """The session owns the GPU worker. A backend failure should not trigger repeated cold starts."""

    def __init__(self):
        self.unavailable = None

    def prepare(self, cameras, contact):
        from src.vision import lingbot
        from src.vision.station_vision import OptionalVisionUnavailable

        info = dict(model="LingBot-Depth v0.5", mode="missing_only", views={})
        if contact:
            return None, dict(info, status="raw_in_contact")
        if self.unavailable:
            return None, dict(info, status="raw_fallback", reason=self.unavailable)
        completed = {}
        for role, frame in cameras.frames.items():
            start = time.monotonic()
            # Keep the calibrated camera cache and the measurement path entirely raw.
            work = frame.copy()
            try:
                counts = lingbot.complete(work, cameras.vision.predict)
            except OptionalVisionUnavailable as exc:
                self.unavailable = str(exc)[:180]
                return None, dict(info, status="raw_fallback", reason=self.unavailable, camera=role)
            except ValueError as exc:
                return None, dict(info, status="raw_fallback", reason=str(exc)[:180], camera=role)
            info["views"][role] = dict(**counts, seconds=round(time.monotonic() - start, 4))
            completed[role] = work
        if not any(v["filled"] for v in info["views"].values()):
            return None, dict(info, status="raw_only")
        return completed, dict(info, status="completed")


def preview_circle(frame, box, kind):
    """Run the same math on a private composite. Never export this as a station measurement."""
    from src.vision.circle_fit import measure_circle

    # The station fitter consumes a single Z array under this fixed input name.
    preview = dict(
        rgb=frame["rgb"], K=frame["K"], T_world_camera=frame["T_world_camera"], measured_depth_m=frame["depth_m"]
    )
    return measure_circle(preview, box, kind)


def _surface_band(frame, box, kind):
    """Use the cap interior or the material outside the bore, in original pixels."""
    left, top, right, bottom = box
    h, w = frame["measured_depth_m"].shape
    u, v = (left + right - 1) / 2, (top + bottom - 1) / 2
    dx, dy = ((right - left) // 2, (bottom - top) // 2) if kind == "hole" else (0, 0)
    sy = slice(max(0, top - dy), min(h, bottom + dy))
    sx = slice(max(0, left - dx), min(w, right + dx))
    y, x = np.ogrid[sy, sx]
    rho = np.hypot((x - u) * 2 / (right - left), (y - v) * 2 / (bottom - top))
    band = rho < 0.65 if kind == "peg" else (rho > 1.32) & (rho < 1.95)
    return sy, sx, band


def surface_counts(frame, box, kind):
    sy, sx, band = _surface_band(frame, box, kind)
    raw = frame["measured_depth_m"][sy, sx]
    measured = int(np.count_nonzero(band & np.isfinite(raw) & (raw > 0)))
    filled = int(np.count_nonzero(band & frame["filled_mask"][sy, sx]))
    return dict(raw=measured, filled=filled, missing=int(band.sum()) - measured - filled)


def coarse_surface(frame, box, kind, *, completed=False):
    """Back-project the box centre at the median measured base height, without fitting."""
    sy, sx, band = _surface_band(frame, box, kind)
    depth = frame["depth_m" if completed else "measured_depth_m"][sy, sx]
    valid = band & np.isfinite(depth) & (depth > 0)
    if completed:
        valid &= frame["filled_mask"][sy, sx]
    else:
        if "valid_mask" in frame:
            valid &= frame["valid_mask"][sy, sx]
        if "filled_mask" in frame:
            valid &= ~frame["filled_mask"][sy, sx]
    center = (np.add(box[:2], box[2:]) - 1) * 0.5
    row = dict(
        center_px=center.tolist(),
        center_mm=None,
        height_mad_mm=None,
        source="rgb_only",
        measured_pixels=0,
        filled_pixels=0,
    )
    if not valid.any():
        return row
    pose = frame["T_world_camera"]
    rays = pose[:3, :3] @ np.linalg.inv(frame["K"])
    origin = pose[:3, 3] * 1000
    y, x = np.nonzero(valid)
    a, b, c = rays[2]
    z = origin[2] + (a * (x + sx.start) + b * (y + sy.start) + c) * depth[valid] * 1000
    height = float(np.median(z))
    ray = rays @ np.r_[center, 1.0]
    distance = (height - origin[2]) / ray[2] if ray[2] else np.median(depth[valid]) * 1000
    row.update(
        center_mm=(origin + distance * ray).tolist(),
        height_mad_mm=float(np.median(abs(z - height))),
        source="completed" if completed else "raw",
    )
    row["filled_pixels" if completed else "measured_pixels"] = len(y)
    return row
