"""Structured RGB-D measurements. The caller selects targets, features and actions."""

from __future__ import annotations

import cv2
import numpy as np

from tools.vision.scene_depth import coarse_surface
from tools.vision.scene_geometry import ROLES, regions, triangulate

FEATURES = {"peg": ("top_face", "support", "top_face_and_support"), "hole": ("rim",)}


def check_frames(frames):
    if set(frames) != set(ROLES):
        raise ValueError("missing_camera")
    if len({f.get("seq") for f in frames.values()}) != 1:
        raise ValueError("wrong_pair")
    for role, f in frames.items():
        if f.get("role", role) != role:
            raise ValueError("wrong_camera")
        z = f["measured_depth_m"]
        h, w = z.shape
        if (
            f["rgb"].shape != (h, w, 3)
            or f["rgb"].dtype != np.uint8
            or f["depth_m"].shape != z.shape
            or any(k in f and (f[k].shape != z.shape or f[k].dtype != bool) for k in ("filled_mask", "valid_mask"))
        ):
            raise ValueError(f"{role}_shape_or_mask_mismatch")
        if f.get("mask_seq", f.get("seq")) != f.get("seq"):
            raise ValueError("wrong_mask_frame")
        for k, shape in (("K", (3, 3)), ("T_world_camera", (4, 4))):
            mat = f[k]
            if mat.shape != shape or not np.isfinite(mat).all() or np.linalg.matrix_rank(mat) != len(mat):
                raise ValueError("invalid_calibration")
        if not np.isfinite(f["time_s"]):
            raise ValueError("invalid_exposure")


def _centers(views):
    rows = [v for v in views.values() if v["center_mm"] is not None]
    centers = [v["center_mm"] for v in rows]
    delta = np.subtract(*centers) if len(rows) == 2 else None
    return {
        "center_mm": np.mean(centers, axis=0).tolist() if rows else None,
        "source": rows[0]["source"] if rows else "rgb_only",
        "difference_mm": float(np.linalg.norm(delta)) if delta is not None else None,
        "xy_difference_mm": float(np.linalg.norm(delta[:2])) if delta is not None else None,
    }


def _project(view, other):
    if view["center_mm"] is None:
        return None
    pose = other["T_world_camera"]
    vec = pose[:3, :3].T @ (np.asarray(view["center_mm"]) / 1000 - pose[:3, 3])
    p = other["K"] @ vec
    return p[:2] / p[2] if p[2] > 0 else None


def _associate(frames, found):
    """Pair contours by centre reprojection. Keep unmatched views as individual observations."""
    links = []
    for role, other in (ROLES, ROLES[::-1]):
        if not found.get(other):
            continue
        for i, row in enumerate(found.get(role, [])):
            uv = _project(row, frames[other])
            if uv is None:
                continue
            # One camera can locate the ROI even when depth in the other is missing or noisy.
            for j, view in enumerate(found[other]):
                x, y, r, b = view["box"]
                if x <= uv[0] < r and y <= uv[1] < b:
                    distance = np.linalg.norm(uv - view["center_px"])
                    links.append((distance, i, j) if role == "external" else (distance, j, i))
    remaining = {role: dict(enumerate(views)) for role, views in found.items()}
    for _, i, j in sorted(links):
        if i in remaining["external"] and j in remaining["wrist"]:
            yield {"external": remaining["external"].pop(i), "wrist": remaining["wrist"].pop(j)}
    # When both raw samples are absent, match the image contours directly.
    # A compatible box intersects the epipolar line of the other centre.
    left = {i: v for i, v in remaining.get("external", {}).items() if v["center_mm"] is None}
    right = {i: v for i, v in remaining.get("wrist", {}).items() if v["center_mm"] is None}
    if left and right:
        a, b = (frames[k] for k in ROLES)
        ta, tb = a["T_world_camera"], b["T_world_camera"]
        baseline = ta[:3, 3] - tb[:3, 3]
        centers = np.array([v["center_px"] + [1] for v in right.values()])
        boxes = np.array([v["box"] for v in right.values()])
        sizes = (boxes[:, 2:] - boxes[:, :2]) / 2
        links = []
        for i, view in left.items():
            ray = ta[:3, :3] @ np.linalg.solve(a["K"], [*view["center_px"], 1])
            line = np.linalg.solve(b["K"].T, tb[:3, :3].T @ np.cross(baseline, ray))
            error = abs(centers @ line)
            span = sizes @ abs(line[:2])
            links.extend((e / w, i, j) for j, e, w in zip(right, error, span) if w > 0 and e <= w)
        for _, i, j in sorted(links):
            if i in remaining["external"] and j in remaining["wrist"]:
                estimate = triangulate(frames, {"external": left[i], "wrist": right[j]})
                if estimate is not None:
                    yield {"external": remaining["external"].pop(i), "wrist": remaining["wrist"].pop(j)}
    for role, unmatched in remaining.items():
        for row in unmatched.values():
            yield {role: row}


def coarse_detect(frames, kinds=FEATURES, *, on_missing_depth=None):
    """RGB contours and local depth only. Neither a precise circle nor a second camera is required."""
    detections = {role: {"peg": [], "hole": []} for role in frames}
    for role, frame in frames.items():
        for prior, boxes in regions(frame["rgb"], scored=True).items():
            for score, box in boxes:
                top, rim = [coarse_surface(frame, box, kind) for kind in ("peg", "hole")]
                # Polarity is only a prior. Distinct surface elevations can
                # identify a dark raised cap or a light recessed opening.
                kind = prior
                if top["center_mm"] is not None and rim["center_mm"] is not None:
                    delta = top["center_mm"][2] - rim["center_mm"][2]
                    # Convert MAD to Gaussian-equivalent spread, for ranking only.
                    uncertainty = 1.4826 * (top["height_mad_mm"] + rim["height_mad_mm"])
                    if abs(delta) > uncertainty:
                        kind = "peg" if delta > 0 else "hole"
                if kind in kinds:
                    detections[role][kind].append(dict(top if kind == "peg" else rim, score=score, box=box))
    items, completed = [], None
    for target in kinds:
        found = {k: row[target] for k, row in detections.items()}
        ranked = []
        for views in _associate(frames, found):
            center = _centers(views)
            if center["center_mm"] is None and len(views) == 2:
                stereo = triangulate(frames, views)
                center.update(center_mm=stereo["center_mm"], source="stereo_rgb")
            ranked.append(
                dict(
                    target=target,
                    views=views,
                    boxes={r: v["box"] for r, v in views.items()},
                    score=float(np.mean([v["score"] for v in views.values()])),
                    **center,
                )
            )
        if ranked and not any(item["center_mm"] is not None for item in ranked):
            if on_missing_depth:
                completed = on_missing_depth()
                on_missing_depth = None
            for item in ranked:
                for role, view in item["views"].items():
                    if role in (completed or {}):
                        view.update(coarse_surface(completed[role], view["box"], target, completed=True))
                item.update(_centers(item["views"]))
        ranked.sort(key=lambda v: (v["center_mm"] is not None, len(v["views"]), v["score"]), reverse=True)
        items.extend(ranked)
    return items


def measure_feature(frames, item, feature, *, radius_hint_mm=None):
    """Share one face fit per observation. Support never alters cached cap measurements."""
    from src.vision.bbox import peg_support
    from src.vision.circle_fit import measure_joint

    target = item["target"]
    if feature not in FEATURES.get(target, ()):
        raise ValueError("unknown_target_or_feature")
    if feature == "top_face" and radius_hint_mm is not None:
        # Verification is a separate read and must not replace an ordinary fit.
        return dict(measure_joint(frames, item["boxes"], target, radius_hint_mm=radius_hint_mm), feature=feature)
    if "_face" not in item:
        item["_face"] = measure_joint(frames, item["boxes"], target)
    face = item["_face"]
    report = dict(face, feature=feature, issues=list(face["issues"]), views=face["views"].copy())
    if feature in ("support", "top_face_and_support"):
        support = item.setdefault("_support", {})
        for role, view in face["views"].items():
            try:
                if role not in support:
                    support[role] = peg_support(frames[role], face["center_mm"], face["radius_mm"])
                report["views"][role] = dict(view, **support[role])
            except (ValueError, np.linalg.LinAlgError) as exc:
                report["issues"].append(f"{role}: {exc}")
        if support:
            report["support_z_mm"] = float(np.mean([v["support_z_mm"] for v in support.values()]))
            report["peg_length_mm"] = face["center_mm"][2] - report["support_z_mm"]
    return report


def render(frame, candidates, crop=False):
    rgb = frame["rgb"].copy()
    for label, box in candidates:
        x, y, r, b = box
        cv2.rectangle(rgb, (x, y), (r - 1, b - 1), (235, 176, 50), 2)
        cv2.putText(
            rgb,
            label.rsplit("-", 1)[-1],
            (x, max(y - 6, 16)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (255, 185, 50),
            1,
            cv2.LINE_AA,
        )
    h, w = rgb.shape[:2]
    area = [0, 0, w, h]
    if crop and candidates:
        x, y = np.min([b[:2] for _, b in candidates], axis=0)
        r, b = np.max([b[2:] for _, b in candidates], axis=0)
        pad = max(40, int(max(r - x, b - y) * 0.5))
        area = [max(0, int(x) - pad), max(0, int(y) - pad), min(w, int(r) + pad), min(h, int(b) + pad)]
        rgb = rgb[area[1] : area[3], area[0] : area[2]]
    return rgb, area
