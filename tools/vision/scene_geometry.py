"""Shared RGB candidate ranking and the original non-structured scene tool."""

from __future__ import annotations

import time
from collections import Counter
from dataclasses import dataclass

import cv2
import numpy as np

from tools.vision.scene_depth import SceneDepth, preview_circle, surface_counts

ROLES = ("external", "wrist")
CAM = {"external": "over_shoulder", "wrist": "wrist"}


def midpoint(box):
    return (np.array(box[:2]) + box[2:] - np.ones(2)) / 2


def regions(rgb, *, scored=False):
    """Rank cap/rim hypotheses. Scores order RGB contours, not probabilities."""
    gray = cv2.GaussianBlur(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (5, 5), 1.1)
    h, w = gray.shape
    phi = np.linspace(0, 2 * np.pi, 40, endpoint=False)
    unit = np.array([np.cos(phi), np.sin(phi)])
    raw = []
    # Keep the fast coarse sweep and include Otsu for narrow dynamic ranges.
    auto = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[0]
    for threshold in sorted(set(range(0, 256, 8)) | {int(auto)}):
        binary = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)[1]
        for contour in cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]:
            x, y, a, b = cv2.boundingRect(contour)
            if len(contour) < 5:  # OpenCV fitEllipse requires five points.
                continue
            area = cv2.contourArea(contour)
            if not 0.55 < area / (a * b) < 0.87:
                continue
            (u, v), (m, M), angle = cv2.fitEllipse(contour)
            if m <= 0 or M <= 0:
                continue
            err = abs(area / (np.pi * m * M / 4) - 1)
            c, s = np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))
            rays = np.array([[c * m, -s * M], [s * m, c * M]]) @ unit / 2
            xx, yy = np.rint(
                np.array([u, v])[:, None, None] + rays[:, None, :] * np.array([0.65, 1.35])[None, :, None]
            ).astype(int)
            visible = ((xx >= 0) & (yy >= 0) & (xx < w) & (yy < h)).all(axis=0)
            if not visible.any():
                continue
            inside, outside = gray[yy[:, visible], xx[:, visible]].astype(float)
            contrast = np.median(inside - outside)
            if contrast == 0:
                continue
            target = "peg" if contrast > 0 else "hole"
            # The fixture colour and fit quality change the ranking only.
            surround = np.median(outside)
            context = (surround if target == "hole" else 255 - surround) / 255
            deviation = err * m / 2
            coverage = np.count_nonzero((inside > threshold) != (outside > threshold)) / len(phi)
            alignment = abs(threshold - np.median((inside + outside) / 2)) / abs(contrast)
            resolution = min(1.0, np.pi * m / len(phi))
            score = (coverage - alignment) * context * resolution / (1 + deviation)
            if score > 0:
                raw.append((float(score), target, [x, y, x + a, y + b]))
    result = {"peg": [], "hole": []}
    centers = {k: [] for k in result}
    for score, target, box in sorted(raw, reverse=True):
        x, y, r, b = box
        cx, cy = x + r, y + b  # twice the centre, for inexpensive duplicate suppression
        size = min(r - x, b - y)
        if not any((cx - u) ** 2 + (cy - v) ** 2 < (size / 2) ** 2 for u, v in centers[target]):
            centers[target].append((cx, cy))
            result[target].append((score, box) if scored else box)
    return result


def match_wrist(expected, candidates):
    """Only match a unique, independently detected rim near the reprojection."""
    size = np.subtract(expected[2:], expected[:2])
    if min(size) <= 0:
        return None
    matches = []
    for box in candidates:
        ratio = np.subtract(box[2:], box[:2]) / size
        if np.all((ratio > 0.6) & (ratio < 1.5)) and np.linalg.norm((midpoint(box) - midpoint(expected)) / size) < 0.5:
            matches.append(box)
    return matches[0] if len(matches) == 1 else None


def evidence(report, tol):
    """Keep partial quality measurements. A component flag cannot grant motion."""
    out = {"accepted": bool(report.get("accepted")), "issues": report.get("issues", [])}
    views = report.get("views", {})
    if not all(k in views for k in ROLES):
        return out
    rows = [views[k] for k in ROLES]
    points = np.array([v["center_mm"] for v in rows])
    delta = points[1] - points[0]
    radius = [v["radius_mm"] for v in rows]
    height_mad = [v["height_mad_mm"] for v in rows]
    out.update(
        center_estimate_mm=points.mean(axis=0).round(3).tolist(),
        diameter_mm=round(float(sum(radius)), 3),
        xy_disagreement_mm=round(float(np.linalg.norm(delta[:2])), 3),
        z_disagreement_mm=round(float(abs(delta[2])), 3),
        xyz_disagreement_mm=round(float(np.linalg.norm(delta)), 3),
        height_mad_mm=np.round(height_mad, 3).tolist(),
        xy_consistent=bool(np.linalg.norm(delta[:2]) <= tol),
        radius_consistent=bool(np.ptp(radius) <= tol),
        height_consistent=bool(abs(delta[2]) <= tol and max(height_mad) <= tol),
    )
    if all("support_z_mm" in v for v in rows):
        z = [v["support_z_mm"] for v in rows]
        mad = [v["support_mad_mm"] for v in rows]
        lengths = points[:, 2] - z
        out.update(
            support_z_mm=round(float(np.mean(z)), 3),
            support_mad_mm=np.round(mad, 3).tolist(),
            exposed_length_mm=round(float(lengths.mean()), 3),
            support_consistent=bool(np.ptp(z) <= tol and max(mad) <= tol),
            length_consistent=bool(np.ptp(lengths) <= tol and min(lengths) > tol),
        )
    return out


def triangulate(frames, fits):
    """Check depth against two calibrated image rays. The fitted pixels share the RGB-D inputs."""
    rays = []
    for role in ROLES:
        frame, fit = frames[role], fits.get(role)
        if fit is None or "center_px" not in fit:
            return None
        pose = frame["T_world_camera"]
        direction = pose[:3, :3] @ np.linalg.solve(frame["K"], np.r_[fit["center_px"], 1.0])
        rays.append((pose[:3, 3] * 1000, direction / np.linalg.norm(direction)))
    (o, u), (p, v) = rays
    system = np.column_stack((u, -v))
    distance, _, rank, singular = np.linalg.lstsq(system, p - o, rcond=None)
    if rank < 2 or not np.all(distance > 0):
        return None
    left, right = o + distance[0] * u, p + distance[1] * v
    center = (left + right) * 0.5
    return {
        "center_mm": center.round(3).tolist(),
        "ray_gap_mm": round(float(np.linalg.norm(left - right)), 3),
        "condition": round(float(singular[0] / singular[1]), 2),
        "raw_offsets_mm": [
            round(float(np.linalg.norm(center - fits[k]["center_mm"])), 3)
            if fits[k].get("center_mm") is not None
            else None
            for k in ROLES
        ],
    }


def proposals(frames, job, holding, completed=None):
    from src.vision.bbox import compare_views
    from src.vision.circle_fit import measure_circle, project_box

    found = {k: regions(frames[k]["rgb"]) for k in ROLES}
    tol = job["max_view_disagreement_mm"]
    items = []
    for kind in ("hole",) if holding else ("peg", "hole"):
        # Legacy eager fitting keeps its compute budget, in descending contour score.
        for box in found["external"][kind][:8]:
            boxes = {"external": box}
            raw, assisted = {}, {}
            issues, diagnostics = [], []
            match_source = None
            for role in ROLES:
                if role not in boxes:
                    break
                try:
                    raw[role] = measure_circle(frames[role], boxes[role], kind)
                except (ValueError, np.linalg.LinAlgError) as exc:
                    issues.append(f"{role}: {exc}")
                if completed is not None:
                    try:
                        assisted[role] = preview_circle(completed[role], boxes[role], kind)
                    except (ValueError, np.linalg.LinAlgError) as exc:
                        diagnostics.append(f"{role}: {exc}")
                if role == "external":
                    # Use the original projection first. Completion can propose an ROI,
                    # but neither an ambiguous match nor prediction alone can confirm it.
                    for source, fit in (("raw", raw), ("completed", assisted)):
                        if role not in fit:
                            continue
                        ext = fit[role]
                        try:
                            expected = project_box(frames["wrist"], ext["center_mm"], ext["radius_mm"])
                        except (ValueError, np.linalg.LinAlgError):
                            continue
                        wrist = match_wrist(expected, found["wrist"][kind])
                        if wrist is not None:
                            boxes["wrist"] = wrist
                            match_source = source
                            break
                    if not match_source:
                        issues.append("no unique wrist match")
            result = evidence(compare_views(raw, issues, kind, job), tol)
            item = dict(target=kind, boxes=boxes, paired_by=match_source, **result)
            check = triangulate(frames, raw)
            if check is not None:
                item["triangulation"] = check
            if completed is not None:
                preview = evidence(compare_views(assisted, diagnostics, kind, job), tol)
                preview.pop("accepted")  # A model-aided fit is never an accepted measurement.
                if not match_source:
                    preview["issues"].append("no unique wrist match")
                preview["surface_pixels"] = {k: surface_counts(completed[k], b, kind) for k, b in boxes.items()}
                item["depth_assist"] = preview
            items.append(item)
    # Two exterior hypotheses must never share a wrist detection.
    counts = Counter(tuple(t["boxes"]["wrist"]) for t in items if "wrist" in t["boxes"])
    for i, row in enumerate(items):
        if counts[tuple(row["boxes"].get("wrist", ()))] > 1:
            items[i] = {
                "target": row["target"],
                "boxes": {"external": row["boxes"]["external"]},
                "accepted": False,
                "issues": ["ambiguous wrist match"],
                "paired_by": None,
            }
    return items


@dataclass
class Snapshot:
    seq: int
    stamps: dict
    rgb: dict
    targets: list
    tcp_mm: list
    lost: list
    pairing_lost: list
    depth: dict
    alignment: np.ndarray

    def summary(self):
        return {
            "pair": self.seq,
            "exposure_s": self.stamps,
            "tcp_mm": self.tcp_mm,
            "targets": self.targets,
            "lost_ids": self.lost,
            "lost_wrist_matches": self.pairing_lost,
            "depth": self.depth,
            "units": "base mm, arrays ordered external,wrist",
            "use": "raw checks at top level, depth_assist and triangulation are diagnostic only, refine_geometry for goals",
        }

    def find(self, kind, anchor):
        matches = [
            t for t in self.targets if t["target"] == kind and t.get("id") == anchor and set(t["boxes"]) == set(ROLES)
        ]
        return matches[0] if len(matches) == 1 else None

    def picture(self, role, region="full"):
        image = self.rgb[role].copy()
        for t in self.targets:
            if role not in t["boxes"]:
                continue
            x, y, r, b = t["boxes"][role]
            color = (72, 240, 180) if t["accepted"] else (255, 186, 48)
            cv2.rectangle(image, (x, y), (r - 1, b - 1), color, 2)
            cv2.putText(image, t["id"], (x, max(y - 6, 16)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)
        if region != "full":
            matched = [t["boxes"][role] for t in self.targets if t["target"] == region and role in t["boxes"]]
            if len(matched) == 1:
                x, y, r, b = matched[0]
                pad = max(45, 2 * max(r - x, b - y))
                return image[max(0, y - pad) : b + pad, max(0, x - pad) : r + pad], "crop, observation only"
        return image, "full"


class SceneGeometry:
    """Sequential stationary pairs. No camera reads and no writes to motion geometry."""

    def __init__(self, job, record):
        self.job, self.record = job, record
        self.current = self.previous = None
        self.serial = 0
        self.depth = SceneDepth()

    def update(self, cameras, holding, tcp, *, contact=False):
        if self.current and self.current.seq == cameras.seq:
            return self.current
        start = time.monotonic()
        frames = cameras.frames
        completed, info = self.depth.prepare(cameras, contact)
        targets = proposals(frames, self.job, holding, completed)
        alignment = getattr(cameras, "nominal_from_fitted", np.eye(4))
        old = self.current.targets if self.current else []

        # The exterior camera is stationary. Do not associate on a moving wrist pixel.
        def close(a, b):
            if a["target"] != b["target"] or not all("external" in t["boxes"] for t in (a, b)):
                return False
            box = a["boxes"]["external"]
            return np.linalg.norm(midpoint(box) - midpoint(b["boxes"]["external"])) < 0.5 * min(
                box[2] - box[0], box[3] - box[1]
            )

        for t in targets:
            near = [o for o in old if close(t, o)]
            if len(near) == 1 and sum(close(o, near[0]) for o in targets) == 1:
                t["id"] = near[0]["id"]
                if "center_estimate_mm" in near[0] and "center_estimate_mm" in t:
                    # Align both exposures to the same fitted base even after a wrist move.
                    transform = alignment @ np.linalg.inv(self.current.alignment)
                    prior = transform[:3, :3] @ near[0]["center_estimate_mm"] + 1000 * transform[:3, 3]
                    t["observed_delta_mm"] = np.subtract(t["center_estimate_mm"], prior).round(3).tolist()
            else:
                self.serial += 1
                t["id"] = f"{t['target']}-{self.serial}"
            if "center_estimate_mm" in t:
                t["from_tcp_mm"] = np.subtract(t["center_estimate_mm"], tcp).round(3).tolist()
        lost = sorted({o["id"] for o in old} - {o["id"] for o in targets})
        paired = {o["id"] for o in old if "wrist" in o["boxes"]}
        pairing_lost = [t["id"] for t in targets if t["id"] in paired and "wrist" not in t["boxes"]]
        self.previous = self.current
        self.current = Snapshot(
            cameras.seq,
            {k: float(frames[k]["time_s"]) for k in ROLES},
            {k: frames[k]["rgb"] for k in ROLES},
            targets,
            np.round(tcp, 3).tolist(),
            lost,
            pairing_lost,
            info,
            alignment.copy(),
        )
        self.record(dict(kind="scene_geometry", seconds=time.monotonic() - start, **self.current.summary()))
        return self.current


def select_images(scene, event, items, request=None):
    """Reserve previous/current for real temporal comparisons, never overlay variants."""
    snap, prior = scene.current, scene.previous
    roles, region, compare = ROLES, "full", False
    skills = {item["skill"] for item in items}
    if request:
        camera = request["camera"]
        roles = ROLES if camera == "both" else (camera,)
        region, compare = request["region"], request["compare"] == "previous"
    elif (
        skills & {"grasp", "verify"}
        or event in {"target_changed", "target_lost", "grasp_changed"}
        or snap.lost
        or snap.pairing_lost
    ):
        compare = True
    elif event in {"segment_complete", "observation_ready", "contact_feedback"} and not skills & {
        "observe",
        "attempt_insertion",
        "change_view",
        "gripper",
        "field_check",
    }:
        return []
    frames = [snap]
    if compare and prior and prior.seq != snap.seq and all(prior.stamps[k] < snap.stamps[k] for k in roles):
        frames.insert(0, prior)
    return [(frame, role, region) for frame in frames for role in roles]
