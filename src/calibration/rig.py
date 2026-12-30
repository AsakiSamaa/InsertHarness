"""Read accepted GelloJaka camera selections. Align raw Gemini Z to rectified RGB."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import yaml

ROLES = {"external": ("eye_to_hand", "base_T_camera"), "wrist": ("eye_in_hand", "flange_T_camera")}


class DepthFrameMissing(ValueError):
    """A frame arrived, but it contains no valid registered depth data."""


def read_config(path):
    path = Path(path).resolve()
    cfg = yaml.safe_load(path.read_text())
    for name in ("teleop_root", "calibration_dir"):
        cfg[name] = (path.parent / cfg[name]).resolve()
    if cfg.get("calibration_sources") is not None:
        cfg["calibration_sources"] = (path.parent / cfg["calibration_sources"]).resolve()
    motion = cfg["motion"]
    if motion.get("grasp_mode") == "estimate" and motion.get("overview_q_rad") is None:
        from src.calibration.reference import home_angles

        if (cfg["teleop_root"] / "teleop/calibration/reference.json").is_file():
            motion["overview_q_rad"] = home_angles(cfg["teleop_root"]).tolist()
    if motion.get("wrench_profile"):
        motion["wrench_profile"] = (path.parent / motion["wrench_profile"]).resolve()
    if set(cfg["cameras"]) != set(ROLES) or len(set(cfg["cameras"].values())) != 2:
        raise ValueError("expected distinct external and wrist serials")
    if not 0 < cfg["max_pair_skew_s"] <= 0.05 or not 0 < cfg["max_view_age_s"] <= 0.5:
        raise ValueError("invalid camera timing limits")
    for key in ("sync_timeout_s", "no_new_frame_timeout_s"):
        value = cfg.setdefault(key, 2.0)
        if type(value) not in (float, int) or not np.isfinite(value) or value <= 0:
            raise ValueError(f"invalid camera {key}")
    return cfg


def array(value, shape):
    a = np.asarray(value, dtype=float)
    if a.shape != shape or not np.isfinite(a).all():
        raise ValueError(f"expected finite array of shape {shape}")
    return a


def transform(value):
    t = array(value, (4, 4))
    r = t[:3, :3]
    if (
        not np.allclose(t[3], (0, 0, 0, 1))
        or not np.allclose(r.T @ r, np.eye(3), atol=1e-5)
        or np.linalg.det(r) < 0.9999
        or np.linalg.norm(t[:3, 3]) > 3
    ):
        raise ValueError("invalid rigid transform in metres")
    return t


def intrinsics(meta, name):
    k = meta[name + "_intrinsic"]
    d = meta[name + "_distortion"]
    K = array([[k["fx"], 0, k["cx"]], [0, k["fy"], k["cy"]], [0, 0, 1]], (3, 3))
    distortion = array([d[v] for v in ("k1", "k2", "p1", "p2", "k3", "k4", "k5", "k6")], (8,))
    shape = int(k["height"]), int(k["width"])
    profile = meta["profiles"]["color" if name == "rgb" else "depth"]
    if shape != (profile["height"], profile["width"]) or min(K[0, 0], K[1, 1]) <= 0:
        raise ValueError("camera intrinsics do not match stream")
    return K, distortion, shape


@dataclass(frozen=True)
class HandEye:
    role: str
    serial: str
    pose: np.ndarray
    K: np.ndarray
    distortion: np.ndarray
    profile: tuple
    heldout_mm: float
    heldout_deg: float
    sha256: str
    status: str = "accepted"

    @classmethod
    def read(cls, directory, role, serial):
        kind, _ = ROLES[role]
        return cls.from_file(Path(directory) / f"{kind}_{serial}.json", role, serial)

    @classmethod
    def from_file(cls, path, role, serial, *, diagnostic=False):
        kind, key = ROLES[role]
        path = Path(path)
        blob = path.read_bytes()
        d = json.loads(blob)
        status = d["status"]
        if diagnostic and path.name == "result.json" and status == "accepted" and "kind" not in d:
            validation = [r for r in d["residuals"] if r["split"] == "validation"]
            if len(validation) < 3 or len(validation) != d["validation_poses"]:
                raise ValueError("missing held-out validation")
            d["quality"] = {
                "max_heldout_translation_error_m": max(
                    r["translation_error_m"] for r in validation
                ),
                "max_heldout_rotation_error_deg": max(r["rotation_error_deg"] for r in validation),
            }
            d["kind"] = kind + "_selection"
            status = "accepted_session"
        if diagnostic and status == "accepted_provisionally":
            source = (path.parent / d["source_result"]).resolve()
            if not source.is_relative_to(path.parent.resolve()):
                raise ValueError("invalid calibration source")
            data = source.read_bytes()
            if (
                hashlib.sha256(data).hexdigest() != d["source_result_sha256"]
                or d["operator_acceptance"]["accepted"] is not True
                or not np.allclose(transform(json.loads(data)[key]), transform(d[key]))
            ):
                raise ValueError("provisional calibration provenance mismatch")
        cam = d["camera"]
        if (
            d["schema"] != 1
            or d["kind"] != kind + "_selection"
            or d["mode"] != kind.replace("_", "-")
            or (
                d["status"] != "accepted"
                and not (diagnostic and status == "accepted_provisionally")
            )
            or cam["serial"] != serial
            or d["camera_serial"] != serial
            or not d["units"].startswith("translation meters")
            or cam["distortion_model"] != "brown-conrady-k6"
        ):
            raise ValueError(f"{role}: unaccepted calibration, wrong role, units or serial")
        q = d["quality"]
        error = array(
            [q["max_heldout_translation_error_m"], q["max_heldout_rotation_error_deg"]], (2,)
        )
        K = array(cam["camera_matrix"], (3, 3))
        if min(error) < 0 or min(K[0, 0], K[1, 1]) <= 0 or not np.allclose(K[2], [0, 0, 1]):
            raise ValueError("invalid validation report or K")
        return cls(
            role,
            serial,
            transform(d[key]),
            K,
            array(cam["distortion_coefficients"], (8,)),
            (cam["width"], cam["height"], cam["fps"]),
            float(1000 * error[0]),
            float(error[1]),
            hashlib.sha256(blob).hexdigest(),
            status,
        )

    def extrinsic(self, meta, base_T_flange):
        color = meta["profiles"]["color"]
        profile = (color["width"], color["height"], color["fps"])
        if self.serial != meta["serial"] or self.profile != profile:
            raise ValueError(
                f"{self.role}: expected {self.serial} {self.profile}, received {meta['serial']} {profile}"
            )
        K, d, _ = intrinsics(meta, "rgb")
        if not np.allclose(self.K, K, atol=0.01) or not np.allclose(self.distortion, d, atol=1e-5):
            raise ValueError(f"{self.role}: incompatible intrinsics or distortion")
        return self.pose.copy() if self.role == "external" else transform(base_T_flange) @ self.pose


def register(meta, rgb, depth_u16, scale_mm):
    """Factory depth -> RGB coordinates, retaining nearest Z in occlusions."""
    K, D, shape = intrinsics(meta, "rgb")
    kd, dd, dshape = intrinsics(meta, "depth")
    if (
        rgb.shape != (*shape, 3)
        or rgb.dtype != np.uint8
        or depth_u16.shape != dshape
        or depth_u16.dtype != np.uint16
        or not 0 < scale_mm <= 10
    ):
        raise ValueError("invalid Gemini RGB-D pair or depth scale")
    t = np.eye(4)
    t[:3, :3] = array(meta["depth_to_rgb"]["rotation"], (3, 3))
    t[:3, 3] = array(meta["depth_to_rgb"]["translation_mm"], (3,)) / 1000.0
    transform(t)
    v, u = np.nonzero((depth_u16 > 0) & (depth_u16 < 65535))
    if not len(u):
        raise DepthFrameMissing("empty depth frame")
    rays = cv2.undistortPoints(np.stack([u, v], 1).astype(np.float32), kd, dd).reshape(-1, 2)
    xyz = (
        np.column_stack((rays, np.ones(len(v))))
        * (depth_u16[v, u] * float(scale_mm) / 1000.0)[:, None]
    )
    xyz = xyz @ t[:3, :3].T + t[:3, 3]
    xyz = xyz[(xyz[:, 2] > 0.05) & (xyz[:, 2] < 5) & np.isfinite(xyz).all(axis=1)]
    pix = xyz @ K.T
    x, y = np.rint(pix[:, :2] / pix[:, 2:]).astype(int).T
    inside = (x >= 0) & (y >= 0) & (x < shape[1]) & (y < shape[0])
    z = np.full(shape, np.inf, np.float32)
    np.minimum.at(z, (y[inside], x[inside]), xyz[inside, 2])
    z[~np.isfinite(z)] = 0.0
    if not z.any():
        raise DepthFrameMissing("no projected depth samples")
    return {"rgb": cv2.undistort(rgb, K, D), "depth_m": z, "K": K, "measured_depth_m": z.copy()}


@dataclass
class View:
    meta: dict
    rgb: np.ndarray
    depth: np.ndarray
    scale_mm: float
    rgb_time: float
    depth_time: float
    pose_time: float
    base_T_flange: np.ndarray

    def frame(self, calibration):
        pose = calibration.extrinsic(self.meta, self.base_T_flange)
        return dict(
            register(self.meta, self.rgb, self.depth, self.scale_mm),
            time_s=self.rgb_time,
            T_world_camera=pose,
        )


def check_timing(views, cfg, now=None):
    if set(views) != set(ROLES):
        raise ValueError("both RGB-D views are required")
    times = array([[v.rgb_time, v.depth_time, v.pose_time] for v in views.values()], (2, 3))
    if np.ptp(times) > cfg["max_pair_skew_s"]:
        raise ValueError("RGB-D or wrist pose skew exceeds limit")
    if now is not None and not (times.max() <= now <= times.min() + cfg["max_view_age_s"]):
        raise ValueError("stale camera or robot pose")
    return float(np.ptp(times))
