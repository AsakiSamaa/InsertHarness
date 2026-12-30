"""Paired ZU5 calibration for stationary camera observations only.

Keep the installed Jacobian, controller FK, force transformations and RPCs untouched.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

PROFILE = Path("analysis/ros_industrial_zu5_20261227/calibration_candidate.json")
LENGTHS = ("d1", "a2", "a3", "d4", "d5", "d6")
ANGLES = ("alpha2", "beta2", "alpha3", "beta3")


@dataclass(frozen=True)
class ObservationModel:
    capture: str
    sha256: str
    lengths: np.ndarray
    angles: np.ndarray
    eyes: dict
    source: Path
    kind: str = "joint4_offline_candidate"

    @classmethod
    def read(cls, path, serials, capture=None):
        from src.calibration.rig import HandEye, array, transform

        path = Path(path).resolve()
        blob = path.read_bytes()
        doc = json.loads(blob)
        if doc.get("schema") == 1 and doc.get("mode") == "dual":
            # A fixed-board result contains both new mounts and its companion
            # FK. Do not take either camera from the previous multi-session fit.
            opt = doc.get("optimization", {})
            key = Path(doc["source_session"]).name
            if (
                doc.get("status") != "accepted"
                or doc.get("method") != "ROS-Industrial fixed board, frozen ZU5 geometry"
                or opt.get("fixed_board") is not True
                or opt.get("robot_kinematics_fixed") is not True
                or doc.get("convention") != "parent_T_child transforms child into parent. Raw RGB optical frames, translation in meters."
                or key != "dual_" + doc["source_identity"][:12]
                or (capture is not None and capture != key)
            ):
                raise ValueError("Expected an accepted paired ZU5 fixed-board result for this capture")
            kind = "joint4_dual_result"
            mount = doc
        elif (doc.get("schema") == "zu5_ri_offline_v1"
              and doc.get("status") == "offline_candidate"
              and doc["convention"].startswith("parent_T_child, raw RGB optical frames.")
              and "transform translations in m" in doc["units"]):
            kind = "joint4_offline_candidate"
            key = capture or doc["latest_capture"]
            mount = doc["captures"][key]
        else:
            raise ValueError("Expected paired ZU5 raw-RGB calibration in metres")
        digest = hashlib.sha256(blob).hexdigest()
        lens = array([doc["controller"]["parameters_mm"][n] for n in LENGTHS], (6,)) / 1000
        angles = array([doc["effective_angles_rad"][n] for n in ANGLES], (4,))
        if ("effective_angles_deg" in doc or kind == "joint4_offline_candidate") and not np.allclose(
            np.rad2deg(angles), [doc["effective_angles_deg"][n] for n in ANGLES]
        ):
            raise ValueError("Inconsistent calibration units")
        eyes = {}
        for role, frame in (("external", "base_T_external"), ("wrist", "flange_T_wrist")):
            cam = doc["cameras"][role]
            profile = (cam["width"], cam["height"], cam["fps"])
            k = array(cam["camera_matrix"], (3, 3))
            d = array(cam["distortion_coefficients"], (8,))
            if (
                serials[role] != cam["serial"]
                or profile != (1280, 720, 30)
                or cam["distortion_model"] != "brown-conrady-k6"
                or min(k[0, 0], k[1, 1]) <= 0
                or not np.allclose(k[2], [0, 0, 1])
            ):
                raise ValueError(f"Incompatible {role} camera for this capture")
            # A cross-camera consistency score is not an absolute TCP validation.
            eyes[role] = HandEye(
                role,
                cam["serial"],
                transform(mount[frame]),
                k,
                d,
                profile,
                None,
                None,
                digest,
                status="accepted_session" if kind == "joint4_dual_result" else "offline_candidate",
            )
        return cls(key, digest, lens, angles, eyes, path, kind)

    def flange(self, q):
        """Companion joint4 FK. Apply local corrections before J3 and before d4."""
        q = np.asarray(q, float)
        if q.shape != (6,) or not np.isfinite(q).all():
            raise ValueError("Expected six finite joint angles")
        a2, b2, a3, b3 = self.angles

        def rot(axis, angle):
            return Rotation.from_euler(axis, angle).as_matrix()

        r2 = rot("z", q[0]) @ rot("x", np.pi / 2) @ rot("z", q[1])
        r3 = r2 @ rot("x", a2) @ rot("y", b2) @ rot("z", q[2])
        pre = r3 @ rot("x", a3) @ rot("y", b3)
        r4 = pre @ rot("z", q[3]) @ rot("x", np.pi / 2)
        r5 = r4 @ rot("z", q[4]) @ rot("x", -np.pi / 2)
        pose = np.eye(4)
        pose[:3, :3] = r5 @ rot("z", q[5])
        pose[:3, 3] = np.column_stack(([0, 0, 1], r2[:, 0], r3[:, 0], pre[:, 2], r4[:, 2], r5[:, 2])) @ self.lengths
        return pose

    def camera_poses(self, q):
        return dict(wrist=self.flange(q) @ self.eyes["wrist"].pose, external=self.eyes["external"].pose.copy())

    def align(self, views, frames, joints_at):
        # One common frame change, anchored at the same wrist exposure for both
        # cameras. Never mix a corrected wrist and a nominal external frame.
        wrist = views["wrist"]
        q = joints_at(wrist.pose_time)
        corrected = self.flange(q)
        nominal_from_fitted = wrist.base_T_flange @ np.linalg.inv(corrected)
        poses = self.camera_poses(q)
        for role, frame in frames.items():
            frame["fitted_base_T_camera"] = poses[role]
            frame["T_world_camera"] = nominal_from_fitted @ poses[role]
        return dict(
            capture=self.capture,
            observation_q_rad=q,
            nominal_from_fitted=nominal_from_fitted,
            fitted_base_T_camera=poses,
            fitted_base_T_flange=corrected,
        )
