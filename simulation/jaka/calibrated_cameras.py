"""Render the rectified RGB coordinate system used by the paired JAKA cameras."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import yaml

from src.calibration.observation_model import ObservationModel
from src.calibration.rig import array, transform


def _numbers(values):
    return " ".join(f"{v:.16g}" for v in np.ravel(values))


@dataclass(frozen=True)
class CalibratedCameras:
    width: int
    height: int
    K: dict[str, np.ndarray]
    parent_T_camera: dict[str, np.ndarray]

    @classmethod
    def from_eyes(cls, eyes, width, height):
        """Scale the entire rectified image, including the half-pixel border."""
        if any(type(n) is not int or n <= 0 for n in (width, height)):
            raise ValueError("expected positive integer camera dimensions")
        intrinsics, poses = {}, {}
        for name in ("external", "wrist"):
            eye = eyes[name]
            w, h, _ = eye.profile
            K = array(eye.K, (3, 3))
            if (min(w, h, K[0, 0], K[1, 1]) <= 0 or K[0, 1] or K[1, 0]
                    or not np.array_equal(K[2], [0, 0, 1])):
                raise ValueError(f"{name}: expected pinhole intrinsics without skew")
            sx, sy = width / w, height / h
            resize = np.array([[sx, 0, (sx - 1) / 2], [0, sy, (sy - 1) / 2], [0, 0, 1]])
            intrinsics[name] = resize @ K
            poses[name] = transform(eye.pose).copy()
        return cls(width, height, intrinsics, poses)

    def install(self, root):
        """Replace camera nodes and move the wrist housing before compiling MJCF."""
        # link0 includes the base height in world. Link6 is the flange before
        # the hand adapter. Use MuJoCo's actual joint poses throughout.
        for name, body in (("external", "link0"), ("wrist", "Link6")):
            parent = root.find(f".//body[@name='{body}']")
            if parent is None:
                raise ValueError(f"missing JAKA camera parent {body}")
            for node in root.findall(f".//camera[@name='{name}']/.."):
                node.remove(node.find(f"camera[@name='{name}']"))

            T = self.parent_T_camera[name]
            # OpenCV uses +Z forward and +Y down. The MJCF optical axis is -Z.
            pose = dict(pos=_numbers(T[:3, 3]), xyaxes=_numbers([T[:3, 0], -T[:3, 1]]))
            if name == "wrist":
                hand = root.find(".//body[@name='robotiq_base']")
                mount = hand.find("body[@name='wrist_mount']") if hand is not None else None
                if mount is not None:
                    # The housing origin is the lens. Keep its inertial and visual
                    # children together, discarding only the obsolete bracket.
                    hand.remove(mount)
                    for bracket in hand.findall("geom[@class='trim'][@type='box']"):
                        hand.remove(bracket)
                    mount.attrib.update(pose)
                    parent.append(mount)
                    parent, pose = mount, {}

            K = self.K[name]
            w, h = self.width, self.height
            # principalpixel specifies signed offsets about the sensor centre.
            # Only the focal/sensor ratio is observable. Use a common pixel pitch.
            ET.SubElement(
                parent, "camera", name=name, mode="fixed", resolution=f"{w} {h}",
                sensorsize=_numbers([w * 1e-3, h * 1e-3]),
                focalpixel=_numbers([K[0, 0], K[1, 1]]),
                principalpixel=_numbers([(w - 1) / 2 - K[0, 2], K[1, 2] - (h - 1) / 2]),
                **pose,
            )


def load_cameras(profile, width, height):
    """Read only the paired observation calibration, without opening any device."""
    profile = Path(profile).expanduser().resolve()
    options = json.loads(profile.read_text())
    if not options.get("observation_model"):
        raise ValueError("JAKA camera simulation requires a paired observation_model")
    station = yaml.safe_load((profile.parent / options["station"]).read_text())
    model = ObservationModel.read(profile.parent / options["observation_model"], station["cameras"])
    return CalibratedCameras.from_eyes(model.eyes, width, height)
