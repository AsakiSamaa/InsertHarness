"""Robot-specific mechanics shared by CPU MuJoCo and MJLab."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from typing import Literal

import numpy as np

RobotId = Literal["panda"]

# Alternative wrist seed for the two directions of the reset rotation, and
# checkpoints on the nominal vertical insertion used to score the IK branches.
FLEXIV_IK_WRIST_OFFSET = np.pi / 4
FLEXIV_IK_TRAVEL_FRACTIONS = (0.5, 1.0)


@dataclass(frozen=True)
class RobotSpec:
    robot_id: str
    home: tuple[float, ...]
    torque_limits: tuple[float, ...]
    finger_joints: tuple[str, ...]
    finger_signs: tuple[float, ...]
    hand_bodies: tuple[str, ...]
    finger_bodies: tuple[str, ...]
    max_width: float
    force_sensor: str
    torque_sensor: str
    position_sensor: str
    orientation_sensor: str
    gripper_pd: tuple[float, float, float] | None = None
    physics_dt: float = 0.002
    base_position: tuple[float, float, float] = (-0.8, 0.0, 0.924)
    arm_joints: tuple[str, ...] = tuple(f"joint{i}" for i in range(1, 8))
    arm_actuators: tuple[str, ...] = tuple(f"actuator{i}" for i in range(1, 8))
    tcp_site: str = "pinch"
    wrist_site: str = "attachment_site"
    gripper_actuator: str = "gripper_actuator"

    def width_to_control(self, width: float) -> float:
        width = float(np.clip(width, 0.0, self.max_width))
        return width * 0.5 if self.robot_id == "panda" else 9.404 * width - 0.155

    def finger_positions(self, width: float) -> np.ndarray:
        return self.width_to_control(width) * np.asarray(self.finger_signs)

    def measured_width(self, qpos: np.ndarray) -> float:
        if self.robot_id == "panda":
            return float(np.sum(qpos))
        return float(np.clip((qpos[0] + 0.155) / 9.404, 0.0, self.max_width))

    def identity(self) -> dict:
        payload = asdict(self)
        return {
            "robot_id": self.robot_id,
            "model_fingerprint": hashlib.sha256(
                json.dumps(payload, sort_keys=True).encode()
            ).hexdigest(),
        }


PANDA = RobotSpec(
    robot_id="panda",
    home=(0, -0.785, 0, -2.35, 0, 1.57, np.pi / 4),
    torque_limits=(87, 87, 87, 87, 12, 12, 12),
    finger_joints=("finger_joint1", "finger_joint2"),
    finger_signs=(1, 1),
    hand_bodies=("panda_hand", "left_finger", "right_finger"),
    finger_bodies=("left_finger", "right_finger"),
    max_width=0.08,
    force_sensor="panda/wrist_force",
    torque_sensor="panda/wrist_torque",
    position_sensor="franka/flange_pos",
    orientation_sensor="franka/flange_quat",
)


def get_robot(robot_id: str = "panda") -> RobotSpec:
    if robot_id != "panda":
        raise ValueError(f"This FINEST subset only includes Panda, got {robot_id!r}")
    return PANDA
