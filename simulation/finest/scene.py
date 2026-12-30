# Adapted for InsertHarness from Fast-RUA. See licenses/finest/SOURCE.md and NOTICE.
"""FINEST pregrasp reset and sensor simulator. The policy gets only the measured frames."""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from .plant import TASKS, Plant, mj

CAMERAS = ("external", "wrist")
SIGMA_MM = 0.6
DROPOUT = 0.01


def cases():
    """Deterministic smoke scenarios, independent of any archived trial plans."""
    return [
        (kind, dict(kind=kind, tilt=4.0, azimuth=0.0, yaw=0.0, seed=1))
        for kind in TASKS
    ]


def unit(rng):
    x = rng.normal(size=3)
    return x / np.linalg.norm(x)


class Scene(Plant):
    def __init__(self, **params):
        # Independent streams. The physical layout never depends on the camera noise.
        layout, mount, noise = np.random.SeedSequence([params["seed"], 2718]).spawn(3)
        rng = np.random.default_rng(layout)
        self.shift = rng.uniform(-15, 15, 2)
        self.fore, self.height_error = rng.uniform(-2, 2, 2)
        rng = np.random.default_rng(mount)
        self.mounts = {}
        for name in CAMERAS:
            delta = np.eye(4)
            delta[:3, :3] = Rotation.from_rotvec(unit(rng), degrees=True).as_matrix()
            delta[:3, 3] = unit(rng) * 0.0005
            self.mounts[name] = delta
        self.noise = np.random.default_rng(noise)
        super().__init__(**params)
        if self.invalid or self.initial["depth_mm"] > 0 or self.initial["native"]:
            raise ValueError("Invalid starting configuration")

    def _initialize(self, grasp):
        e = self.env
        pos = e._socket_init_pos.copy()
        pos[2] = e._socket_body_z0 + e.delta_h
        pos[:2] += self.shift * 0.001
        e._set_socket_pose(pos, e._socket_init_quat.copy())
        e._socket_ori_pose = np.r_[pos, e._socket_init_quat]
        mj.mj_forward(self.model, self.data)
        self.origin = e._fixed_tip_pos().copy()
        e._fixed_pos_obs_frame = self.origin.copy()
        # A side view at a fixed robot pose, independent of the sampled fixture translation.
        self.start = np.array([-0.100, 0.160, 1.043]) + self.rest.apply([-0.010, 0.044, 0.0])
        # Finger closing is local Y. The displacement of the object is along hand X and -Z.
        self.offset = self.rest.apply([self.fore, 0.0, -self.height_error]) / 1000
        original = e._rl_peg_grasp_local.copy()
        e._rl_peg_grasp_local = original - grasp.inv().apply(self.offset)
        try:
            super()._initialize(grasp)
        finally:
            e._rl_peg_grasp_local = original

    def hidden(self):
        return dict(
            hole_mm=(self.origin * 1000).tolist(),
            shift_mm=self.shift.tolist(),
            fore_mm=self.fore,
            height_mm=self.height_error,
            mount_local={name: delta.tolist() for name, delta in self.mounts.items()},
            initial=self.initial,
        )

    def sense(self, *, clean=False):
        """RGB and *optical* depth share a timestamp. Bias lives in each camera's local frame."""
        frames = self.render()
        self.renderer.enable_depth_rendering()
        try:
            for (name, f), cam in zip(frames.items(), (self.env._front_camera_id, self.env._wrist_camera_id)):
                self.renderer.update_scene(self.data, camera=cam)
                depth = self.renderer.render() * 1000.0
                if not clean:
                    f["T_world_camera"] = f["T_world_camera"] @ self.mounts[name]
                    depth += self.noise.normal(0, SIGMA_MM, depth.shape)
                    depth[self.noise.random(depth.shape) < DROPOUT] = 0
                f["depth_mm"] = np.where((depth > 0) & (depth < 3000), depth.round(1), 0).astype(np.float32)
        finally:
            self.renderer.disable_depth_rendering()
        return frames
