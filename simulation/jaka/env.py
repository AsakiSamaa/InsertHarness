"""Insertion tasks with joint servos and synchronized camera readout."""

from __future__ import annotations

import os
import sys

import mujoco as mj
import numpy as np

from simulation.jaka.scene import CAMERAS, HOLE_DEPTH, PEG_RADIUS, build_model

CONTROL_HZ = 100
DOWN = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
HOME = np.array([np.pi / 2, 1.5487, -1.7737, 1.7959, np.pi / 2, 0.0])
HOLD_STEPS = 15


def _vector(value, size, name):
    result = np.asarray(value, dtype=float)
    if result.shape != (size,) or not np.isfinite(result).all():
        raise ValueError(f"{name} must contain {size} finite values")
    return result


def _rotation(rotvec_deg):
    angle = np.linalg.norm(rotvec_deg)
    if angle == 0:
        return np.eye(3)
    quat, matrix = np.empty(4), np.empty(9)
    mj.mju_axisAngle2Quat(quat, rotvec_deg / angle, np.deg2rad(angle))
    mj.mju_quat2Mat(matrix, quat)
    return matrix.reshape(3, 3)


class PegInHoleEnv:
    """One step is 10 ms. Commands are relative to the previous set point, in world axes."""

    def __init__(
        self,
        clearance_mm=0.1,
        *,
        width=960,
        height=720,
        use_meshes=True,
        seed=0,
        pick=False,
        hand_frame=False,
        cameras=None,
        finest_kind=None,
        layout_xy_mm=(0., 0.),
    ):
        self.pick = pick
        self.hand_frame = hand_frame
        if hand_frame and not pick:
            raise ValueError("hand_frame needs the free-peg task")
        self.cameras = cameras
        if cameras and (cameras.width, cameras.height) != (width, height):
            raise ValueError("camera intrinsics and render size must agree")
        self._layout = _vector(layout_xy_mm, 2, "layout_xy_mm") / 1000
        self._part = None
        if finest_kind is not None:
            from .finest_parts import part

            self._part = part(finest_kind)
            clearance_mm = self._part.clearance_mm
        self.model = m = build_model(clearance_mm, use_meshes=use_meshes, pick=pick,
                                     cameras=cameras, finest_kind=finest_kind)
        self.data = mj.MjData(m)
        self._ik = mj.MjData(m)
        self._tip = m.site("tip").id
        self._release_site = m.site("tcp").id if pick else self._tip
        self._tcp = m.site("robotiq_pinch").id if hand_frame else self._release_site
        if pick:
            self._pads = [m.geom(f"robotiq_{side}_pad1").id for side in ("right", "left")]
        self._entry = m.site("entry").id
        self._fixture = m.body("fixture").mocapid[0]
        self._mount = m.body("robotiq_base_mount").id
        self._wrist_site = m.site("tool_wrench_site").id
        self._peg = m.geom("peg").id
        self._part_geom = m.geom_bodyid == m.geom_bodyid[self._peg]
        self._bottom = m.geom("bottom").id
        self._nsub = round(1 / (CONTROL_HZ * m.opt.timestep))
        self.clearance_mm = clearance_mm
        if not (
            isinstance(width, int)
            and isinstance(height, int)
            and 0 < width <= m.vis.global_.offwidth
            and 0 < height <= m.vis.global_.offheight
        ):
            raise ValueError("camera size must fit within 1280 x 960")
        self.width, self.height = width, height
        m.cam_resolution[:] = [width, height]
        self._renderer = None
        self._depth_renderer = None
        self._loads = np.empty((self._nsub, 6))
        self._rng = np.random.default_rng(seed)
        self.reset()

    def _solve(self, xyz, rotation, initial):
        """Solve on scratch kinematics. No modification of the simulated arm or part."""
        m, d = self.model, self._ik
        d.qpos[:6] = initial
        jac = np.empty((6, m.nv))
        for _ in range(24):
            mj.mj_kinematics(m, d)
            mj.mj_comPos(m, d)
            rel = rotation @ d.site_xmat[self._tcp].reshape(3, 3).T
            delta = xyz - d.site_xpos[self._tcp]
            omega = 0.5 * (rel - rel.T)
            error = np.array([*delta, omega[2, 1], omega[0, 2], omega[1, 0]])
            if np.max(np.abs(error)) < 1e-10 and np.trace(rel) > 0:
                if np.all((m.jnt_range[:6, 0] < d.qpos[:6]) & (d.qpos[:6] < m.jnt_range[:6, 1])):
                    return d.qpos[:6].copy()
                break
            mj.mj_jacSite(m, d, jac[:3], jac[3:], self._tcp)
            arm = jac[:, :6]
            dq = np.linalg.solve(arm @ arm.T + 1e-9 * np.eye(6), error)
            d.qpos[:6] += np.clip(arm.T @ dq, -0.15, 0.15)
        raise ValueError("unreachable target or arm joint limit exceeded")

    def reset(
        self,
        *,
        seed=None,
        hole_offset_mm=None,
        tilt_deg=(0.0, 0.0),
        yaw_deg=0.0,
        height_mm=None,
        peg_offset_mm=None,
    ):
        """Sample a new fixed fixture XY offset. The robot does not track the sampled hole."""
        if height_mm is None:
            height_mm = 85.0 if self.pick else 30.0
        if not self.pick and peg_offset_mm is not None:
            raise ValueError("peg_offset_mm needs pick=True")
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        xy = (
            self._rng.uniform(-4.0, 4.0, size=2)
            if hole_offset_mm is None
            else _vector(hole_offset_mm, 2, "hole_offset_mm")
        )
        tilt = _vector(tilt_deg, 2, "tilt_deg")
        if np.max(np.abs(xy)) > 100 or np.linalg.norm(tilt) > 10:
            raise ValueError("reset must be within 100 mm per axis and 10 degrees of vertical")
        if not 0 < height_mm <= 150 or height_mm <= 1000 * PEG_RADIUS * np.sin(
            np.deg2rad(np.linalg.norm(tilt))
        ):
            raise ValueError("the entire peg must start above the plate, up to 150 mm")
        m, d = self.model, self.data
        mj.mj_resetData(m, d)
        d.mocap_pos[self._fixture, :2] += self._layout
        # Use the nominal entry only. XY randomization moves the fixture, never the cameras.
        self._target = (
            d.mocap_pos[self._fixture] + m.site_pos[self._entry] + [0, 0, height_mm / 1000]
        )
        if self.pick:
            peg_xy = (
                self._rng.uniform(-8, 8, size=2)
                if peg_offset_mm is None
                else _vector(peg_offset_mm, 2, "peg_offset_mm")
            )
            if np.max(np.abs(peg_xy)) > 25:
                raise ValueError("peg offset must be within 25 mm per axis")
            d.joint("free_peg").qpos[:2] += self._layout + peg_xy / 1000
            d.qpos[6:8] = d.ctrl[6:] = 0.006
            self._target[:2] = self._layout + [-0.17, 0.525]
            if self.hand_frame:
                self._target[2] += 0.05
            self._start_z = d.joint("free_peg").qpos[2]
            self._lifted = self._inserted = self._released = False
            self._withdrawn = False
            self._milestones = {}
            self._run_peak_force = 0.
        self._rotation = _rotation(np.r_[tilt, 0.0]) @ _rotation(_vector([0., 0., yaw_deg], 3, "yaw_deg")) @ DOWN
        d.mocap_pos[self._fixture, :2] += xy / 1000
        d.qpos[:6] = self._solve(self._target, self._rotation, HOME)
        d.ctrl[:6] = d.qpos[:6]
        mj.mj_forward(m, d)
        d.qfrc_applied[:6] = d.qfrc_bias[:6]
        mj.mj_forward(m, d)
        if d.ncon and (
            not self.pick
            or any(m.geom("table_top").id not in g or not self._part_geom[g].any()
                   for g in d.contact.geom)
        ):
            raise RuntimeError("unexpected contact in initial configuration")
        self._held = 0
        self._wrench = self._reaction()
        self._contact = self._bottom_contact = False
        self._penetration_um = self._peak_force = 0.0
        self._limited = False
        return self.observe()

    def _reaction(self):
        """World-frame force and moment about the wrist sensor, with static tool load removed."""
        m, d = self.model, self.data
        gravity = m.body_subtreemass[self._mount] * m.opt.gravity
        lever = d.subtree_com[self._mount] - d.site_xpos[self._wrist_site]
        rotation = d.site_xmat[self._wrist_site].reshape(3, 3)
        moment = np.empty(3)
        mj.mju_cross(moment, lever, gravity)
        reading = -(d.sensordata.reshape(2, 3) @ rotation.T)
        reading[0] -= gravity
        reading[1] -= moment
        return reading.ravel()

    def _contacts(self):
        # Capture short impacts even if contact has ceased at the 100 Hz boundary.
        pairs = self.data.contact.geom
        mask = self._part_geom[pairs].any(axis=1)
        if self.pick:
            pad_contacts = [((pairs == pad).any(axis=1) & mask) for pad in self._pads]
            if all(hit.any() for hit in pad_contacts):
                if not self._lifted and self.data.joint("free_peg").qpos[2] > self._start_z + 0.01:
                    self._lifted = True
                if self._lifted and not self._inserted and (pairs[mask] == self._bottom).any():
                    self._inserted = self._geometry()["seated"]
            mask &= ~(pad_contacts[0] | pad_contacts[1])
        if mask.any():
            self._contact = True
            self._bottom_contact |= bool((pairs[mask] == self._bottom).any())
            penetration = -float(self.data.contact.dist[mask].min()) * 1e6
            self._penetration_um = max(self._penetration_um, penetration)

    def step(self, delta_mm=(0.0, 0.0, 0.0), rotvec_deg=(0.0, 0.0, 0.0), *, gap_mm=None):
        """Apply one world-frame translation and rotation about the commanded tip."""
        dx = _vector(delta_mm, 3, "delta_mm")
        dr = _vector(rotvec_deg, 3, "rotvec_deg")
        if np.linalg.norm(dx) > 0.25000001 or np.linalg.norm(dr) > 0.10000001:
            raise ValueError("per 10 ms use at most 0.25 mm and 0.1 degrees")
        m, d = self.model, self.data
        target = self._target + dx / 1000
        rotation = _rotation(dr) @ self._rotation
        # Bound further motion into a constraint while allowing tangential corrections.
        tip = d.site_xpos[self._tcp]
        blocked = np.abs(target - tip) > np.maximum(0.00125, np.abs(self._target - tip))
        target[blocked] = self._target[blocked]
        # For small increments, a smaller trace of the relative rotation means
        # more angular tracking error. Stop accumulating at 0.6 degrees.
        actual = d.site_xmat[self._tcp].reshape(3, 3)
        threshold = min(1 + 2 * np.cos(np.deg2rad(0.6)), np.trace(self._rotation @ actual.T))
        angular_limit = np.trace(rotation @ actual.T) < threshold
        if angular_limit:
            rotation = self._rotation
        if gap_mm is not None and (not self.pick or not 6 <= gap_mm <= 28):
            raise ValueError("jaw command requires pick=True and a 6 to 28 mm opening")
        start = d.ctrl[:6].copy()
        goal = self._solve(target, rotation, start)
        if np.max(np.abs(goal - start)) > 0.01:
            raise ValueError("requested joint speed exceeds 1 rad/s")
        self._target, self._rotation = target, rotation
        self._limited = bool(blocked.any() or angular_limit)
        # Interpolate joint position set points at the physics rate. Contacts act on
        # the actual articulated model throughout. The live qpos is only set by reset().
        self._contact = self._bottom_contact = False
        self._penetration_um = 0.0
        if gap_mm is not None:
            d.ctrl[6:] = (gap_mm - 12) / 2000
        increment = (goal - start) / self._nsub
        for i in range(self._nsub):
            d.ctrl[:6] = start + (i + 1) * increment
            d.qfrc_applied[:6] = d.qfrc_bias[:6]
            mj.mj_step(m, d)
            self._loads[i] = self._reaction()
            if d.ncon:
                self._contacts()
        mj.mj_forward(m, d)
        if d.ncon:
            self._contacts()
        self._wrench = self._loads.mean(axis=0)
        self._peak_force = float(np.linalg.norm(self._loads[:, :3], axis=1).max())
        if (
            d.warning.number.any()
            or not np.isfinite(d.qpos).all()
            or not np.isfinite(self._wrench).all()
        ):
            raise RuntimeError(f"MuJoCo integration failed. Warning counts {d.warning.number}")
        valid = self._geometry()["seated"]
        if self._part is not None:
            # Require a physical release and both pads clear of the entire part.
            self._run_peak_force = max(self._run_peak_force, self._peak_force)
            pairs = d.contact.geom
            touching = self._part_geom[pairs].any(axis=1) & np.isin(pairs, self._pads).any(axis=1)
            gap_mm = 12 + 1000 * sum(d.qpos[6:8])
            self._released = bool(self._lifted and not touching.any() and gap_mm > self._part.grip_width_mm + 1)
            pad_bottom = min(d.geom_xpos[i, 2] - abs(d.geom_xmat[i].reshape(3, 3)[2]) @ m.geom_size[i]
                             for i in self._pads)
            peg_top = d.site_xpos[self._tip, 2] + self._part.length_mm / 1000
            self._withdrawn = bool(self._released and pad_bottom > peg_top + .01)
            valid = valid and self._inserted and self._withdrawn and self._bottom_contact
            for name, reached in (("lifted", self._lifted), ("seated_in_grasp", self._inserted),
                                  ("released", self._released), ("withdrawn", self._withdrawn)):
                if reached and name not in self._milestones:
                    self._milestones[name] = float(d.time)
        elif self.pick:
            self._released = bool(
                self._lifted
                and min(d.qpos[6:8]) > 0.003
                and d.site_xpos[self._release_site, 2] - d.site_xpos[self._tip, 2] > 0.022
            )
            valid = valid and self._inserted and self._released and self._bottom_contact
        self._held = self._held + 1 if valid else 0
        return self.observe()

    def observe(self):
        """Non-visual measurements and controller state. No fixture or success information."""
        d = self.data
        quat = np.empty(4)
        mj.mju_mat2Quat(quat, d.site_xmat[self._tcp])
        wrench = self._wrench.copy()
        if self.hand_frame:
            # Reproducible synthetic cable/pose bias for the adaptive benchmark.
            x, y, z = d.site_xpos[self._tcp] - [-0.17, 0.525, 0.88]
            wrench += np.array(
                [
                    0.06 + 0.8 * x,
                    0.025 + 0.3 * y,
                    0.035 + 0.55 * x + 0.15 * z,
                    0.01 * y,
                    0.012 * x,
                    0,
                ]
            )
        return {
            "time_s": float(d.time),
            "qpos_rad": d.qpos[:6].copy(),
            "qvel_rad_s": d.qvel[:6].copy(),
            "tcp_pos_m": d.site_xpos[self._tcp].copy(),
            "tcp_quat_wxyz": quat,
            "wrench_world": wrench,
            **(
                {"tcp_reference": "jaw_center", "target_rotation": self._rotation.copy()}
                if self.hand_frame
                else {}
            ),
            "target_m": self._target.copy(),
            "limited": self._limited,
        }

    def _geometry(self):
        d = self.data
        if self._part is not None:
            return self._part.geometry(d)
        offset = d.site_xpos[self._tip] - d.site_xpos[self._entry]
        axis = d.site_xmat[self._tip].reshape(3, 3)[:, 2]
        depth = -offset[2]
        tip_error = np.linalg.norm(offset[:2])
        entry_error = float("inf")
        fits = False
        if axis[2] < -1e-6:
            entry_error = np.linalg.norm(offset[:2] + depth * axis[:2] / axis[2])
            # Conservative envelope of the tilted cylinder from tip to mouth.
            extra = PEG_RADIUS * (1 / -axis[2] - 1)
            fits = max(entry_error, tip_error) + extra <= self.clearance_mm / 1000
        deepest = depth + PEG_RADIUS * np.linalg.norm(axis[:2])
        seated = fits and depth >= HOLE_DEPTH - 0.0001 and deepest <= HOLE_DEPTH + 0.00001
        return {
            "depth_mm": float(depth * 1000),
            "tip_error_mm": float(tip_error * 1000),
            "entry_error_mm": float(entry_error * 1000) if np.isfinite(entry_error) else None,
            "tilt_deg": float(np.degrees(np.arccos(np.clip(-axis[2], -1, 1)))),
            "seated": bool(seated),
        }

    def metrics(self):
        """Privileged diagnostics for evaluation, separate from observations."""
        return dict(
            **self._geometry(),
            **(dict(withdrawn=self._withdrawn, milestones_s=self._milestones.copy(),
                    episode_peak_force_N=self._run_peak_force) if self._part is not None else {}),
            **(
                {
                    "lifted": self._lifted,
                    "seated_in_grasp": self._inserted,
                    "released": self._released,
                }
                if self.pick
                else {}
            ),
            hole_m=self.data.site_xpos[self._entry].copy(),
            contact=self._contact,
            bottom_contact=self._bottom_contact,
            penetration_um=self._penetration_um,
            peak_force_N=self._peak_force,
            held_s=self._held / CONTROL_HZ,
            success=self._held >= HOLD_STEPS,
        )

    def render(self, *, depth=True):
        """Read both cameras at exactly data.time. Optical axes use OpenCV conventions."""
        if self._renderer is None:
            # The backend is chosen once when mujoco is first imported. Never
            # call into a display-dependent native GL context on a headless host.
            backend = getattr(mj.gl_context, "GLContext", None)
            if not backend or (
                sys.platform.startswith("linux")
                and not os.getenv("DISPLAY")
                and backend.__module__ == "mujoco.glfw"
            ):
                raise RuntimeError(
                    "Set MUJOCO_GL=egl before importing mujoco for headless rendering."
                )
            self._renderer = mj.Renderer(self.model, height=self.height, width=self.width)
        r, frames = self._renderer, {}
        for name in CAMERAS:
            i = self.model.camera(name).id
            focal = 0.5 * self.height / np.tan(0.5 * np.deg2rad(self.model.cam_fovy[i]))
            K = np.array(
                [[focal, 0, (self.width - 1) / 2], [0, focal, (self.height - 1) / 2], [0, 0, 1]]
            )
            if self.cameras is not None:
                K = self.cameras.K[name].copy()
            T = np.eye(4)
            T[:3, :3] = self.data.cam_xmat[i].reshape(3, 3) @ np.diag([1.0, -1.0, -1.0])
            T[:3, 3] = self.data.cam_xpos[i]
            r.update_scene(self.data, camera=name)
            frame = {
                "rgb": r.render(),
                "K": K,
                "T_world_camera": T,
                "time_s": float(self.data.time),
            }
            frames[name] = frame
        if depth:
            # A multisampled depth buffer can resolve to a subpixel sample instead
            # of the optical pixel centre. This matters at a 100 µm clearance.
            if self._depth_renderer is None:
                quality = self.model.vis.quality
                samples = quality.offsamples
                try:
                    quality.offsamples = 0
                    self._depth_renderer = mj.Renderer(
                        self.model, height=self.height, width=self.width
                    )
                    self._depth_renderer.enable_depth_rendering()
                finally:
                    quality.offsamples = samples
            for name in CAMERAS:
                self._depth_renderer.update_scene(self.data, camera=name)
                frames[name]["depth_m"] = self._depth_renderer.render()
        return frames

    def close(self):
        if self._depth_renderer is not None:
            self._depth_renderer.close()
            self._depth_renderer = None
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
