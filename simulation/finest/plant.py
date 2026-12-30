# Adapted for InsertHarness from Fast-RUA. See licenses/finest/SOURCE.md and NOTICE.
"""Six-axis pregrasp experiments on FINEST's CPU insertion tasks."""

import tempfile
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation as R

from .envs import assets
from .envs._base_env import GymRenderingSpec
from .envs.tasks.insertion import ChargerInsertionEnv, ConnectorInsertionEnv, RegularInsertionEnv

TASKS = ("usb_a", "type_c", "triangle", "square", "pentagon", "octagon", "charger", "circle")
Z = np.array([0.0, 0.0, 1.0])
TOP = 3.0


def quat(rotation):
    return rotation.as_quat(scalar_first=True)


def rotation(rx, ry, yaw):
    return R.from_rotvec([rx, ry, 0], degrees=True) * R.from_euler("z", yaw, degrees=True)


def tilt_rotation(tilt, azimuth, yaw):
    a = np.deg2rad(azimuth)
    return rotation(-tilt * np.sin(a), tilt * np.cos(a), yaw)


def make_env(kind):
    """Compile a private arena, leaving upstream files and the native step API intact."""
    if kind not in TASKS:
        raise ValueError(kind)
    part = "triangle_upright" if kind == "triangle" else kind
    name = part + "_clearance_0p5mm_rect_fixture_rlscale1p5_v3"
    cls = RegularInsertionEnv
    if kind in ("usb_a", "type_c"):
        cls = ConnectorInsertionEnv
    if kind == "charger":
        cls, name = ChargerInsertionEnv, "charger_z_v1"
    asset = assets.load_insert_asset(name)
    with tempfile.TemporaryDirectory(prefix="finest-") as directory:
        xml_path = Path(directory) / "arena.xml"
        tree = assets.build_insert_arena_xml(asset, xml_path.parent)
        part_body = asset.names["peg_body"]
        eq = ET.SubElement(tree.getroot(), "equality")
        ET.SubElement(
            eq,
            "weld",
            name="in_hand",
            body1="panda_hand",
            body2=part_body,
            active="false",
            solref="0.002 1",
            solimp="0.9999 0.9999 0.001",
            torquescale="2",
        )
        contact = ET.SubElement(tree.getroot(), "contact")
        for body in ("panda_hand", "left_finger", "right_finger"):
            ET.SubElement(contact, "exclude", body1=body, body2=part_body)
        tree.write(xml_path, encoding="utf-8")
        return cls(
            xml_path=xml_path,
            asset_id=name,
            camera_keys=("front", "wrist"),
            render_mode=None,
            image_obs=False,
            randomize=False,
            randomize_dynamics=False,
            render_spec=GymRenderingSpec(height=960, width=1280),
            wrist_wrench_config={"actor_observation_enabled": True, "tare_enabled": True},
            physics_dt=0.001,
            time_limit=600.0,
        )


class Plant:
    width, height = 1280, 960

    def __init__(self, kind, tilt, azimuth, yaw=0.0, seed=1):
        self.kind = kind
        e = self.env = make_env(kind)
        m = self.model = e.model
        d = self.data = e._data
        self.pinch = e.pinch_site_id
        self.sensor = m.site("attachment_site").id
        self.rest = R.from_quat(e._down_quat(e._hand_yaw_offset), scalar_first=True)
        self.length = e._rl_peg_grasp_to_tip * 1000
        self.stroke = e._rl_socket_height * 1000
        self.depth = 14.0 if kind == "charger" else self.stroke
        for rule in e._reset_randomization_config.values():
            rule["enabled"] = False
        e._rl_initial_hand_pos = Z * (self.length + TOP) / 1000
        e._gripper_hold_width = e._rl_peg_grip_width
        e._gripper_settle_time = 0.0
        e._rollout_pos_gains = (4000.0,) * 3
        e._rollout_ori_gains = (1600.0,) * 3
        e.reset(seed=int(seed))
        self.origin = e._fixed_tip_pos().copy()
        self.start = self.origin + Z * (self.length + TOP) / 1000
        self._initialize(tilt_rotation(tilt, azimuth, yaw))
        self.trial = 0
        self.target = self.start.copy()
        self.orient = self.rest
        self.history = []
        self.renderer = None
        self.on_frame = None
        self.bias = np.zeros(6)
        self.invalid = ""
        self.hold(14)
        self.bias = np.mean(self.recent, axis=0)
        self.history.clear()
        self.initial = self.score()
        self.clock = d.time

    def _initialize(self, grasp):
        """Set the grasp once at reset. No free-joint writes during probes."""
        e, m, d = self.env, self.model, self.data
        ids = e._panda_dof_ids["single"]
        arm = e._panda_qpos_ids["single"]
        for _ in range(12):
            mj.mj_forward(m, d)
            dp = np.r_[self.start - self.pos, (self.rest * self.rot.inv()).as_rotvec()]
            if np.linalg.norm(dp) < 1e-10:
                break
            jac = e._site_jacobian(self.pinch, ids)
            d.qpos[arm] += np.linalg.lstsq(jac, dp, rcond=1e-8)[0]
        assert np.linalg.norm(dp) < 1e-7
        d.qvel[:] = 0.0
        e._set_gripper_qpos("single", e._gripper_hold_width)
        pegpos = self.start - grasp.apply(e._rl_peg_grasp_local)
        e._set_free_joint_pose(e._peg_qpos_adr, e._peg_qvel_adr, pegpos, quat(grasp))
        wid = m.equality("in_hand").id
        local = self.rest.inv() * grasp
        m.eq_data[wid, 3:6] = m.site_pos[self.pinch] - local.apply(e._rl_peg_grasp_local)
        m.eq_data[wid, 6:10] = quat(local)
        d.eq_active[wid] = 1
        d.qacc_warmstart[:] = 0
        mj.mj_forward(m, d)
        e._reset_velocity_buffers()
        e._reset_wrist_wrench()
        self.grasp_local = local
        self.recent = []

    @property
    def pos(self):
        return self.data.site_xpos[self.pinch].copy()

    @property
    def rot(self):
        return R.from_matrix(self.data.site_xmat[self.pinch].reshape(3, 3))

    def wrench(self):
        # MuJoCo reports the parent load on the child, rotated to the sensor frame.
        a = self.data.site_xmat[self.sensor].reshape(3, 3)
        return -(self.env._raw_wrist_wrench().reshape(2, 3) @ a.T).reshape(-1)

    def step_pose(self, pos, orient):
        e = self.env
        self.target, self.orient = pos.copy(), orient
        # Only the command conversion changes. FINEST handles all physical steps and scoring.
        _, _, _, truncated, info = e._advance_single_arm_target(pos, quat(orient), step_start=time.time())
        if truncated or e._last_mujoco_warning or not np.isfinite(e._data.qpos).all():
            self.invalid = info.get("invalid_physics_reason") or "truncated_or_warning"
        raw = self.wrench()
        self.recent = (self.recent + [raw])[-6:]
        ft = raw - self.bias
        met = e.compute_task_metrics()
        self.history.append(
            [
                self.data.time,
                self.trial,
                *((self.pos - self.origin) * 1000),
                *(self.rot * self.rest.inv()).as_rotvec(degrees=True),
                *ft,
                self.depth - met.root_z * 1000,
                met.peg_tilt_deg,
                np.rad2deg(met.signed_yaw_error_rad),
                met.tip_xy * 1000,
                int(e._compute_success_metrics()),
                *(1000 * (pos - self.origin)),
                *(orient * self.rest.inv()).as_rotvec(degrees=True),
            ]
        )
        if self.on_frame:
            self.on_frame(self)
        return ft

    def hold(self, n):
        for _ in range(n):
            self.step_pose(self.target, self.orient)
            if self.invalid:
                break

    def move(self, pos, orient):
        start, base = self.target, self.orient
        delta = (orient * base.inv()).as_rotvec()
        n = max(1, int(np.ceil(max(np.linalg.norm(pos - start) / 0.0006, np.linalg.norm(delta) / 0.012))))
        for u in np.linspace(1 / n, 1, n):
            self.step_pose(start + (pos - start) * u, R.from_rotvec(delta * u) * base)
            if self.invalid:
                break

    def score(self):
        e = self.env
        met = e.compute_task_metrics()
        actual = e._body_rot(e._peg_body_id)
        drift = np.rad2deg((actual * (self.rot * self.grasp_local).inv()).magnitude())
        tail = self.history[-8:]
        return dict(
            depth_mm=float(self.depth - met.root_z * 1000),
            tilt_deg=float(met.peg_tilt_deg),
            yaw_deg=float(np.rad2deg(met.signed_yaw_error_rad)),
            tip_error_mm=float(met.tip_xy * 1000),
            native=bool(e._compute_success_metrics()),
            weld_drift_deg=float(drift),
            success=bool(len(tail) == 8 and all(t[18] for t in tail) and not self.invalid),
            invalid=self.invalid,
        )

    def __enter__(self):
        return self

    def __exit__(self, *_):
        if self.renderer:
            self.renderer.close()
        self.env.close()

    def render(self, *, depth=False):
        if depth:
            raise ValueError("RGB sensors only")
        if self.renderer is None:
            self.renderer = mj.Renderer(self.model, height=self.height, width=self.width)
        frames = {}
        for name, cam in (("external", self.env._front_camera_id), ("wrist", self.env._wrist_camera_id)):
            self.renderer.update_scene(self.data, camera=cam)
            focal = self.height * 0.5 / np.tan(np.deg2rad(self.model.cam_fovy[cam]) / 2)
            K = np.array([[focal, 0.0, (self.width - 1) / 2], [0.0, focal, (self.height - 1) / 2], [0.0, 0.0, 1.0]])
            T = np.eye(4)
            T[:3, :3] = self.data.cam_xmat[cam].reshape(3, 3) @ np.diag([1, -1, -1])
            T[:3, 3] = self.data.cam_xpos[cam]
            frames[name] = dict(rgb=self.renderer.render(), time_s=float(self.data.time), K=K, T_world_camera=T)
        return frames

    def attempt(self, rx=0.0, ry=0.0, yaw=0.0, x=0.0, y=0.0):
        cmd = np.array([rx, ry, yaw, x, y], float)
        if not np.isfinite(cmd).all() or np.hypot(rx, ry) > 9 or abs(yaw) > 24 or max(abs(x), abs(y)) > 5:
            raise ValueError("Outside probe protocol")
        self.trial += 1
        dest = self.start + np.array([x, y, 0]) / 1000
        orient = rotation(rx, ry, yaw) * self.rest
        if self.trial > 1:
            self.move(np.r_[self.target[:2], self.start[2] + 0.004], self.orient)
            self.move(dest + Z * 0.004, orient)
            self.move(dest, orient)
        self.hold(15)
        self.bias = np.mean(self.recent, axis=0)
        begin = self.pos
        peak = 0.0
        status = "stroke"
        distance = TOP + self.stroke
        for dj in np.linspace(0, distance, int(np.ceil(distance / 0.12)) + 1)[1:]:
            if self.invalid:
                break
            ft = self.step_pose(dest - Z * dj / 1000, orient)
            peak = max(peak, np.linalg.norm(ft[:3]))
            if ft[2] > 0.55 or np.linalg.norm(ft[:3]) > 1.5 or np.linalg.norm(ft[3:]) > 0.15:
                status = "load"
                break
        self.hold(14)
        ft = np.mean(self.recent, axis=0) - self.bias
        tip = self.pos - self.length / 1000 * (self.rot * self.rest.inv()).apply(Z)
        moment = ft[3:] + np.cross(self.data.site_xpos[self.sensor] - tip, ft[:3])
        obs = dict(
            command=cmd.tolist(),
            status="overload" if self.invalid else status,
            travel=round(float((begin - self.pos)[2] * 1000), 4),
            tcp_mm=np.round((tip - self.origin) * 1000, 4).tolist(),
            hand_deg=(self.rot * self.rest.inv()).as_rotvec(degrees=True).round(5).tolist(),
            F_N=ft[:3].round(5).tolist(),
            Mwrist_Nmm=(ft[3:] * 1000).round(5).tolist(),
            Mtip_Nmm=(moment * 1000).round(5).tolist(),
        )
        score = self.score()
        score["peak_N"] = float(peak)
        return obs, score
