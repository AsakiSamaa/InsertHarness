"""MuJoCo device adapter. World axes, SI feedback, mm and degree commands.

FINEST controls the pinch centre with a tilted part held in the hand. JAKA
controls the tip of a fixed round peg and tilts the whole tool. Only FINEST
uses the task selector "kind". Neither engine is asked to plan a trajectory.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation


def _at_tcp(wrist, sensor_m, tcp_m):
    # Both engines already report the reaction in world axes at the sensor.
    # Translate its moment from the sensor to the measured TCP, in N m.
    out = np.array(wrist, dtype=float, copy=True)
    out[3:] += np.cross(sensor_m - tcp_m, out[:3])
    return out


class SimulationPort:
    def __init__(self, engine, kind="usb_a", tilt=4.0, seed=1, yaw=0.0, azimuth=0.0):
        self.engine = engine
        if engine == "finest":
            from .finest.scene import Scene

            sim = Scene(kind=kind, tilt=tilt, seed=seed, yaw=yaw, azimuth=azimuth)
            self.period_s = float(sim.env.control_dt)
            self.rest = sim.rest
        elif engine in ("jaka", "jaka-pick"):
            from .jaka.env import CONTROL_HZ, DOWN, PegInHoleEnv

            a = np.deg2rad(azimuth)
            pick = engine == "jaka-pick"
            sim = PegInHoleEnv(seed=seed, use_meshes=False, width=1280, height=960,
                               pick=pick, hand_frame=pick)
            try:
                sim.reset(seed=seed, tilt_deg=(-tilt * np.sin(a), tilt * np.cos(a)), yaw_deg=yaw)
            except Exception:
                sim.close()
                raise
            self.period_s = 1.0 / CONTROL_HZ
            self.rest = Rotation.from_matrix(DOWN)
        else:
            raise ValueError(f"Unknown simulation engine {engine!r}")
        self._sim = sim

    def read(self):
        """Synchronized device telemetry only. No scene or scorer state."""
        sim = self._sim
        if self.engine == "finest":
            pos = sim.pos
            quat = np.roll(sim.rot.as_quat(), 1)
            # Plant.wrench is untared. Plant.step_pose already subtracts bias
            # from its return value, so always read the same raw channel here.
            wrist = sim.wrench() - sim.bias
            sensor = sim.data.site_xpos[sim.sensor]
            target, rotation, limited = sim.target, sim.orient.as_matrix(), False
            stamp = sim.data.time
        else:
            obs = sim.observe()
            pos, quat = obs["tcp_pos_m"], obs["tcp_quat_wxyz"]
            # PegInHoleEnv removes the static gravity load at the wrist and
            # averages over one servo tick. Keep that channel as measured.
            wrist = obs["wrench_world"]
            sensor = sim.data.site_xpos[sim._wrist_site]
            target, rotation, limited = obs["target_m"], sim._rotation, obs["limited"]
            stamp = obs["time_s"]
        return dict(
            time_s=float(stamp),
            wrench_world=_at_tcp(wrist, sensor, pos),
            tcp_pos_m=pos.copy(),
            tcp_quat_wxyz=quat.copy(),
            target_m=target.copy(),
            target_rotation=rotation.copy(),
            limited=bool(limited),
        )

    def tcp(self):
        """Measured world-from-TCP pose, with translation in metres."""
        obs = self.read()
        pose = np.eye(4)
        pose[:3, :3] = Rotation.from_quat(np.roll(obs["tcp_quat_wxyz"], -1)).as_matrix()
        pose[:3, 3] = obs["tcp_pos_m"]
        return pose

    def increment(self, dx, dr=(0.0, 0.0, 0.0), *, gap_mm=None):
        """Take exactly one control step relative to the last setpoint."""
        dx, dr = np.asarray(dx, dtype=float), np.asarray(dr, dtype=float)
        if dx.shape != (3,) or dr.shape != (3,) or not (np.isfinite(dx).all() and np.isfinite(dr).all()):
            raise ValueError("Expected finite three-vectors in mm and degrees")
        sim = self._sim
        if self.engine == "finest":
            change = Rotation.from_rotvec(dr, degrees=True)
            sim.step_pose(sim.target + dx / 1000.0, change * sim.orient)
            if sim.invalid:
                raise RuntimeError(f"FINEST integration failed: {sim.invalid}")
        else:
            sim.step(dx, dr, gap_mm=gap_mm)
        return self.read()

    def jaw_gap_mm(self):
        """Position feedback for the two simulated slides, without part or contact IDs."""
        if self.engine != "jaka-pick":
            raise ValueError("This fixture has a fixed grasp")
        return float(12 + 1000 * sum(self._sim.data.qpos[6:8]))

    def observe(self):
        """One RGB-D pair with OpenCV optical axes, depth mm, extrinsics m."""
        finest = self.engine == "finest"
        frames = self._sim.sense() if finest else self._sim.render(depth=True)
        pair = {}
        for name in ("external", "wrist"):
            f = frames[name]
            pair[name] = dict(
                rgb=f["rgb"],
                depth_mm=f["depth_mm"] if finest else f["depth_m"] * 1000.0,
                K=f["K"],
                T_world_camera=f["T_world_camera"],
                time_s=float(f["time_s"]),
            )
        return pair

    # Sensor-only interface consumed by tools.vision.shape_fit.measure_scene.
    sense = observe

    @property
    def pos(self):
        return self.read()["tcp_pos_m"]

    @property
    def rot(self):
        return Rotation.from_quat(np.roll(self.read()["tcp_quat_wxyz"], -1))

    def metrics(self):
        """Privileged evaluator output. Keep outside all policy inputs."""
        return self._sim.score() if self.engine == "finest" else self._sim.metrics()

    def close(self):
        if self._sim is not None:
            self._sim.__exit__(None, None, None)
            self._sim = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
