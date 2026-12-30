"""Standalone tests for the two MuJoCo ports. No device or network access."""

import os
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from simulation.port import SimulationPort, _at_tcp


class TestSimulationPort(unittest.TestCase):
    def test_moment_reference_and_units(self):
        # A +2 N load applied 100 mm above the TCP creates +0.2 N m about y.
        wrist = np.array([2, 0, 0, 0, -0.05, 0])
        sensor = np.array([0.2, 0.3, 0.5])
        tcp = np.array([0.2, 0.3, 0.4])
        np.testing.assert_allclose(_at_tcp(wrist, sensor, tcp), [2, 0, 0, 0, 0.15, 0])
        self.assertEqual(wrist[4], -0.05)

    def test_single_tick_world_setpoints_and_public_telemetry(self):
        delta = np.array([0.02, -0.01, 0.005])
        change = np.array([0.01, -0.01, 0.02])
        rotation = Rotation.from_rotvec(change, degrees=True).as_matrix()
        for engine in ("finest", "jaka"):
            with self.subTest(engine=engine), SimulationPort(engine) as port:
                start = port.read()
                start["target_m"][:] = 0
                start["target_rotation"][:] = 0
                origin = port.read()
                self.assertAlmostEqual(np.linalg.det(origin["target_rotation"]), 1.0)
                self.assertGreater(np.linalg.norm(origin["target_m"]), 0)
                for _ in range(2):
                    tick = port.increment(delta, change)
                    self.assertEqual(set(tick), {
                        "time_s", "wrench_world", "tcp_pos_m", "tcp_quat_wxyz",
                        "target_m", "target_rotation", "limited",
                    })
                    self.assertAlmostEqual(tick["time_s"] - origin["time_s"], port.period_s)
                    np.testing.assert_allclose(tick["target_m"], origin["target_m"] + delta / 1000)
                    np.testing.assert_allclose(
                        tick["target_rotation"], rotation @ origin["target_rotation"], atol=1e-12,
                    )
                    pose = port.tcp()
                    np.testing.assert_allclose(pose[:3, 3], tick["tcp_pos_m"])
                    expected = Rotation.from_quat(np.roll(tick["tcp_quat_wxyz"], -1))
                    np.testing.assert_allclose(pose[:3, :3], expected.as_matrix())
                    self.assertEqual(port.read()["time_s"], tick["time_s"])
                    origin = tick
                self.assertIn("success", port.metrics())
            port.close()

    def test_finest_bias_removed_once_before_changing_origin(self):
        with SimulationPort("finest") as port:
            sim = port._sim
            w = np.array([2.0, 0, 0, 0, -0.05, 0])
            with patch.object(sim, "wrench", return_value=w + sim.bias):
                sample = port.read()
            lever = sim.data.site_xpos[sim.sensor] - sample["tcp_pos_m"]
            expected = np.r_[w[:3], w[3:] + np.cross(lever, w[:3])]
            np.testing.assert_allclose(sample["wrench_world"], expected, atol=1e-12)

    def test_jaka_azimuth_and_yaw(self):
        with SimulationPort("jaka", tilt=4, azimuth=90, yaw=-2) as port:
            expected = Rotation.from_euler("XZ", [-4, -2], degrees=True) * port.rest
            np.testing.assert_allclose(port.read()["target_rotation"], expected.as_matrix(), atol=1e-12)

    def test_jaka_downward_contact_gives_positive_world_z_force(self):
        with SimulationPort("jaka", tilt=0, seed=1) as port:
            np.testing.assert_allclose(port.read()["wrench_world"], np.zeros(6), atol=1e-8)
            for _ in range(320):
                sample = port.increment((0, 0, -0.1))
                if sample["wrench_world"][2] > 1.0:
                    break
            self.assertGreater(sample["wrench_world"][2], 1.0)
            self.assertTrue(port.metrics()["contact"])

    @unittest.skipUnless(os.environ.get("MUJOCO_GL") or os.environ.get("DISPLAY"), "Needs a GL backend")
    def test_camera_pair_and_shape_fit_input(self):
        from tools.vision.shape_fit import measure_scene

        for engine in ("finest", "jaka"):
            with self.subTest(engine=engine), SimulationPort(engine) as port:
                stamp = port.read()["time_s"]
                frames = port.observe()
                self.assertEqual(set(frames), {"external", "wrist"})
                for frame in frames.values():
                    self.assertEqual(set(frame), {"rgb", "K", "T_world_camera", "depth_mm", "time_s"})
                    self.assertEqual(frame["time_s"], stamp)
                    self.assertEqual(frame["rgb"].shape, (960, 1280, 3))
                    self.assertEqual(frame["depth_mm"].shape, (960, 1280))
                    self.assertGreater(np.max(frame["depth_mm"]), 10.0)
                if engine == "finest":
                    self.assertIsNotNone(measure_scene(port, frames)["socket"])
                self.assertEqual(port.read()["time_s"], stamp)


if __name__ == "__main__":
    unittest.main()
