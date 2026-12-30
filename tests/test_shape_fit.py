"""Offline wrist fits on synthetic RGB-D only. No simulator or hardware needed."""

import json
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from tools.vision import shape_fit as fit


def synthetic_wrist(openings=1):
    """A raised grey face, rectangular holes, grey fingertips, no held part."""
    img = np.full((960, 1280, 3), 110, np.uint8)
    depth = np.full(img.shape[:2], 1100.0, np.float32)
    for x in (480, 740):
        img[120:180, x:x + 60] = 32
        depth[120:180, x:x + 60] = 875.0
    img[550:750, 400:800] = 190
    depth[550:750, 400:800] = 1035.0
    for x in {0: [], 1: [600], 2: [560, 640]}[openings]:
        img[630:671, x - 10:x + 11] = 50
        depth[630:671, x - 10:x + 11] = 1060.0
    transform = np.diag([1.0, -1.0, -1.0, 1.0])
    transform[2, 3] = 1.1
    return dict(
        rgb=img, depth_mm=depth, T_world_camera=transform,
        K=np.array([[1000, 0, 640], [0, 1000, 480], [0, 0, 1]]),
    )


class SensorOnly:
    pos = np.array([0.05, 0.1, 0.24])
    rest = rot = Rotation.from_euler("z", -90, degrees=True)

    def __init__(self, wrist):
        self.frames = {"wrist": wrist}
        self.captures = 0

    def sense(self):
        self.captures += 1
        return self.frames

    def __getattr__(self, name):
        raise AssertionError(f"Unexpected access to scene.{name}")


class ShapeFitTests(unittest.TestCase):
    def test_regular_sections_without_task_name(self):
        for n in (0, 3, 4, 5, 6, 8):
            with self.subTest(sides=n):
                angle = np.linspace(0, 2 * np.pi, n or 360, endpoint=False) + 0.33
                vertices = np.c_[np.cos(angle), np.sin(angle)] * 12 + [32, -10]
                step = np.linspace(0, 1, 80, endpoint=False)[:, None, None]
                outline = ((1 - step) * vertices + step * np.roll(vertices, -1, axis=0))
                poly = outline.transpose(1, 0, 2).reshape(-1, 2)
                self.assertEqual(fit.polygon(poly)[1], n)

    def test_single_and_twin_openings_without_shaft(self):
        for count in (1, 2):
            with self.subTest(count=count):
                scene = SensorOnly(synthetic_wrist(count))
                result = fit.measure_scene(scene)
                self.assertEqual(scene.captures, 1)
                self.assertEqual(result["socket"]["openings"], count)
                self.assertEqual(result["socket"]["section"], 2)
                np.testing.assert_allclose(result["socket"]["center_mm"], [-41.4, -175.95, 65], atol=1)
                self.assertIsNone(result["held"])
                self.assertIsNone(result["tip"])
                self.assertIn("held", result["issues"])
                self.assertNotIn("goal_mm", json.dumps(result, allow_nan=False))

    def test_missing_hole_never_creates_a_pose(self):
        scene = SensorOnly(synthetic_wrist(0))
        out = fit.measure_scene(scene, scene.frames)
        self.assertEqual(scene.captures, 0)
        self.assertIsNone(out["socket"])
        self.assertIsNone(out["relative"])
        self.assertIn("socket", out["issues"])

    def test_no_depth_no_oracle(self):
        frame = synthetic_wrist()
        frame["depth_mm"].fill(0)
        out = fit.measure_scene(SensorOnly(frame))
        self.assertEqual(out["issues"], {"view": "Insufficient depth"})
        self.assertTrue(all(out[k] is None for k in ("socket", "tip", "held", "relative")))


if __name__ == "__main__":
    unittest.main()
