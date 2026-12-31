"""Synthetic MJCF and pinhole data. No station calibration, SDK or robot assets."""

import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from simulation.jaka.calibrated_cameras import CalibratedCameras, load_cameras


SCENE = """
<mujoco>
  <visual>
    <quality offsamples="0"/>
    <headlight ambient="1 1 1" diffuse="0 0 0" specular="0 0 0"/>
  </visual>
  <default><default class="trim"><geom size=".01 .01 .01"/></default></default>
  <worldbody>
    <camera name="external" pos=".5 .3 1"/>
    <geom type="box" pos=".2 .125 -.0005" size=".024 .025 .0005" rgba="1 0 0 1"/>
    <body name="link0" pos="0 0 .3">
      <body name="Link6">
        <joint name="slide" type="slide" axis="1 0 0"/>
        <joint name="yaw" type="hinge" axis="0 0 1"/>
        <inertial pos="0 0 0" mass=".2" diaginertia=".01 .01 .01"/>
        <body name="robotiq_base" pos=".13 0 .05">
          <geom class="trim" type="box"/>
          <geom class="trim" type="box" pos=".05 .01 0"/>
          <body name="wrist_mount" pos="0 .22 0" xyaxes="0 1 0 -1 0 0">
            <inertial pos="0 0 .01" mass=".07" diaginertia=".001 .002 .002"/>
            <camera name="wrist"/>
          </body>
        </body>
      </body>
    </body>
  </worldbody>
</mujoco>
"""


def synthetic_eyes():
    # Both cameras look down on the top face at z=0 from world z=1.
    pose = np.diag([1., -1., -1., 1.])
    pose[2, 3] = .7
    return {
        name: SimpleNamespace(pose=pose.copy(), profile=(640, 360, 30),
                              K=np.array([[500., 0., cx], [0., 240., cy], [0., 0., 1.]]))
        for name, cx, cy in (("wrist", 359.5, 146.5), ("external", 279.5, 206.5))
    }


def scene():
    cameras = CalibratedCameras.from_eyes(synthetic_eyes(), 320, 240)
    root = ET.fromstring(SCENE)
    cameras.install(root)
    return cameras, mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


class TestCalibratedCameras(unittest.TestCase):
    def test_read_paired_model_relative_to_profile_and_scale_pixel_centres(self):
        with tempfile.TemporaryDirectory() as tmp:
            profile = Path(tmp) / "profile.json"
            profile.write_text('{"station":"station.yaml","observation_model":"paired.json"}')
            roles = dict(external="test-a", wrist="test-b")
            (profile.parent / "station.yaml").write_text("cameras: {external: test-a, wrist: test-b}")
            with patch("simulation.jaka.calibrated_cameras.ObservationModel.read",
                       return_value=SimpleNamespace(eyes=synthetic_eyes())) as read:
                cameras = load_cameras(profile, 320, 240)
            read.assert_called_once_with(profile.resolve().parent / "paired.json", roles)
            np.testing.assert_allclose(cameras.K["wrist"], [[250, 0, 179.5], [0, 160, 97.5], [0, 0, 1]])
            profile.write_text("{}")
            with self.assertRaisesRegex(ValueError, "observation_model"):
                load_cameras(profile, 320, 240)

    def test_external_is_fixed_and_wrist_follows_flange_without_adapter_offset(self):
        cameras, model = scene()
        mount = model.body("wrist_mount")
        self.assertEqual(mount.parentid[0], model.body("Link6").id)
        self.assertEqual(model.body("robotiq_base").geomnum[0], 0)
        np.testing.assert_allclose(mount.inertia, [.001, .002, .002])
        self.assertAlmostEqual(mount.mass[0], .07)
        data = mj.MjData(model)
        for x, yaw in ((0., 0.), (.08, np.pi / 2)):
            data.qpos[:] = [x, yaw]
            mj.mj_forward(model, data)
            for name in ("external", "wrist"):
                cam = data.cam(name)
                np.testing.assert_allclose(cam.xpos, [x if name == "wrist" else 0., 0., 1.])
                rotation = cam.xmat.reshape(3, 3) @ np.diag([1., -1., -1.])
                parent = data.body("Link6" if name == "wrist" else "link0")
                expected = parent.xmat.reshape(3, 3) @ cameras.parent_T_camera[name][:3, :3]
                np.testing.assert_allclose(rotation, expected, atol=1e-12)

    @unittest.skipUnless(os.environ.get("MUJOCO_GL") or os.environ.get("DISPLAY"), "Needs a GL backend")
    def test_rendered_rgb_and_depth_match_off_axis_pinhole(self):
        cameras, model = scene()
        data = mj.MjData(model)
        data.qpos[0] = .08
        mj.mj_forward(model, data)
        with mj.Renderer(model, height=240, width=320) as renderer:
            for name in ("external", "wrist"):
                renderer.update_scene(data, camera=name)
                rgb = renderer.render()
                renderer.enable_depth_rendering()
                depth = renderer.render()
                renderer.disable_depth_rendering()
                marker = rgb[:, :, 0] > 100
                np.testing.assert_array_equal(marker, depth < 1.1)
                y, x = np.nonzero(marker)
                self.assertEqual(len(x), 12 * 8)
                np.testing.assert_allclose(depth[marker], 1., atol=1e-5)
                camera_x = .08 if name == "wrist" else 0.
                projected = cameras.K[name] @ [.2 - camera_x, -.125, 1.]
                np.testing.assert_allclose([x.mean(), y.mean()], projected[:2], atol=1e-5)
