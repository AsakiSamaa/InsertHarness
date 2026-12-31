"""Offline MuJoCo checks on the imported parts, independent of cameras and arm motion."""

import unittest
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from simulation.jaka.finest_parts import install, part
from simulation.jaka.scene import ASSETS


def workcell(kind="circle", *, jaka_colors=True):
    root = ET.parse(ASSETS / "workcell.xml").getroot()
    root.remove(root.find("sensor"))  # No arm in these component tests.
    ET.SubElement(root.find("default"), "geom", condim="4")
    peg = ET.SubElement(root.find("worldbody"), "body", name="peg", pos="-.229 .46 .745")
    ET.SubElement(peg, "freejoint", name="free_peg")
    assets = {}
    install(root, assets, kind, jaka_colors=jaka_colors)
    model = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"), assets=assets)
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    return model, data


class TestFinestParts(unittest.TestCase):
    def test_circle_is_free_and_uses_the_exported_dimensions(self):
        model, data = workcell()
        circle = part("circle")
        self.assertEqual((circle.width_mm, circle.length_mm, circle.grip_width_mm), (12., 75., 12.))
        self.assertEqual((circle.depth_mm, circle.grasp_mm, circle.clearance_mm), (37.5, 60., .25))
        self.assertEqual(model.neq, 0)
        self.assertEqual(model.joint("free_peg").type.item(), mj.mjtJoint.mjJNT_FREE)
        self.assertEqual(model.body_gravcomp[model.body("peg").id], 0)
        self.assertEqual(model.body("peg").mocapid.item(), -1)
        self.assertEqual(model.geom("peg").condim.item(), 3)
        np.testing.assert_allclose(data.site("tip").xpos, [-.229, .46, .720])
        np.testing.assert_allclose(data.site("grasp").xpos, [-.229, .46, .780])
        np.testing.assert_allclose(data.site("entry").xpos, [-.114, .482, .762])
        np.testing.assert_allclose(data.site("socket_bottom").xpos, [-.114, .482, .7245])
        self.assertFalse(circle.geometry(data)["native"])
        self.assertTrue(np.any(model.geom_matid == model.mat("brass").id))

    def test_native_proximity_precedes_real_bottom_contact(self):
        model, data = workcell()
        circle = part("circle")
        # Start half a millimetre above the floor, then let only gravity act.
        q = data.joint("free_peg").qpos
        q[:3] = data.body("fixture").xpos + [0., 0., .0005]
        q[3:] = [0., 0., 0., 1.]  # A half turn is immaterial for the circle.
        mj.mj_forward(model, data)
        metrics = circle.geometry(data)
        self.assertTrue(metrics["native"])
        self.assertFalse(metrics["seated"])
        self.assertEqual(metrics["yaw_deg"], 0.)
        self.assertEqual(data.ncon, 0)
        mj.mj_step(model, data, nstep=400)
        metrics = circle.geometry(data)
        self.assertAlmostEqual(metrics["depth_mm"], 37.5, places=3)
        self.assertTrue(metrics["seated"])
        self.assertTrue((data.contact.geom == model.geom("bottom").id).any())
        self.assertFalse(data.warning.number.any())

    def test_circle_wall_and_seat_use_radial_clearance(self):
        model, data = workcell()
        for offset, inside in ((.23, True), (.30, False)):
            with self.subTest(offset_mm=offset):
                data.joint("free_peg").qpos[:3] = data.body("fixture").xpos + [offset / 1000, 0., .00003]
                mj.mj_forward(model, data)
                self.assertEqual(data.ncon == 0, inside)
                self.assertEqual(part("circle").geometry(data)["seated"], inside)
                self.assertFalse((data.contact.geom == model.geom("bottom").id).any())

    def test_usb_a_has_a_keyed_socket_and_multiple_collision_surfaces(self):
        model, data = workcell("usb_a", jaka_colors=False)
        plug = part("usb_a")
        self.assertAlmostEqual(plug.depth_mm, 18.)
        self.assertAlmostEqual(plug.grip_width_mm, 21.6)
        self.assertEqual(plug.symmetry_order, 1)
        mask = model.geom_bodyid == model.body("peg").id
        self.assertGreater(np.count_nonzero(model.geom_contype[mask]), 2)
        self.assertFalse(np.any(model.geom_matid[mask] == model.mat("brass").id))
        q = data.joint("free_peg").qpos
        q[:3] = data.body("fixture").xpos + [0., 0., .0005]
        mj.mj_forward(model, data)
        self.assertTrue(plug.geometry(data)["native"])
        self.assertEqual(data.ncon, 0)
        q[3:] = [0., 0., 0., 1.]
        mj.mj_forward(model, data)
        self.assertFalse(plug.geometry(data)["native"])
        self.assertAlmostEqual(abs(plug.geometry(data)["yaw_deg"]), 180.)
        self.assertGreater(data.ncon, 0)
