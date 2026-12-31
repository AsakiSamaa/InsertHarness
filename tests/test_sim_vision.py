"""Offline tests for the measurement/decision boundary of both MuJoCo ports."""

import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from harness.observation_store import Archive
from harness.runtime.records import Records
from simulation.contact import ContactHost
from simulation.controller import Controller
from simulation.port import SimulationPort
from simulation.vision import SimVision


class TestSimGrip(unittest.TestCase):
    def test_empty_close_is_not_a_grasp(self):
        with SimulationPort("jaka-pick", tilt=0) as port:
            controller = Controller(port)
            result = controller.grip("close")
            self.assertFalse(result["holding"])
            self.assertFalse(result["closure_obstructed"])
            self.assertIsNone(result["lift_confirmed"])
            self.assertAlmostEqual(result["gap_mm"], result["requested_gap_mm"], places=1)
            self.assertFalse(controller.grip("open")["holding"])


@unittest.skipUnless(os.environ.get("MUJOCO_GL") or os.environ.get("DISPLAY"), "Needs a GL backend")
class TestSimVision(unittest.TestCase):
    def scene(self, engine, tilt=4):
        device = SimulationPort(engine, tilt=tilt)
        self.addCleanup(device.close)
        hidden = patch.object(device, "metrics", side_effect=AssertionError("scorer is private"))
        hidden.start()
        self.addCleanup(hidden.stop)
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        rec = Records(Path(directory.name), {})
        self.addCleanup(rec.close)
        controller = Controller(device)
        host = ContactHost(controller)
        store = Archive(SimpleNamespace(controller=controller, contact_log=host.log, host=host), rec)
        vision = SimVision(device, store)
        vision.detect(vision.capture())
        controller.set_offset(vision.tip_offset_mm)
        return vision, controller

    def test_finest_tip_frame_history_and_no_silent_rebinding(self):
        v, c = self.scene("finest")
        first = v.store.latest
        self.assertIsNone(c.offset)
        self.assertFalse(v.active)
        rim = v.query("locate", dict(target="hole"))
        self.assertFalse(v.active)
        v.query("select_hole", dict(measurement_id=rim["result_id"]))
        peg_id = next(i for i, item in first.objects.items() if item["target"] == "peg")
        measurement = v.query("measure_tip", dict(peg_id=peg_id))["data"]
        self.assertNotIn("peg", v.active)
        self.assertEqual(measurement["peg_id"], peg_id)
        self.assertIsNone(c.offset)
        tip = v.store.latest.measurements["shape"]["tip"]["tip_mm"]
        v.query("set_tcp", dict(measurement_id=measurement["candidate_id"]))
        np.testing.assert_allclose(c.tcp()[:3, 3] * 1000, tip)
        self.assertGreater(v.tip_offset_mm[2], 0)
        self.assertGreater(v.grasp["axis"][2], 0)
        initial_key = v.tcp_key()
        result = v.query("locate", {})
        self.assertNotEqual(first.id, result["data"]["obs_id"])
        self.assertEqual(v.tcp_key(), initial_key)
        self.assertEqual(v.active["hole"]["obs_id"], first.id)
        self.assertTrue(v.query("locate", dict(obs_id=first.id, target="hole"))["data"]["historical"])
        v.query("locate", dict(target="hole"))
        self.assertEqual(v.active["hole"]["obs_id"], first.id)
        v.query("select_hole", dict(measurement_id="latest"))
        self.assertEqual(v.active["hole"]["obs_id"], result["data"]["obs_id"])
        selection = v.query("inspect", dict(result_id=result["result_id"], fields=["shape"]))
        self.assertTrue(selection["data"]["historical_only"])
        # Partial visual fits stay visible without overriding a previously bound lever.
        empty = dict(held=None, tip=None, socket=None, relative=None, issues={"tip": "occluded"})
        with patch("simulation.vision.measure_scene", return_value=empty):
            failed = v.query("check_alignment", dict(mode="refresh"))
        self.assertEqual(failed["status"], "partial")
        self.assertIsNone(failed["data"]["fit"]["hand_to_tip_mm"])
        self.assertEqual(v.tcp_key(), initial_key)
        self.assertIsNotNone(v.previous_alignment_id)
        with self.assertRaisesRegex(ValueError, "unknown_tip_measurement"):
            v.query("set_tcp", dict(measurement_id="latest"))
        self.assertEqual(v.tcp_key(), initial_key)
        # Changing a real lever invalidates even a still-readable simulated contact.
        log = v.session.contact_log
        log.state, log.bottom = {"revision": 1}, {"first_contact_depth_mm": 21.98}
        v.history_ref, v.target_depth = "old", 8.0
        c.reference = np.zeros(6)
        old_fit = v._fit
        with patch.object(v, "_fit", side_effect=lambda obs: dict(old_fit(obs), hand_to_tip_mm=[0, 0, 46])):
            new = v.query("measure_tip", {})
        self.assertEqual(v.history_ref, "old")
        self.assertIsNotNone(c.reference)
        v.query("set_tcp", dict(measurement_id="latest"))
        self.assertEqual(v.active_tcp()["measurement_id"], new["result_id"])
        self.assertIsNone(v.history_ref)
        self.assertIsNone(v.target_depth)
        self.assertIsNone(log.state)
        self.assertIsNone(log.bottom)
        self.assertIsNone(c.reference)
        archived = v.store.read(v.previous_alignment_id, ["contact", "tare"])
        self.assertEqual(archived["data"]["contact"]["history_ref"], "old")

    def test_jaka_rgb_depth_and_contact_only_reads(self):
        v, _ = self.scene("jaka")
        first = v.store.latest
        np.testing.assert_array_equal(v.tip_offset_mm, np.zeros(3))
        self.assertAlmostEqual(v.state()["alignment"]["tilt_deg"], 4.0, places=4)
        self.assertFalse(v.active)
        ambiguous = v.query("locate", dict(target="hole"))
        self.assertIn("target_ambiguous", ambiguous["issues"])
        self.assertFalse(v.active)
        target = ambiguous["data"]["candidate_ids"][0]
        rim = v.query("locate", dict(id=target, feature="rim"))
        self.assertEqual(rim["status"], "ok")
        self.assertFalse(v.hole_measurement_failed)
        self.assertFalse(v.active)
        v.query("select_hole", dict(measurement_id=rim["result_id"]))
        self.assertIsNotNone(v.state()["alignment"]["tip_offset_xy_mm"])
        v.query("locate", dict(target="hole"))
        self.assertTrue(v.hole_measurement_failed)
        self.assertIsNotNone(v.state()["alignment"]["tip_offset_xy_mm"])
        with self.assertRaisesRegex(ValueError, "unknown_hole_measurement"):
            v.query("select_hole", dict(measurement_id="latest"))
        self.assertIsNotNone(v.query("measure_alignment", {})["data"]["signed_tip_s_mm"])
        depth = v.query("locate", dict(id=target, feature="depth"))
        self.assertGreater(depth["data"]["hole_depth_mm"], 0)
        self.assertIsNone(depth["data"]["bottom_confirmed"])
        v.query("inspect", dict(camera="wrist", ids=[v.active["hole"]["id"]]))
        image, meta = v.attachment
        self.assertGreater(image.size, 0)
        self.assertEqual(meta["obs_id"], first.id)
        pixel = v.query("locate", dict(camera="over_shoulder", pixel_xy=[640, 500]))
        self.assertEqual(len(pixel["data"]["xyz_mm"]), 3)
        v.contact = lambda: dict(previous_insertion={"actual_depth_mm": 1.25})
        with patch.object(v.port, "observe", side_effect=AssertionError("unsolicited render")):
            self.assertEqual(v.query("get_contact_response", {})["data"], v.contact())
            self.assertEqual(v.query("check_alignment", dict(mode="verify"))["data"]["contact"], v.contact())
            self.assertIsNone(v.query("check_alignment", {})["data"]["engaged"])

    def test_jaka_pick_lift_and_visual_tip_refresh(self):
        v, c = self.scene("jaka-pick", tilt=0)
        self.assertEqual(v.state()["phase"], "before_grasp")
        self.assertIsNone(c.offset)
        peg = next(item for item in v.store.latest.objects.values() if item["target"] == "peg")
        v.after_gripper(c.grip("open"))
        top = c.tcp()
        top[:2, 3] = np.asarray(peg["center_mm"][:2]) / 1000
        close = top.copy()
        close[2, 3] = (peg["center_mm"][2] - .3 * peg["peg_length_mm"]) / 1000
        c.follow([top, close])
        grasp = c.grip("close")
        self.assertTrue(grasp["closure_obstructed"])
        self.assertIsNone(grasp["lift_confirmed"])
        v.after_gripper(grasp)
        self.assertIsNone(c.offset)
        c.follow([top])
        receipt = v.query("check_alignment", dict(mode="refresh", peg_id=peg["id"]))
        fit = receipt["data"]["fit"]
        self.assertEqual(fit["source"], "fit_shaft")
        self.assertIsNone(v.grasp["peg_id"])
        self.assertIsNone(c.offset)
        self.assertEqual(receipt["result_id"], receipt["data"]["candidate_id"])
        with patch.object(v.port, "observe", side_effect=AssertionError("new frame during selection")):
            v.query("set_tcp", dict(measurement_id=receipt["result_id"]))
        np.testing.assert_allclose(c.offset, fit["hand_to_tip_mm"])
        self.assertGreater(c.offset[2], 0)
        self.assertGreater(fit["axis"][2], 0)
        self.assertEqual(v.tcp_key()[1], tuple(c.offset))
        v.after_gripper(c.grip("open"))
        self.assertIsNone(v.tip_offset_mm)
        self.assertIsNone(c.offset)
        with self.assertRaisesRegex(ValueError, "unknown_tip_measurement"):
            v.query("set_tcp", dict(measurement_id=receipt["result_id"]))


if __name__ == "__main__":
    unittest.main()
