"""Synthetic calibrated RGB-D observations. No device, renderer or model."""

import json
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np

from harness.observation_store import Observation
from simulation.vision import SimVision


def pair(z_mm, *, hidden=()):
    """Independent pinhole projections of a horizontal 12 mm cap over a plate."""
    v, u = np.indices((240, 320))
    frames = {}
    for role, x in (("external", -.025), ("wrist", .025)):
        T = np.diag([1., -1., -1., 1.])
        T[:3, 3] = [x, 0., .4]
        d = .4 - z_mm / 1000
        rgb = np.full((240, 320, 3), 40, dtype=np.uint8)
        depth = np.full((240, 320), .35)
        if role not in hidden:
            cap = np.hypot((u - 160) * d / 750 + x, (v - 120) * d / 750) < .006
            rgb[cap] = 220
            depth[cap] = d
        frames[role] = dict(rgb=rgb, T_world_camera=T, depth_m=depth, measured_depth_m=depth,
                            K=np.array([[750., 0., 160.], [0., 750., 120.], [0., 0., 1.]]))
    return frames


class TestVisualEvidence(unittest.TestCase):
    def setUp(self):
        self.jaw = np.diag([1., -1., -1., 1.])
        self.jaw[2, 3] = .07
        controller = SimpleNamespace(holding=True, offset=np.array([0., 0., 40.]), set_offset=Mock())
        hole = dict(id="o1-h2", result_id="r3", obs_id="o1", center_mm=[0., 0., 50.], radius_mm=6.5)
        host = SimpleNamespace(geometry={"hole": hole}, datum=dict(rim_z_mm=54., measurement_id="r4"),
                               datum_height_mm=lambda: 54.)
        session = SimpleNamespace(host=host, controller=controller,
                                  contact_log=SimpleNamespace(clear=Mock(), bottom={"samples": 2}))
        peg = dict(id="o1-p1", peg_length_mm=50., radius_mm=6.)
        store = SimpleNamespace(session=session, task_id="task", bump=Mock(),
                                observations={"o1": SimpleNamespace(objects={"o1-p1": peg})},
                                put=lambda skill, status, data, *args, **kw: data)
        port = SimpleNamespace(engine="jaka-pick", read=lambda: dict(time_s=1.),
                               tcp=lambda: self.jaw, jaw_gap_mm=lambda: 12.)
        self.v = SimVision(port, store)
        self.v.grasp = dict(peg_id="o1-p1", grasp_id="g1", hand_to_tip_mm=controller.offset,
                            axis=[0., 0., 1.])
        self.v.active["hole"] = hole
        self.v.capture = Mock(side_effect=AssertionError("unexpected exposure"))

    def frame(self, name, z=80., **kwargs):
        meta = dict(obs_id=name, time_s=1., jaw_at_wrist_exposure=self.jaw.copy(),
                    holding=self.v.holding, calibration=self.v.calibration.copy())
        obs = Observation(meta, pair(z, **kwargs))
        self.v.store.latest = obs
        return obs

    def test_automatic_and_verify_share_rgbd_fit_without_changing_datum(self):
        v = self.v
        obs = self.frame("o2")
        measurement = v.visual_evidence(obs)
        json.dumps(measurement, allow_nan=False)
        self.assertEqual(measurement["source"], "stereo_rgb")
        self.assertEqual(measurement["rim_obs_id"], "o1")
        self.assertAlmostEqual(measurement["visible_length_mm"], 30., delta=.3)
        self.assertAlmostEqual(measurement["visual_depth_mm"], 20., delta=.3)
        measurement["cap_center_mm"][2] = 0
        with unittest.mock.patch("tools.vision.cap_evidence.measure_feature", side_effect=AssertionError):
            data = v.query("check_alignment", dict(mode="verify"))
        self.assertAlmostEqual(data["visual_evidence"]["cap_center_mm"][2], 80., delta=.3)
        self.assertEqual(data["bottom_check"], {"samples": 2})
        self.assertEqual(v.session.host.datum, dict(rim_z_mm=54., measurement_id="r4"))
        v.session.controller.set_offset.assert_not_called()
        v.store.bump.assert_not_called()

    def test_unobserved_cap_never_uses_fk_or_previous_height(self):
        v = self.v
        first = v.visual_evidence(self.frame("o2", hidden=("wrist",)))
        self.assertEqual(first["views"], ["external"])
        self.assertAlmostEqual(first["visual_depth_mm"], 20., delta=.1)
        hidden = v.visual_evidence(self.frame("o3", hidden=("external", "wrist")))
        for key in ("cap_center_mm", "visible_length_mm", "visual_depth_mm"):
            self.assertIsNone(hidden[key])
        self.assertTrue(hidden["issues"])

    def test_cap_is_reported_independently_of_length_and_rim(self):
        v = self.v
        obs = self.frame("o4")
        obs.measurements["shape"] = dict(held=dict(cap_mm=[0., 0., 80.]))
        v.store.observations["o1"].objects["o1-p1"].pop("peg_length_mm")
        measured = v.visual_evidence(obs)
        self.assertEqual(measured["visible_length_mm"], 30.)
        self.assertIsNone(measured["visual_depth_mm"])
        self.assertIn("no_measured_peg_length", measured["issues"])
        v.active.clear()
        unbound = v.visual_evidence(obs)
        self.assertEqual(unbound["cap_center_mm"], [0., 0., 80.])
        self.assertIsNone(unbound["visible_length_mm"])
        self.assertIn("no_selected_visual_rim", unbound["issues"])

    def test_release_keeps_only_crop_prior_for_same_rim_and_calibration(self):
        v = self.v
        v.session.controller.holding = False
        v.after_gripper(None)
        self.assertIsNone(v.grasp)
        self.jaw[2, 3] += .1
        obs = self.frame("released", z=81., hidden=("wrist",))
        released = v.visual_evidence(obs)
        self.assertAlmostEqual(released["visual_depth_mm"], 19., delta=.1)
        v.active["hole"] = dict(v.active["hole"], result_id="other")
        self.assertIsNone(v.visual_evidence(obs)["visual_depth_mm"])
        v.active["hole"]["result_id"] = "r3"
        v.calibration = {"other": True}
        self.assertIn("stale_calibration", v.visual_evidence(obs)["issues"])

    def test_stale_exposure_is_not_shared(self):
        v = self.v
        v.shared_observation = self.frame("o2")
        self.assertIs(v._shared_or_capture(), v.store.latest)
        v.port.read = lambda: dict(time_s=2.)
        v.capture = Mock(return_value=None)
        v._shared_or_capture()
        v.capture.assert_called_once_with()
