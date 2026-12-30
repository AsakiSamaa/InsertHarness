"""Regression checks for peg01 geometry. No device, SDK login or motion."""

import json
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from src.calibration.calibration import load_calibration
from skills.decision_contact import _sample
from harness.session import peg_start_report
from tools.contact.wrench import active_tcp_wrench, tared_wrench


class PegFrames(unittest.TestCase):
    def setUp(self):
        self.port = SimpleNamespace(offset=None, reference=None, tare_info=None, region=SimpleNamespace(mouth=[0] * 3))
        self.state = dict(
            time_s=1.0,
            holding=False,
            limited=False,
            hand=dict(driver="dm_tac_g", dm_init=1, dm_grasp=1, ready=True, fault=None),
            tcp_pos_m=np.array([0.1, 0.2, 0.3]),
            tcp_quat_wxyz=np.array([1.0, 0, 0, 0]),
            wrench_world=np.array([2.0, 0, 0, 0, -0.36, 0]),
        )

    def test_empty_observation_does_not_require_grip_or_authorize_motion(self):
        p = self.port
        p.live = p.resumed_hold = False
        p.profile, p.wrench_packets, p.raw_updates, p.fault = "provisional", 3, 0, None
        p.tip, p.sensor = np.eye(4), np.eye(4)
        p.tip[2, 3], p.sensor[2, 3] = 0.22, 0.04
        r = peg_start_report(p, self.state, ["unverified"])
        self.assertTrue(r["empty_confirmed"])
        self.assertEqual(r["station_blockers"], ["unverified"])
        self.assertEqual(r["active_tcp"]["about"], "jaw_center")
        self.assertEqual(r["start_tcp_assessment"]["moment_limit_Nm"], 1.0)
        self.assertEqual(r["start_tcp_assessment"]["force_limit_N"], 2.0)
        self.assertTrue(r["start_tcp_assessment"]["within_limits"])
        self.assertIsNone(r["active_tcp"]["tared"])
        np.testing.assert_allclose(r["geometry_flange_mm"]["origin_to_jaw"], [0, 0, 180])
        self.assertTrue(r["feedback"]["latest_sample_ok"])
        p.fault = "invalid force telemetry"
        self.assertFalse(peg_start_report(p, self.state, [])["feedback"]["latest_sample_ok"])
        self.state["holding"] = True
        self.assertFalse(peg_start_report(p, self.state, [])["empty_confirmed"])

    def test_tip_world_and_hole_reports_agree_after_each_grasp(self):
        p, row = self.port, self.state
        row["holding"] = True
        p.reference = np.array([0.1, -0.2, 0.3, -0.01, 0.02, 0.03])
        rot = Rotation.from_euler("xy", [38.0, -16.0], degrees=True)
        row["tcp_quat_wxyz"] = rot.as_quat()[[3, 0, 1, 2]]
        for lever in ([3, 0, 50], [-2, 5, 37]):
            p.offset = np.array(lever)
            p.tare_info = dict(holding=True, hand_to_tip_mm=p.offset.copy())
            value = active_tcp_wrench(p, row, tared_wrench(p, row))
            self.assertEqual(value["about"], "peg_tip")
            arm = rot.apply(p.offset) / 1000
            np.testing.assert_allclose(value["position_m"], row["tcp_pos_m"] + arm)
            w = row["wrench_world"]
            np.testing.assert_allclose(value["moment_Nm"], w[3:] - np.cross(arm, w[:3]))
            _, pos, _, h = _sample(row, p)
            axes = np.array([1, -1, -1])
            np.testing.assert_allclose(pos, axes * value["position_m"] * 1000)
            np.testing.assert_allclose(h[:3], axes * value["tared"]["force_N"])
            np.testing.assert_allclose(h[3:], axes * value["tared"]["moment_Nm"] * 1000)
            p.offset[0] += 1
            self.assertIsNone(tared_wrench(p, row))
            with self.assertRaises(ValueError):
                _sample(row, p)

    def test_no_tip_for_lost_grasp_or_bad_orientation(self):
        self.port.offset = [0, 0, 10]
        self.assertIsNone(active_tcp_wrench(self.port, self.state, None))
        self.state.update(holding=True, tcp_quat_wxyz=[np.nan, 0, 0, 1])
        self.assertIsNone(active_tcp_wrench(self.port, self.state, None))

    def test_installed_peg_profile_and_one_sensor_to_jaw_shift(self):
        path = Path(__file__).resolve().parents[1] / "config/jaka.peg.local.json"
        if not path.is_file() or not (path.parent / json.loads(path.read_text())["station"]).is_file():
            self.skipTest("local peg01 configuration unavailable")
        cal = load_calibration(path)
        from src.control.controller import JakaController

        port = JakaController(cal, None, None, None, None, None, live=False)
        np.testing.assert_allclose(port.tip[:3, 3], [0, 0, 0.22])
        np.testing.assert_allclose(port.sensor[:3, 3], [0, 0, 0.04])
        port.chain = SimpleNamespace(flange_pose=lambda q: np.eye(4))
        model = port.wrench
        g = model.mass * (port.sensor[:3, :3].T @ model.gravity)
        external = np.r_[port.sensor[:3, :3].T @ [2.0, 0, 0], np.zeros(3)]
        raw = (model.bias + model.sign * (np.r_[g, np.cross(model.com, g)] + external)) / model.units
        force = dict(setup=port.fit["force_setup"], raw=raw.tolist(), working=True, error=0)
        jaw = port.compensated(SimpleNamespace(q=np.zeros(6), observation=dict(force=force)))
        np.testing.assert_allclose(jaw, self.state["wrench_world"], atol=1e-12)
        port.offset = [0, 0, 50]
        tip = active_tcp_wrench(port, dict(self.state, holding=True, wrench_world=jaw), None)
        np.testing.assert_allclose(tip["moment_Nm"], [0, -0.46, 0], atol=1e-12)
        self.assertEqual((port.write_calls, port.commands), (0, 0))
