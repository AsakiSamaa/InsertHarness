"""Preloaded rotation windows. Pure numerical fixtures and a passive controller."""

import unittest

import numpy as np
import test_jaka_decisions as fixtures
from scipy.spatial.transform import Rotation

from skills.decision_contact import _end
from tools.contact.rotation_window import RotationLeg, rotation_window


class RotationTests(unittest.TestCase):
    def setUp(self):
        self.base = fixtures.ContactDecisions()
        self.base.setUp()
        self.base.p.dt = .05  # Expected sample counts below belong to the 20 Hz profile.
        self.base.s.slow_rcm_sampling = True

    def test_matched_pair_and_one_way_correction(self):
        p = self.base.p
        tare = p.reference.copy()
        result, state = self.base.cycle("probe_contact", axis="ry_mrad")
        self.assertEqual(result["reason"], "returned")
        window = state["rotation_response"]
        self.assertEqual(window, self.base.log.query("get_contact_response")["rotation_response"])
        self.assertEqual(window["axis"], "ry_mrad")
        self.assertEqual([s["command_mrad"] for s in window["legs"]], [1, -1])
        for summary, trace, old in zip(
            window["legs"], self.base.log.rotation_trace["legs"], state["probe_history"], strict=True
        ):
            self.assertEqual(summary["turn_samples"], 6)
            self.assertAlmostEqual(summary["turn_duration_ms"], 300.0)
            self.assertTrue(summary["stable_start"])
            self.assertTrue(summary["return_end"]["stable"])
            self.assertEqual(summary["outbound_end"]["delta_wrench_H_N_Nmm"], old["response"]["delta_wrench_H_N_Nmm"])
            points = np.asarray(summary["turn_points"])
            np.testing.assert_allclose(points[:, 1], summary["command_mrad"] * np.arange(1, 7) / 6, atol=1e-7)
            np.testing.assert_allclose(points[:, 2], 0, atol=1e-7)
            self.assertEqual({row["phase"] for row in trace["records"]}, {"turn", "hold", "return", "return_hold"})
            self.assertEqual(len(trace["records"]), 32)
            self.assertEqual(len(summary["first_hold_points"]), 2)
        _, adjusted = self.base.cycle("apply_correction", direction="-ry")
        (leg,) = adjusted["rotation_response"]["legs"]
        self.assertEqual(leg["command_mrad"], -2)
        self.assertIsNone(leg["return_end"])
        self.assertEqual(set(x["phase"] for x in self.base.log.rotation_trace["legs"][0]["records"]), {"turn", "hold"})
        np.testing.assert_array_equal(tare, p.reference)

    def test_single_tick_is_not_interpolated_or_reused(self):
        self.base.s.slow_rcm_sampling = False
        _, ev = self.base.cycle("probe_contact", axis="ry_mrad")
        for leg in ev["rotation_response"]["legs"]:
            self.assertEqual(len(leg["turn_points"]), 1)
            self.assertEqual(leg["turn_samples"], 1)
        self.base.p.floor = 8.0
        result, refused = self.base.cycle("probe_contact", axis="ry_mrad")
        self.assertFalse(result["executed"])
        self.assertNotIn("rotation_response", refused)
        self.assertIsNone(self.base.log.rotation_trace)

    def test_rejected_matrix_still_reports_return_drift(self):
        p = self.base.p
        read = p.read
        moved = False

        def drift():
            nonlocal moved
            s = read()
            if abs(s["tcp_quat_wxyz"][3]) > 1e-5:
                moved = True
            elif moved and s["wrench_world"][2] - p.reference[2] > 0.5:
                s["wrench_world"][4] += 0.015
            return s

        p.read = drift
        result, ev = self.base.cycle("probe_contact", axis="ry_mrad")
        self.assertEqual(result["reason"], "return_drift_exceeded")
        self.assertIsNone(ev["local_response"]["J"])
        (leg,) = ev["rotation_response"]["legs"]
        self.assertEqual(leg["turn_samples"], 6)
        self.assertAlmostEqual(abs(leg["return_end"]["delta_wrench_H_N_Nmm"][4]), 15.0)

    def test_oscillation_and_static_offset(self):
        def calculate(bias):
            samples = []
            for i in range(23):
                angle = [0.0003, 0.0006, 0.001][min(max(i - 10, 0), 2)] if i >= 10 else 0
                dw = {10: 1.0, 11: -8.0, 12: 2.0}.get(i, 0)
                w = np.array([0.0, 0.0, -2.0, 0.0, 10 + dw, 0.0]) + bias
                samples.append((i * 0.05, np.zeros(3), Rotation.from_rotvec([0, angle, 0]), w))
            return rotation_window(samples, "ry_mrad", RotationLeg(1.0, 10, 13, 23), _end, 10)[0]

        plain = calculate(0.0)
        shifted = calculate(np.array([0, 0, 0, 0, -25, 0]))
        self.assertAlmostEqual(plain["mean_turn_bending_change_Nmm"], -5 / 3, places=7)
        self.assertEqual(plain["outbound_end"]["bending_change_Nmm"], 0.0)
        # A fixed offset cancels for signed component differences. A change
        # of a vector norm still depends on the absolute preload direction.
        np.testing.assert_allclose(np.array(plain["turn_points"])[:, 3:9], np.array(shifted["turn_points"])[:, 3:9])
        self.assertGreater(shifted["mean_turn_bending_change_Nmm"], 0.0)
