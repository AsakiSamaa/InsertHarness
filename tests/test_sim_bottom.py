"""Station contact skills on MuJoCo. Privileged geometry only places the fixture and scores the result."""
import unittest

import numpy as np

from simulation.contact import ContactHost
from simulation.controller import Controller
from simulation.port import SimulationPort


class TestBottomCheck(unittest.TestCase):
    def rig(self, tilt=0.0, visual_error=0.0):
        port = SimulationPort("jaka", tilt=tilt)
        self.addCleanup(port.close)
        c = self.c = Controller(port)
        h = ContactHost(c)
        self.hole = port.metrics()["hole_m"] * 1000
        h.mouth_mm = self.hole + [0, 0, visual_error]
        h.geometry["hole"] = dict(center_mm=h.mouth_mm.tolist(), radius_mm=6.0)
        return port, h

    def go(self, x, height):
        for axis in ([1, 1, 0], [0, 0, 1]):
            d = (self.hole + [x, 0, height] - self.c.tcp()[:3, 3] * 1000) * axis
            n = max(1, int(np.ceil(np.linalg.norm(d) / 0.15)))
            for _ in range(n):
                self.c.increment(d / n)

    def test_two_touches_use_active_datum_and_both_lateral_directions(self):
        port, h = self.rig(tilt=1.0, visual_error=1.2)
        self.go(13, 3)
        h.tare()
        touch = h._move_until_contact("-z", 1.0, 1.0, 8.0, datum=True)
        self.assertAlmostEqual(touch["datum"]["rim_z_mm"], self.hole[2], delta=0.15)
        self.assertIsNone(h.datum_height_mm())
        # This low-level host fixture explicitly installs the touch, outside run_plan.
        h.datum = touch["datum"]
        self.go(13, 3)
        self.go(0, 3)
        result = h._guarded_insert(2.0, search_pattern="spiral", z_target=22.0, align_deg=1.5)
        self.assertIn(result["force_trace_summary"]["reason"], ("seated", "bottom_candidate"))
        pose = self.c.tcp()
        jaw_y = pose[:3, 1].copy()
        jaw_y[2] = 0.
        jaw_y /= np.linalg.norm(jaw_y)
        loaded = self.c.read()["wrench_world"][2] - self.c.reference[2]
        check = h._verify_bottom(expected_depth_mm=22.0)
        report = check["bottom"]
        self.assertNotIn("verdict", report)
        self.assertEqual(report["execution_status"], "completed")
        self.assertEqual(report["datum"], "contact")
        self.assertAlmostEqual(report["first_contact_depth_mm"], 22, delta=.2)
        self.assertEqual(len(report["presses"]), 2)
        first = report["presses"][0]
        self.assertGreaterEqual(loaded, report["force_limit_N"])
        self.assertEqual(first["stop"], "already_loaded")
        self.assertEqual(first["commanded_mm"], 0.)
        self.assertAlmostEqual(first["resistance_N"], loaded)
        self.assertAlmostEqual(report["first_contact_depth_mm"], report["rim_z_mm"] - pose[2, 3] * 1000)
        self.assertEqual(len(report["releases"]), 2)
        self.assertEqual([r["direction"] for r in report["shifts"]], ["+jaw_y", "-jaw_y"])
        for i, (axis, shift) in enumerate(zip((jaw_y, -jaw_y), report["shifts"])):
            self.assertLessEqual(shift["commanded_mm"], .100001)
            np.testing.assert_allclose(shift["direction_base"], axis, atol=1e-12)
            force = check["shifts"][i]["wrench_N_Nm"][:3]
            self.assertAlmostEqual(shift["resistance_N"], -axis @ force)
            if shift["commanded_mm"]:
                np.testing.assert_allclose(shift["return_motion"]["direction_base"], -axis, atol=1e-12)
        if report["presses"][1]["recontacted"]:
            self.assertAlmostEqual(report["depth_difference_mm"],
                                   report["second_contact_depth_mm"] - report["first_contact_depth_mm"])
        else:
            self.assertIsNone(report["second_contact_depth_mm"])
            self.assertIsNone(report["depth_difference_mm"])
        self.assertGreater(port.metrics()["depth_mm"], 21.95)
        self.assertIsNone(self.c.fault)

    def test_tilt_relief_reaches_the_floor_where_a_stiff_feed_wedges(self):
        depth = {}
        for align in (0.0, 1.5):
            port, h = self.rig(tilt=1.0)
            self.go(0, 1)
            h.tare()
            h._guarded_insert(2.0, search_pattern="spiral", travel_limit_mm=24.0, align_deg=align)
            check = h._verify_bottom()
            depth[align] = port.metrics()["depth_mm"]
            self.assertNotIn("verdict", check["bottom"])
            self.assertEqual(check["unload"]["trigger"], "none")
            self.assertIsNone(self.c.fault)  # A wedge is recoverable.
        self.assertLess(depth[0.0], 15)
        self.assertGreater(depth[1.5], 21.95)

    def test_resting_on_the_rim_is_not_a_floor(self):
        _, h = self.rig()
        self.go(3, 1)
        h.tare()
        h._guarded_insert(2.0, search_pattern="straight", travel_limit_mm=10.0)
        report = h._verify_bottom()["bottom"]
        self.assertNotIn("verdict", report)
        self.assertLess(abs(report["first_contact_depth_mm"]), .3)


if __name__ == "__main__":
    unittest.main()
