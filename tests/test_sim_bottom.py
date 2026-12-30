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

    def test_touched_rim_and_known_depth_confirm_the_seat(self):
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
        check = h._verify_bottom(expected_depth_mm=22.0)
        self.assertEqual(check["bottom"]["verdict"], "seated_confirmed")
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
            self.assertEqual(check["bottom"]["verdict"], "floor_like" if align else "jam")
            self.assertEqual(check["unload"]["status"], "preload_removed")
            self.assertIsNone(self.c.fault)  # A wedge is recoverable.
        self.assertLess(depth[0.0], 15)
        self.assertGreater(depth[1.5], 21.95)

    def test_resting_on_the_rim_is_not_a_floor(self):
        _, h = self.rig()
        self.go(3, 1)
        h.tare()
        h._guarded_insert(2.0, search_pattern="straight", travel_limit_mm=10.0)
        self.assertEqual(h._verify_bottom()["bottom"]["verdict"], "not_inserted")


if __name__ == "__main__":
    unittest.main()
