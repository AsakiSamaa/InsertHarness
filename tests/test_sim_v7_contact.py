"""Synthetic MuJoCo checks. Every fixture is reset independently."""

import unittest

from offline.sim_v7_contact import trial


class TestContactSimulation(unittest.TestCase):
    def test_seek_confirms_only_after_five_ticks(self):
        aligned = trial("seek", 0, 7)
        self.assertEqual(aligned["status"], "contact_confirmed")
        self.assertEqual(aligned["contact_samples"], 5)
        self.assertTrue(aligned["end_bottom_contact"])
        self.assertGreater(aligned["peak_substep_force_N"], aligned["peak_sample_force_N"])
        offset = trial("seek", 0.8, 1)
        self.assertEqual(offset["status"], "contact_confirmed")
        self.assertEqual(offset["contact_samples"], 5)
        self.assertLess(offset["peak_sample_force_N"], offset["force_ceiling_N"])
        self.assertFalse(offset["below_phase_ceiling"])
        self.assertIsNone(offset["setpoint_N"])
        self.assertFalse(offset["end_bottom_contact"])
        self.assertGreaterEqual(offset["peak_substep_compression_N"], offset["same_tick_compression_N"])
        self.assertGreaterEqual(offset["peak_sample_compression_N"], offset["same_tick_compression_N"])

    def test_feed_distinguishes_entrance_from_insertion(self):
        aligned, offset = [trial("feed", x, 2) for x in (0, 0.8)]
        self.assertGreater(aligned["end_depth_mm"], 1)
        self.assertLess(offset["end_depth_mm"], 0.1)
        self.assertAlmostEqual(offset["end_compression_N"], 2., delta=.1)
        self.assertEqual(offset["force_ceiling_N"], 10.)
        self.assertFalse(offset["below_phase_ceiling"])
        self.assertFalse(offset["native_success"])

    def test_spiral_only_advances_under_contact(self):
        aligned, offset = [trial("spiral", x, 3) for x in (0, 0.8)]
        self.assertEqual(aligned["scan_target_radius_mm"], 0)
        self.assertGreater(offset["scan_target_radius_mm"], 0)
        self.assertEqual(offset["status"], "observation_end")
