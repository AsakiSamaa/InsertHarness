"""One archived empty-hand trace plus synthetic traces for force transitions."""

import json
import unittest

from offline.replay_v7_contact import ARCHIVE, replay


def sample(t, z=0.0, x=0.0, m=0.0):
    return {"time_s": t, "world": [x, 0, z, m, 0, 0]}


ZERO = [sample(i / 4) for i in range(5)]


class TestArchivedWrench(unittest.TestCase):
    def test_empty_hand(self):
        rows = [json.loads(line) for line in ARCHIVE.read_text().splitlines()]
        self.assertEqual(len(rows), 60)
        for phase in ("seek", "feed", "spiral"):
            report = replay(rows, phase)
            self.assertEqual(report["status"], "inconclusive")
            self.assertEqual(report["contact_samples"], 0)
            self.assertGreaterEqual(report["tare_span_s"], 1.0)
            self.assertEqual(report["evidence_samples"], 60 - report["tare_samples"])


class TestSyntheticWrench(unittest.TestCase):
    def test_tare_needs_one_second_and_five_distinct_packets(self):
        self.assertEqual(replay([sample(i / 10) for i in range(9)], "feed")["reason"], "insufficient_tare")
        sparse = [sample(i, x=i) for i in (0, 0, 1, 2, 3)]
        self.assertEqual(replay(sparse, "feed")["reason"], "insufficient_tare")
        report = replay(sparse + [sample(4, x=4), sample(600, z=1)], "feed")
        self.assertEqual(report["tare_samples"], 5)
        self.assertEqual(report["tare_world"][0], 2.0)
        self.assertEqual(report["evidence_samples"], 1)

    def test_seek_at_20_and_125_hz(self):
        for hz in (20, 125):
            baseline = [sample(t / hz) for t in range(hz + 1)]
            hits = [sample(1 + t / hz, z=1.1) for t in range(1, 6)]
            four = replay(baseline + hits[:4] + [hits[3]], "seek")
            self.assertEqual(four["status"], "inconclusive")
            self.assertEqual(four["last_cap_mm_s"], 0)
            five = replay(baseline + hits, "seek")
            self.assertEqual(five["status"], "contact_confirmed")
            self.assertAlmostEqual(five["confirmation_span_s"], 4 / hz)
            self.assertFalse(five["automatic_unload"])

    def test_hold_on_first_hit_without_duration_or_geometry_requirements(self):
        trace = ZERO + [sample(1200, x=-0.99)]
        self.assertEqual(replay(trace, "seek", (3, 0, 0))["last_cap_mm_s"], 4)
        trace += [sample(1201, x=-1), sample(1202, x=0)]
        self.assertEqual(replay(trace, "seek", (1, 0, 0))["last_cap_mm_s"], 0)
        trace += [sample(1202 + i / 1000, x=-1) for i in range(1, 5)]
        self.assertEqual(replay(trace, "seek", (1, 0, 0))["status"], "contact_confirmed")

    def test_feed_statistics_and_spiral(self):
        self.assertEqual(replay(ZERO + [sample(2)], "feed")["last_cap_mm_s"], 2)
        trace = ZERO + [sample(2, z=2, x=4, m=0.8), sample(150, z=2)]
        feed = replay(trace, "feed")
        self.assertEqual(feed["last_cap_mm_s"], 1)
        self.assertEqual(feed["peak_lateral_term_mm_s"], 1)
        self.assertEqual(feed["contact_samples"], 2)
        spiral = replay(trace, "spiral")
        self.assertEqual(spiral["contact_samples"], 2)
        self.assertEqual(spiral["loaded_samples"], 2)
        self.assertEqual(spiral["status"], "inconclusive")

    def test_consistent_thresholds_at_jaw(self):
        for phase, cap in (("seek", 50.), ("feed", 10.), ("spiral", 50.)):
            self.assertEqual(replay(ZERO + [sample(2, x=200)], phase)["status"], "force_limit")
            self.assertEqual(replay(ZERO + [sample(2, m=-8)], phase)["status"], "moment_limit")
            self.assertEqual(replay(ZERO + [sample(2, z=cap)], phase)["status"], "phase_limit")
            negative = [sample(t, x=-cap / 2) for t in range(5)]
            self.assertEqual(replay(negative + [sample(6, x=cap / 2)], phase)["limit_source"], "delta")
            self.assertEqual(replay(ZERO + [sample(2, x=cap - .1)], phase)["status"], "inconclusive")

    def test_corrupt_archive(self):
        for row in (sample(-1), sample(2, m=float("nan")), dict(time_s=2, world=[0])):
            with self.assertRaises(ValueError):
                replay(ZERO + [row], "seek")
