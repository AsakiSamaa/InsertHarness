"""Reproduce an explicit unload through the public FINEST observation and plan interface."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from harness.runtime.episode import Settings
from simulation.session import SimEpisode, SimSession


class TestFinestRelief(unittest.TestCase):
    def test_measured_relief_and_public_receipt(self):
        plan = Path(__file__).resolve().parents[1] / "config/plans/finest_relief.json"
        scene = dict(engine="finest", kind="usb_a", seed=1, tilt=4., yaw=0., azimuth=0.)
        session = SimSession(scene, "离线减载回放", plan)
        with tempfile.TemporaryDirectory() as tmp, patch.object(Settings, "api_key", side_effect=AssertionError):
            episode = SimEpisode(session, Settings(), Path(tmp))
            episode.run()
            self.assertEqual(episode.errors + session.errors, [])
            self.assertEqual(episode.end, "finish")
            records = [json.loads(p.read_text()) for p in (episode.rec.dir / "results").glob("*.json")]
            actions = {r["public"]["skill"]: r for r in records}
            seek = actions["move_to_contact"]["public"]
            self.assertEqual(seek["data"]["result"], "contact")
            self.assertEqual(seek["data"]["unload"]["steps"], 0)
            release = actions["unload_contact"]
            data = release["public"]["data"]
            self.assertEqual(set(data), {"force_reduction_N", "force_after_N", "status"})
            self.assertEqual(data["status"], "completed")
            trace = release["details"]["result"]["unload"]
            before = np.linalg.norm(trace["before_wrench_N_Nm"][:3])
            after = np.linalg.norm(trace["residual_wrench_N_Nm"][:3])
            self.assertGreater(before, after)
            self.assertAlmostEqual(data["force_reduction_N"], before - after)
            self.assertAlmostEqual(data["force_after_N"], after)
            self.assertGreater(trace["path_mm"], 0.)
            self.assertLessEqual(trace["path_mm"], trace["limits"]["relief_stroke_mm"] + 1e-9)
