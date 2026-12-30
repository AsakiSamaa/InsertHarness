"""Exercise the shared station contact stack in MuJoCo without scoring feedback."""

import unittest
from unittest.mock import patch

import numpy as np

from simulation.contact import ContactHost
from simulation.controller import Controller
from simulation.port import SimulationPort
from skills.decision_contact import ContactCycle, ContactLog
from skills.tcp import Contact
from src.control.adaptive import HeldPoint
from src.control.primitives import MotionStop


class TestSimContact(unittest.TestCase):
    def test_free_motion_expires_stationary_tare_before_first_command(self):
        with SimulationPort("jaka", tilt=0, seed=1) as device:
            port = Controller(device)
            host = ContactHost(port)
            host.tare(.25)
            goal = port.tcp()
            goal[2, 3] -= .001
            self.assertTrue(port.follow([goal]).trajectory_completed)
            self.assertIsNone(port.reference)
            self.assertIsNone(port.tare_info)
            with self.assertRaisesRegex(ValueError, "tare"):
                host.contact_limits()
            host.tare(.25)
            self.assertIsNotNone(port.reference)

            def fail_first(*args):
                self.assertIsNone(port.reference)
                self.assertIsNone(port.tare_info)
                raise MotionStop("test stop")

            with patch.object(port, "increment", side_effect=fail_first):
                with self.assertRaisesRegex(MotionStop, "test stop"):
                    port.follow([goal], action="rotate")

    def test_jaka_seek_probe_and_signed_correction(self):
        with SimulationPort("jaka", tilt=0, seed=1) as device:
            port = Controller(device)
            host = ContactHost(port)
            self.assertIsInstance(host.log, ContactLog)
            self.assertIs(ContactHost.contact_action, Contact.contact_action)
            self.assertIs(ContactHost._move_until_contact, Contact._move_until_contact)
            # Fixed test displacement only. Do not look up the randomized aperture.
            approach = port.tcp()
            approach[2, 3] -= .0295
            port.follow([approach])
            window = host.tare()
            self.assertAlmostEqual(window["span_s"], port.m["tare_duration_s"])
            self.assertEqual(window["samples"], port.tare_info["samples"])
            host.mouth_mm = port.tcp()[:3, 3] * 1000 - [0, 0, .5]
            seek = host._move_until_contact(max_dist=1., speed=.2, force_limit=1.)
            self.assertTrue(seek["contacted"])
            self.assertEqual(seek["unloaded_mm"], 0)
            self.assertEqual(host.contact_samples[-1]["time_s"], port.read()["time_s"])
            state = host.log.record(host, "move_to_contact", seek)
            self.assertIsNone(state["fraction_of_visible_reach"])
            self.assertLess(state["current_contact"]["axial_force_N"], 0)
            for name, args in (("probe_contact", {"axis": "ry_mrad"}),
                               ("apply_correction", {"direction": "+ry"})):
                cycle = ContactCycle(name, args)
                cycle.check(host, name, args)
                result = cycle.execute(host)
                self.assertTrue(result["executed"])
                state = host.log.record(host, name, result, cycle)
                self.assertEqual(state["motion_evidence"]["skill"], name)
                if name == "probe_contact":
                    pair = host.log.brief()["probe"]
                    self.assertTrue(pair["paired"])
                    plus, minus = pair["legs"]
                    self.assertGreater(plus["actual"], 0)
                    self.assertLess(minus["actual"], 0)
            self.assertEqual(host.log.revision, 3)

    def test_explicit_unload_reduces_measured_force_with_a_small_target_gap(self):
        with SimulationPort("jaka", tilt=0, seed=1) as device:
            port = Controller(device)
            host = ContactHost(port)
            approach = port.tcp()
            approach[2, 3] -= .0295
            port.follow([approach])
            host.tare()
            reference = port.reference.copy()
            host.mouth_mm = port.tcp()[:3, 3] * 1000 - [0, 0, .5]
            seek = host._move_until_contact(max_dist=1., speed=.2, force_limit=1.)
            self.assertTrue(seek["contacted"])
            before = port.read()
            gap_mm = 1000 * np.linalg.norm(before["target_m"] - before["tcp_pos_m"])
            force = (before["wrench_world"] - reference)[:3]
            self.assertLess(gap_mm, .05)
            self.assertGreaterEqual(force[2], 1.)

            # Observe the actual MuJoCo increments and independently check both force readings.
            with patch.object(device, "increment", wraps=device.increment) as increment:
                report = host._unload_contact()["unload"]
            after = port.read()
            remaining = np.linalg.norm((after["wrench_world"] - reference)[:3])
            self.assertEqual(report["status"], "completed", report)
            self.assertGreater(after["time_s"], before["time_s"])
            self.assertLess(remaining, .5 * np.linalg.norm(force))
            self.assertAlmostEqual(report["force_after_N"], remaining)
            self.assertAlmostEqual(report["force_reduction_N"], np.linalg.norm(force) - remaining)
            moves = np.array([call.args[0] for call in increment.call_args_list])
            self.assertGreater(len(moves), 0)
            self.assertGreater(moves[0] @ force, 0.)
            # Here cancelling the lateral target gap would push against the reaction.
            self.assertGreaterEqual(moves[0, :2] @ force[:2], -1e-12)
            self.assertTrue(np.all(moves[:, 2] >= -1e-12))
            lengths = np.linalg.norm(moves, axis=1)
            self.assertLessEqual(lengths.max(), .4 * port.dt + 1e-12)
            self.assertLessEqual(lengths.sum(), .1 + 1e-12)
            np.testing.assert_array_equal(port.reference, reference)
            self.assertTrue(after["holding"])
            self.assertIsNone(port.fault)

    def test_finest_guarded_feed_uses_active_point_and_jaw_history(self):
        with SimulationPort("finest", seed=1) as device:
            port = Controller(device)
            # A synthetic hand estimate independent of the part and scorer.
            port.set_offset([1., 0., 34.])
            host = ContactHost(port)
            self.assertIs(ContactHost._guarded_insert, Contact._guarded_insert)
            approach = port.tcp()
            approach[2, 3] -= .004
            port.follow([approach])
            host.tare(.25)
            tip = port.tcp()[:3, 3] * 1000
            with patch("skills.tcp.HeldPoint", wraps=HeldPoint) as held:
                result = host._guarded_insert(search_pattern="straight", travel_limit_mm=3., timeout_s=1.)
                held.assert_called_once()
            np.testing.assert_allclose(port.region.mouth, tip)
            np.testing.assert_allclose(result["tip_after_mm"], port.tcp()[:3, 3] * 1000)
            np.testing.assert_allclose(host.contact_samples[-1]["tcp_pos_m"], port.pose[:3, 3])
            state = host.log.record(host, "attempt_insertion", result)
            self.assertEqual(state["motion_evidence"]["axial_trace"]["reason"], "timeout")
            self.assertFalse(result["success"])
            self.assertGreater(state["motion_evidence"]["measured_dz_mm"], 0)
            port.set_offset([0., 0., 32.])
            with self.assertRaisesRegex(ValueError, "tare"):
                host.contact_limits()


if __name__ == "__main__":
    unittest.main()
