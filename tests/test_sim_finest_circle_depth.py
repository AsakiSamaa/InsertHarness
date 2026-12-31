"""Offline checks of the deep-bore travel policy using an ideal axial slide."""
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np

from harness.decisions import Objective
from harness.kernel.host import CallFailed
from simulation.contact import ContactHost
from simulation.controller import Controller
from skills.tcp import Contact
from src.control.primitives import ContactPrimitives, MotionStop
from src.planning.workpiece import Workpiece


PART = Workpiece.load(Path(__file__).resolve().parents[1] / "config/parts/finest_circle.json")


class Slide:
    """Pinch centre 60 mm above the tip, rising resistance at 37.5 mm."""

    period_s = .01

    def __init__(self, engine, kind):
        self.engine, self.kind = engine, kind
        self.pose = np.diag([1., -1., -1., 1.])
        self.pose[:3, 3] = [0., 0., .826]
        self.t = 0.
        self.load = 2.

    def tcp(self):
        return self.pose.copy()

    def read(self):
        xyz = self.pose[:3, 3].copy()
        force = 0. if xyz[2] > .7825 else self.load
        return dict(time_s=self.t, tcp_pos_m=xyz, target_m=xyz.copy(), limited=False,
                    tcp_quat_wxyz=np.array([0., 1., 0., 0.]), target_rotation=self.pose[:3, :3].copy(),
                    wrench_world=np.array([0., 0., force, 0., 0., 0.]))

    def increment(self, dx, dr, **kwargs):
        self.t += self.period_s
        self.pose[:3, 3] += np.asarray(dx) / 1000.
        return self.read()


def rig(engine="jaka-finest", kind="circle"):
    port = Controller(Slide(engine, kind))
    port.holding = True
    port.set_offset([0., 0., 60.])
    host = ContactHost(port)
    host.workpiece = PART
    host.mouth_mm = np.array([0., 0., 760.])
    host.tare(.25)
    return host


def proposal(host, **args):
    return Objective(SimpleNamespace(host=host, execution_mode="agent"), "attempt_insertion", args).proposal()


class DeepCircle(unittest.TestCase):
    def test_explicit_resume_target_is_distinct_from_nominal_and_physical_limit(self):
        h = rig()
        h._guarded_insert(search_pattern="straight", z_target=37.5)
        h._resuming = True
        request = Objective(SimpleNamespace(host=h, execution_mode="agent"), "act_on_contact",
                            dict(state="entered", target_depth_mm=37.8)).proposal()
        self.assertEqual(request.pop("method"), "guarded_insert")
        self.assertEqual(request["z_target"], 37.8)
        result = h._guarded_insert(**request)
        self.assertTrue(result["force_trace_summary"]["resumed"])
        h.log.record(h, "act_on_contact", result)
        receipt = h.log.brief()
        self.assertEqual(receipt["controller"]["target_depth_mm"], 37.8)
        self.assertNotIn("success", receipt["controller"])
        self.assertEqual(h.workpiece.hole_depth_mm, 37.5)
        self.assertLessEqual(h.contact_limits(), 40.)
        before = h.port.step
        with self.assertRaisesRegex(CallFailed, "depth exceeds measured clearance or travel limit"):
            h._guarded_insert(search_pattern="straight", z_target=40.1)
        self.assertEqual(h.port.step, before)

    def test_first_feed_from_above_mouth_and_room_for_bottom_check(self):
        h = rig()
        args = proposal(h)
        self.assertEqual(args.pop("method"), "guarded_insert")
        self.assertEqual(args["z_target"], 37.5)
        self.assertEqual(proposal(h, target_depth_mm=5.)["z_target"], 5.)
        result = h._guarded_insert(**args)
        self.assertEqual(result["force_trace_summary"]["reason"], "seated")
        self.assertAlmostEqual(result["inserted_depth"], 37.5, delta=.02)
        self.assertGreaterEqual(h.contact_limits() - result["inserted_depth"], 2.)
        self.assertEqual(h.check_probe(max_dist=1.), 1.)
        self.assertIsNone(h.port.fault)

    def test_seek_includes_approach_but_rejects_unbounded_or_lateral_strokes(self):
        h = rig()
        with self.assertRaises(ValueError):
            h.check_probe(max_dist=46.1)
        with self.assertRaises(ValueError):
            h.check_probe(max_dist=43.5, axis="+x")
        with self.assertRaises(ValueError):
            h.insertion_plan(z_target=40.1)
        seek = h._move_until_contact(max_dist=44., speed=2., force_limit=1.)
        self.assertTrue(seek["contacted"])
        self.assertAlmostEqual(seek["contact_pose"]["tcp_pos_m"][2] * 1000, 722.5, delta=.03)
        with self.assertRaises(ValueError):
            h.check_probe(max_dist=3.)

    def test_distinct_unknown_depth_bound_is_not_success(self):
        h = rig()
        result = h._guarded_insert(search_pattern="straight", travel_limit_mm=32.)
        self.assertEqual(result["force_trace_summary"]["reason"], "travel_limit")
        self.assertAlmostEqual(result["inserted_depth"], 32., delta=.01)
        self.assertFalse(result["success"])

    def test_other_engines_and_parts_keep_their_limits(self):
        self.assertIs(Contact.primitive_type, ContactPrimitives)
        self.assertEqual(ContactPrimitives.max_depth_mm, 25.)
        for engine, kind in (("jaka", "circle"), ("jaka-pick", "circle"), ("finest", "circle"),
                             ("jaka-finest", "usb_a")):
            with self.subTest(engine=engine, kind=kind):
                h = rig(engine, kind)
                self.assertEqual(proposal(h)["travel_limit_mm"], 25.)
                self.assertEqual(h.contact_limits(), 25.)
                with self.assertRaises(ValueError):
                    h.insertion_plan(z_target=37.5)
                with self.assertRaises(ValueError):
                    h.check_probe(max_dist=26.)

    def test_local_and_hard_force_protection_remain_active(self):
        h = rig()
        h.port.device.pose[2, 3] = .7825
        h.workpiece = replace(PART, contact_limits={"force_N": 3.})
        h.port.device.load = 3.5
        before = h.port.step
        result = h._move_until_contact(max_dist=1., speed=1., force_limit=1.)
        self.assertEqual(result["abort"]["reason"], "force_limit")
        self.assertEqual(h.port.step, before)
        self.assertIsNone(h.port.fault)
        h.port.device.load = h.port.m["contact_stop_N"] + 1.
        with self.assertRaises(MotionStop):
            h._move_until_contact(max_dist=1., speed=1., force_limit=1.)
        self.assertTrue(h.port.fault)
        self.assertEqual(h.port.step, before)


if __name__ == "__main__":
    unittest.main()
