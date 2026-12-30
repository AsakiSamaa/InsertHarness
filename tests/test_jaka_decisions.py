"""Decision-only station tests. No SDK session, live hardware or provider requests."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np
from scipy.spatial.transform import Rotation
from test_jaka import CONFIG, JakaHost, VirtualContact, cameras, passive

from harness import session
from skills.decision_contact import ContactLog
from harness.decisions import DecisionEpisode, DecisionSession, Objective
from harness.runtime.conversation import Conversation
from harness.runtime.episode import Settings


def call(name, **params):
    args = dict(evidence="依据当前测量", intent="离线测试", **params)
    return dict(id="test", function=dict(name=name, arguments=json.dumps(args)))


class Decisions(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.s = DecisionSession(CONFIG, "仅测试", allow_motion=True, task_skill="peg_in_hole", resume=False)
        self.ep = DecisionEpisode(self.s, Settings(api="openai"), self.folder)
        self.ep._console = Mock()
        self.addCleanup(self.ep.rec.close)
        self.ep.stop.thread = Mock()
        self.ep.stop.thread.is_alive.return_value = True
        self.ep.stop.choose_action = Mock(return_value="s")
        self.ep.conv = Conversation("offline")
        self.ep.tools = self.s.tools()
        self.s.rec = self.ep.rec
        self.s.contact_log = ContactLog()
        self.p = self.s.controller = passive()
        self.p.require_motion = Mock()
        self.p.follow = Mock()
        self.p.grip = Mock()
        self.s.cameras = cameras(self.p)
        self.s.host = JakaHost(self.p, self.s.cameras, "fixture", "", self.ep._attach)
        self.addCleanup(self.s.host.scene.close)

    def submit(self, name, **args):
        self.ep.turns += 1
        self.ep.rec.event(dict(kind="reply", calls=[name], turn=self.ep.turns))
        return self.ep._answer(call(name, **args))


class VirtualPeg(VirtualContact):
    """Rigid held point, contact plane and linear lateral/rotational response."""

    def __init__(self):
        super().__init__(floor=0.0)
        self.m.update(max_tilt_deg=1.0, max_radius_mm=1.0, rotation_speed_deg_s=1.5)
        self.require_motion = Mock()
        self.under_load = []
        self.lateral_reference_mm = 0.0
        self.region = None
        self.keep_held = self.fault = self.stopped = False
        self.profile, self.wrench_packets, self.raw_updates = "verified", 2, 0
        self.m["wrench_validation"] = dict(passed=True)
        self.pose[2, 3] = 0.1401

    def read(self):
        s = super().read()
        r = Rotation.from_matrix(self.pose[:3, :3])
        s.update(holding=True, tcp_quat_wxyz=r.as_quat()[[3, 0, 1, 2]])
        s["wrench_world"] += self.reference
        if s["wrench_world"][2] - self.reference[2] > 0.5:
            tip = self.tcp()[:3, 3].copy()
            self.under_load.append(tip)
            fx = -40.0 * (tip[0] * 1000 - self.lateral_reference_mm)
            s["wrench_world"][0] += fx
            ry = (r * Rotation.from_euler("x", 180, degrees=True).inv()).as_rotvec()[1]
            s["wrench_world"][4] += -4.0 * ry - 0.04 * fx
        return s

    def increment(self, dx, dr=(0.0, 0.0, 0.0), gap_mm=None):
        self.pose[:3, :3] = Rotation.from_rotvec(dr, degrees=True).as_matrix() @ self.pose[:3, :3]
        return super().increment(dx, dr, gap_mm)


class ContactDecisions(unittest.TestCase):
    def setUp(self):
        self.host = h = object.__new__(JakaHost)
        h.tolerance = 1.0
        h.geometry = {"hole": dict(center_mm=[0, 400, 100], radius_mm=6.0), "peg": dict(support_z_mm=0.0)}
        for data in h.geometry.values():
            data.update(accepted=True, views={"wrist": {}, "external": {}})
        h.geometry["peg"]["center_mm"] = [0, 350, 50]
        self.p = h.port = VirtualPeg()
        self.p.reference[:] = [0.4, -0.2, 0.6, 0.0, 0.0, 0.0]
        h.sync = self.p.read
        h.record_contact = h.holding = True
        self.log = ContactLog()
        self.s = Mock(
            task_skill="peg_in_hole",
            contact_log=self.log,
            host=h,
            tip_report=dict(views={"wrist": {}, "external": {}}, difference_mm=0.1, hand_to_tip_mm=self.p.offset),
        )
        self.touch = h._move_until_contact(force_limit=1.0, max_dist=1.0)
        self.ev = self.log.record(h, "recover_contact", self.touch)

    def test_seek_retains_the_measured_contact_pose_and_reference(self):
        self.assertTrue(self.touch["contacted"])
        self.assertEqual(self.touch["unload"]["status"], "position")
        self.assertEqual(self.touch["unload"]["steps"], 0)
        self.assertEqual(self.touch["unloaded_mm"], 0.)
        np.testing.assert_allclose(self.touch["tip_after_mm"], self.touch["contact_pose"]["tcp_pos_m"] * 1000)
        np.testing.assert_array_equal(self.p.reference, [.4, -.2, .6, 0., 0., 0.])

    def cycle(self, name, **args):
        obj = Objective(self.s, name, args)
        action = obj.proposal()
        c = obj.cycle
        op, params = c.parse("peg_in_hole", action)
        obj.validate(self.host, op, params)
        result = c.execute(self.host)
        ev = self.log.record(self.host, name, result, c)
        return result, ev
