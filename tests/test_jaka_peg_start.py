"""Offline calibration and empty-gripper readiness."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from src.calibration.calibration import load_calibration
from src.safety.peg_readiness import check_start_wrench, peg_model_loaded, prepare_peg, start_wrench_report
from harness.session import check_empty_peg_start, peg_start_blockers


class FreshPegStart(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def installed(self):
        path = Path(__file__).resolve().parents[1] / "config/jaka.peg.local.json"
        if not path.is_file() or not (path.parent / json.loads(path.read_text())["station"]).is_file():
            self.skipTest("local peg01 configuration unavailable")
        cal = load_calibration(path)
        from src.control.controller import JakaController

        self.assertTrue(prepare_peg(cal, self.root)["holdout_passed"])
        port = JakaController(cal, None, None, None, None, self.root, live=False)
        return cal, port

    def test_original_static_flags_do_not_decide_jaka_readiness(self):
        cal, port = self.installed()
        m = port.m
        source = m["peg_static"]["original"]
        self.assertFalse(source["active_feedback_ready"])
        self.assertFalse(source["validation"]["passed"])
        self.assertFalse(port.fit["active_feedback_ready"])
        self.assertEqual(port.profile, "jaka_static")
        self.assertEqual((m["peg_static"]["fit_poses"], m["peg_static"]["holdout_poses"]), (30, 10))
        self.assertEqual(m["peg_static"]["moment_limit_Nm"], 0.10)
        self.assertEqual(peg_start_blockers(cal, self.root), [])
        self.assertTrue(peg_model_loaded(port))
        for k in ("contact_sign_verified", "tool_and_workpiece_verified", "timing_and_watchdog_tested"):
            with self.subTest(flag=k):
                m[k] = False
                self.assertTrue(peg_start_blockers(cal, self.root))
                self.assertEqual(bool(peg_start_blockers(cal, self.root, contact=False)), k != "contact_sign_verified")
                m[k] = True
        (self.root / "STOP").touch()
        self.assertIn("STOP", peg_start_blockers(cal, self.root)[0])
        self.assertTrue((self.root / "STOP").exists())
        self.assertEqual((port.write_calls, port.commands), (0, 0))

    def test_relocated_capture_keeps_manifest_check_and_installed_source_priority(self):
        from src.safety.peg_readiness import _capture

        cal = load_calibration(Path(__file__).resolve().parents[1] / "config/jaka.peg.local.json")
        sessions = cal.cfg["teleop_root"] / "teleop/calibration/sessions"
        report = json.loads(cal.cfg["motion"]["wrench_profile"].read_text())
        source = self.root / "teleop/calibration/sessions" / Path(report["source"]).name
        report["source"] = str(source)
        folder, _ = _capture(report, cal.station, "train", sessions)
        self.assertEqual(folder, (sessions / source.name).resolve())
        with self.assertRaisesRegex(ValueError, "采集清单"):
            _capture(dict(report, source_manifest_sha256="wrong"), cal.station, "train", sessions)
        source.mkdir(parents=True)
        (source / "session.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "采集清单"):
            _capture(report, cal.station, "train", sessions)

    def test_failed_or_mismatched_evidence_cannot_be_used(self):
        cal, port = self.installed()
        port.m["peg_static"]["holdout_passed"] = False
        self.assertTrue(peg_start_blockers(cal, self.root))
        self.assertFalse(peg_model_loaded(port))
        port.m["peg_static"]["holdout_passed"] = True
        path = Path(port.m["wrench_validation"]["source"])
        self.assertEqual(path.parent, self.root)
        doc = json.loads(path.read_text())
        doc["fit_result_sha256"] = "mismatch"
        path.write_text(json.dumps(doc))
        self.assertFalse(peg_model_loaded(port))
        self.assertIn("error", prepare_peg(cal, self.root))
        self.assertTrue(peg_start_blockers(cal, self.root))

    def test_fresh_context_does_not_justify_held_start(self):
        _, port = self.installed()
        hand = dict(driver="dm_tac_g", dm_init=1, dm_grasp=1, ready=True, fault=None)
        state = dict(hand=hand, holding=False, limited=False, wrench_world=[0.0] * 6)
        port.read = lambda: state
        port.wrench_packets = 5
        self.assertEqual(port.raw_updates, 0)
        check_empty_peg_start(port)
        for value in [2, 3, 0]:
            hand["dm_grasp"] = value
            with self.assertRaises(RuntimeError):
                check_empty_peg_start(port)
        hand["dm_grasp"] = 1
        port.wrench_packets = 1
        with self.assertRaises(RuntimeError):
            check_empty_peg_start(port)
        port.wrench_packets = 5
        # The actual 22:03 close-view start failed when the static limit was reused at the jaw.
        state["wrench_world"] = [0.764850, 0.062141, 0.189531, -0.090547, 0.119838, -0.014930]
        check_empty_peg_start(port)
        assessment = start_wrench_report(state)
        self.assertTrue(assessment["within_limits"])
        self.assertAlmostEqual(assessment["moment_norm_Nm"], 0.15094, places=5)
        self.assertEqual(assessment["moment_limit_Nm"], 1.0)
        state["wrench_world"] = [0.0] * 6
        for index, value in [(0, 2.01), (4, 1.001), (2, float("nan"))]:
            state["wrench_world"][index] = value
            with self.assertRaisesRegex(RuntimeError, "TCP"):
                check_empty_peg_start(port)
            state["wrench_world"][index] = 0.0

    def test_empty_tcp_limits_are_inclusive_vector_norms(self):
        check_start_wrench(dict(wrench_world=[2, 0, 0, 0, 0, -1]))
        for w in ([1.5, 1.5, 0, 0, 0, 0], [0, 0, 0, 0.8, -0.8, 0], [0, 0, 0, 0, 0, -1.00001]):
            with self.assertRaisesRegex(ValueError, "上限 1 N·m"):
                check_start_wrench(dict(wrench_world=w))
        for w in (None, [0.] * 5, [0, 0, 0, 0, 0, float("inf")]):
            with self.assertRaisesRegex(ValueError, "六维力无效"):
                check_start_wrench(dict(wrench_world=w))

    def test_contact_requires_live_tare_and_validated_station(self):
        from harness.decisions import Objective

        _, port = self.installed()
        port.wrench_packets = 2
        port.reference = [0.0] * 6
        session = SimpleNamespace(peg_from_empty=True, task_skill="peg_in_hole", event_driven=True)
        obj = Objective(session, "attempt_insertion", {})
        host = SimpleNamespace(port=port, geometry={}, sync=lambda: dict(wrench_world=[0.0] * 6))
        # The model passes and independent two-view geometry is still required.
        with self.assertRaisesRegex(ValueError, "two-view"):
            obj.validate(host, "guarded_insert", {})
        for field, value in (("wrench_packets", 0), ("wrench_packets", 1), ("reference", None), ("fault", "fault")):
            saved = getattr(port, field)
            setattr(port, field, value)
            with self.assertRaisesRegex(ValueError, "Contact requires"):
                obj.validate(host, "guarded_insert", {})
            setattr(port, field, saved)
        port.m["timing_and_watchdog_tested"] = False
        with self.assertRaisesRegex(ValueError, "Contact requires"):
            obj.validate(host, "guarded_insert", {})
