"""Payload refit: model choice, reading step, repeatability and the loaded correction."""

import contextlib
import hashlib
import io
import json
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np

from offline import calibrate_payload as tool
from src.calibration import payload_quality as quality
from src.calibration.calibration import load_calibration
from src.calibration.reflection import WrenchModel
from src.calibration.workflow import payload_model
from src.common.safety import SafetyError

ROOT = Path(__file__).resolve().parents[1]
SESSIONS = ROOT / "config/teleop/calibration/sessions"
TRAIN, HOLDOUT = SESSIONS / "payload_train", SESSIONS / "payload_holdout"
TRUTH = np.r_[1.6, 1.6 * np.array([.005, .002, .06]), -1.7, .1, 1.1, .04, .03, -.02]
GAIN = np.array([[.06, 0, .02], [0, .08, -.01], [-.09, .03, 0]])


def directions(n, seed=0):
    v = np.random.default_rng(seed).normal(size=(n, 3)) + [0, 0, .6]
    return 9.80665 * v / np.linalg.norm(v, axis=1)[:, None]


class PayloadQuality(unittest.TestCase):
    def test_rigid_data_keeps_the_rigid_model(self):
        g = directions(30)
        w = quality.design(g) @ TRUTH + np.random.default_rng(1).normal(0, .05, (30, 6))
        self.assertEqual(quality.select_model(g, w)["selected"], quality.RIGID)

    def test_direction_dependent_force_is_found_and_predicts_new_poses(self):
        g, other = directions(30), directions(10, 7)
        make = lambda x: quality.design(x) @ TRUTH + np.c_[x @ GAIN.T, np.zeros((len(x), 3))]
        self.assertEqual(quality.select_model(g, make(g))["selected"], quality.LINEAR)
        left = make(other) - quality.predict(g, make(g), quality.LINEAR)(other)
        self.assertLess(np.linalg.norm(left[:, :3], axis=1).max(), .1)

    def test_reading_step_and_moment_floor(self):
        g = directions(30)
        coarse = np.round(quality.design(g) @ TRUTH, 1)
        self.assertEqual(quality.reading_step(coarse), [.1] * 6)
        self.assertEqual(quality.reading_step(coarse + .0123456789), [0.] * 6)
        floor = quality.rounding_floor(g, coarse, [.1] * 6, (.5, .03))
        self.assertTrue(floor["force_limit_reachable"])
        self.assertFalse(floor["moment_limit_reachable"])

    def test_repeat_needs_the_same_joints(self):
        pose = lambda name, t, q, f: dict(name=name, time=t, q=np.radians([q] * 6), gravity=np.array([0, 0, 9.8]),
                                          wrench=np.r_[f, 0, 0, 0, 0, 0.])
        pairs = quality.repeat_pairs([pose("a", 0, 0, 0), pose("b", 60, .1, .9), pose("c", 90, 20, 5)], 1.6)
        self.assertEqual([(p["first"], p["second"]) for p in pairs], [("a", "b")])
        self.assertAlmostEqual(pairs[0]["force_change_n"], .9)

    def test_gain_changes_gravity_but_not_contact(self):
        make = lambda **k: WrenchModel(flange_from_sensor=np.eye(4), channel="raw", unit_scale=[1] * 6,
                                       environment_sign=1, bias=[0] * 6, payload_mass_kg=1.6,
                                       payload_com_sensor_m=[0, 0, .06], **k)
        read = lambda model, raw: model.correct(dict(working=True, error=0, raw=list(raw)), np.eye(4))[0]
        model, push = make(force_gravity_gain_kg=GAIN), np.array([3., -2, 5, .1, .2, .3])
        np.testing.assert_allclose(read(model, push) - read(model, np.zeros(6)), push, atol=1e-12)
        np.testing.assert_allclose(read(make(), push) - read(model, push),
                                   np.r_[GAIN @ [0, 0, -9.80665], 0, 0, 0], atol=1e-12)
        with self.assertRaises(SafetyError):
            make(force_gravity_gain_kg=np.full((3, 3), np.nan))


@unittest.skipUnless(TRAIN.is_dir() and HOLDOUT.is_dir(), "local captures unavailable")
class RecordedPayload(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def run_tool(self, *args):
        with contextlib.redirect_stdout(io.StringIO()) as out:
            code = tool.main([*map(str, args)])
        return code, json.loads(out.getvalue())

    def ideal(self, source, decimals):
        """The recorded poses with the wrench replaced by a known payload."""
        target = self.root / source.name
        shutil.copytree(source, target)
        _, chain, mount = payload_model(tool.CALIBRATION / "haptic.yaml")
        manifest = json.loads((target / "session.json").read_text())
        for name in manifest["files"]:
            pose = json.loads((target / name).read_text())
            q = np.mean([f["actual"] for f in pose["frames"]], axis=0)
            g = chain.sensor_pose(q, mount)[:3, :3].T @ [0, 0, -9.80665]
            value = (quality.design(g[None])[0] @ TRUTH).round(decimals).tolist()
            for f in pose["frames"]:
                f["observation"]["force"]["raw"] = value
            text = json.dumps(pose)
            (target / name).write_text(text)
            manifest["files"][name] = hashlib.sha256(text.encode()).hexdigest()
        (target / "session.json").write_text(json.dumps(manifest))
        return target

    def test_original_limits_pass_with_a_fine_signal_and_fail_after_rounding(self):
        code, report = self.run_tool("--train", self.ideal(TRAIN, 6), "--holdout", self.ideal(HOLDOUT, 6))
        self.assertEqual((code, report["passed"], report["model"]), (0, True, "rigid"))
        shutil.rmtree(self.root / TRAIN.name)
        shutil.rmtree(self.root / HOLDOUT.name)
        code, report = self.run_tool("--train", self.ideal(TRAIN, 1), "--holdout", self.ideal(HOLDOUT, 1))
        self.assertEqual((code, report["passed"]), (1, False))
        self.assertLess(report["holdout"]["force_max_n"], .5)
        self.assertGreater(report["holdout"]["moment_max_nm"], .03)

    def test_unpaired_captures_are_rejected(self):
        with self.assertRaises(SafetyError):
            self.run_tool("--train", SESSIONS / "payload_unpaired", "--holdout", HOLDOUT)

    def test_recorded_refit_loads_in_the_station_and_does_not_change_the_selection(self):
        from src.control.controller import JakaController
        from src.safety.peg_readiness import peg_model_loaded, prepare_peg

        code, report = self.run_tool("--train", TRAIN, "--holdout", HOLDOUT, "--output", self.root / "new")
        self.assertEqual((code, report["model"]), (1, quality.LINEAR))
        self.assertLess(report["holdout"]["force_max_n"], 1.0)
        cal = load_calibration(ROOT / "config/jaka.peg.local.json")
        self.assertIn("b326fd47f163", str(cal.cfg["motion"]["wrench_profile"]))
        fit, validation = map(Path, report["files"][:2])
        cal.cfg["motion"].update(wrench_profile=fit, wrench_validation=dict(source=str(validation)))
        run = self.root / "run"
        run.mkdir()
        result = prepare_peg(cal, run)
        self.assertTrue(result["holdout_passed"], result)
        port = JakaController(cal, None, None, None, None, run, live=False)
        self.assertTrue(peg_model_loaded(port))
        np.testing.assert_allclose(port.wrench.force_gain, json.loads(fit.read_text())["force_gravity_gain_kg"])
        # The live correction and the holdout report must be the same arithmetic.
        pose = json.loads((HOLDOUT / "pose_004.json").read_text())
        q = np.mean([f["actual"] for f in pose["frames"]], axis=0)
        raw = np.mean([f["observation"]["force"]["raw"] for f in pose["frames"]], axis=0)
        live = port.wrench.correct(dict(working=True, error=0, raw=raw.tolist()),
                                   port.chain.flange_pose(q) @ port.sensor)[0]
        np.testing.assert_allclose(
            live, json.loads(validation.read_text())["pose_residuals"][3]["compensated_wrench_si"], atol=1e-9)


if __name__ == "__main__":
    unittest.main()
