"""Compare the two simulator tool sets without a station, credentials or a provider."""

import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from harness.__main__ import FINEST_PICK, main
from harness.runtime.card import system_prompt
from harness.runtime.episode import Settings
from harness.runtime.responses import ResponsesGateway
from harness.structured_plan import parse
from simulation.jaka.calibrated_cameras import CalibratedCameras
from simulation.session import SimEpisode, SimSession
from src.planning.workpiece import Workpiece


def session(enabled):
    scene = dict(engine="jaka-finest", kind="circle", seed=1)
    # Exercise the existing default in A.
    return SimSession(scene, FINEST_PICK) if enabled else SimSession(scene, FINEST_PICK, verify_bottom=False)


def call(name, call_id, **params):
    args = dict(evidence="离线测量", intent="核对回执", **params)
    return dict(id=call_id, function=dict(name=name, arguments=json.dumps(args)))


def cameras():
    k = np.array([[850., 0., 639.5], [0., 850., 359.5], [0., 0., 1.]])
    external = np.diag([1., -1., -1., 1.])
    external[:3, 3] = [-.18, .63, .46]
    wrist = np.eye(4)
    wrist[:3, 3] = [.11, 0., .03]
    return CalibratedCameras(1280, 720, dict(external=k, wrist=k), dict(external=external, wrist=wrist))


class TestProbeComparison(unittest.TestCase):
    def test_paired_cli_no_paid_default_or_empty_key(self):
        args = ["sim", "--engine", "jaka-finest", "--compare-verify-bottom"]
        with patch("getpass.getpass", return_value="") as ask, patch("sys.stdin.isatty", return_value=True), \
                patch.dict(os.environ, OPENAI_API_KEY=""), patch("simulation.session.SimSession.open") as start:
            with self.assertRaises(SystemExit):
                main(args)
            ask.assert_not_called()
            with self.assertRaises(SystemExit):
                main(args + ["--agent"])
            ask.assert_called_once()
            start.assert_not_called()

    def test_paired_cli_one_prompt_reports_usage_and_stops_when_out_of_credit(self):
        for exhausted in (False, True):
            finish = call("finish", "done", status="keep_partial")
            ok = {"choices": [{"message": {"tool_calls": [finish]}}],
                  "usage": {"prompt_tokens": 30, "completion_tokens": 7}}
            answer = (429, {}, "credit_balance_exhausted") if exhausted else (200, ok, None)
            with (
                self.subTest(exhausted=exhausted),
                tempfile.TemporaryDirectory() as tmp,
                patch.dict(os.environ, OPENAI_API_KEY=""),
                patch("sys.stdin.isatty", return_value=True),
                patch("getpass.getpass", return_value="mock-in-memory-secret") as ask,
                patch("simulation.jaka.calibrated_cameras.load_cameras", return_value=cameras()),
                patch.object(ResponsesGateway, "_post", return_value=answer) as post,
                patch.object(ResponsesGateway, "_sleep", side_effect=AssertionError("unexpected retry")),
                patch("httpx.Client.send", side_effect=AssertionError("unexpected network access")),
            ):
                code = main(["sim", "--agent", "--compare-verify-bottom", "--engine", "jaka-finest",
                             "--seed", "1", "--part", "circle", "--results", tmp])
                self.assertEqual(code, int(exhausted))
                ask.assert_called_once()
                self.assertEqual(os.environ["OPENAI_API_KEY"], "")
                self.assertEqual(post.call_count, 1 if exhausted else 2)
                folder, = Path(tmp).iterdir()
                summary = json.loads((folder / "comparison.json").read_text())
                rows = summary["runs"]
                self.assertEqual([r["group"] for r in rows], ["A"] if exhausted else ["A", "B"])
                self.assertEqual(rows[0]["end"], "gateway_error" if exhausted else "finish")
                if not exhausted:
                    self.assertEqual([r["tokens"]["prompt"] for r in rows], [30, 30])
                    self.assertIn("A 组未执行", (folder / "comparison.md").read_text())
                for f in folder.rglob("*"):
                    if f.suffix in (".json", ".jsonl", ".md"):
                        self.assertNotIn("mock-in-memory-secret", f.read_text())

    def test_prompt_schema_and_both_plan_formats(self):
        for enabled in (True, False):
            s = session(enabled)
            # Select the structured protocol without opening a simulator.
            s.structured = object()
            prompt = system_prompt(s.prompt_folder(), variant=s.prompt_variant())
            tools = s.tools()
            self.assertEqual("verify_bottom" in prompt, enabled)
            self.assertEqual("bottom_check" in prompt, enabled)
            self.assertIn("check_alignment", prompt)
            self.assertEqual("verify_bottom" in json.dumps(tools), enabled)
            if not enabled:
                self.assertNotIn("bottom_check", json.dumps(tools))
            read = dict(skill="get_contact_response")
            for legacy in (True, False):
                for action in (dict(skill="verify_bottom"), dict(skill="check_alignment", mode="verify")):
                    with self.subTest(enabled=enabled, legacy=legacy, action=action["skill"]):
                        store = SimpleNamespace(task_id="task", rev=0, plans=set(), session=s)
                        args = dict(reads=[read], action=action) if legacy else dict(steps=[read, action])
                        request = call("run_plan", "plan", **args)
                        if not enabled and action["skill"] == "verify_bottom":
                            with self.assertRaisesRegex(ValueError, "invalid_step_2"):
                                parse(request, tools, store)
                            self.assertFalse(store.plans)
                        else:
                            self.assertEqual(parse(request, tools, store)["steps"], [read, action])

    def run_variant(self, enabled, folder):
        s = session(enabled)
        s.workpiece = Workpiece.load(Path(__file__).resolve().parents[1] / "config/parts/finest_circle.json")
        requests = []
        actions = [call("run_plan", "check", steps=[dict(skill="check_alignment", mode="verify")])]
        if not enabled:
            # A forbidden suffix must reject the entire plan, including the otherwise valid close.
            actions.append(call("run_plan", "forbidden", steps=[
                dict(skill="gripper", opening="close"), dict(skill="verify_bottom")]))
        actions.append(call("finish", "end", status="keep_partial"))

        def respond(payload, timeout):
            requests.append(json.loads(payload))
            action = actions[len(requests) - 1]
            return 200, {"choices": [{"message": {"tool_calls": [action]}}]}, None

        with (
            patch("simulation.jaka.calibrated_cameras.load_cameras", return_value=cameras()),
            patch.object(Settings, "api_key", return_value="offline"),
            patch.object(ResponsesGateway, "_post", side_effect=respond),
            patch("httpx.Client.send", side_effect=AssertionError("unexpected network access")),
        ):
            episode = SimEpisode(s, Settings(api="openai", responses=True, max_turns=4), folder)
            episode.run()
        self.assertEqual(episode.errors, [])
        self.assertEqual(episode.end, "finish")
        self.assertEqual(len(requests), len(actions))
        self.assertFalse(episode.robot_calls)
        first = requests[0]
        for name in ("verify_bottom", "bottom_check"):
            self.assertEqual(name in json.dumps(first), enabled)
        images = [part["image_url"] for msg in first["input"] if isinstance(msg.get("content"), list)
                  for part in msg["content"] if part["type"] == "input_image"]
        self.assertEqual(len(images), 2)
        self.assertEqual(len(set(images)), 2)
        outputs = {item["call_id"]: json.loads(item["output"]) for item in requests[-1]["input"]
                   if item.get("type") == "function_call_output"}
        checked = outputs["check"]["last_result"]
        self.assertEqual(checked["skill"], "check_alignment")
        self.assertIn("visual_evidence", checked["data"])
        self.assertEqual("bottom_check" in checked["data"], enabled)
        if not enabled:
            for name in ("verify_bottom", "bottom_check"):
                self.assertNotIn(name, json.dumps(outputs))
            refused = outputs["forbidden"]
            self.assertEqual(refused["event"], "invalid_plan")
            self.assertEqual(refused["issues"], ["invalid_step_2"])
            self.assertFalse(refused["attempted_steps"])
            self.assertEqual(refused["motion_permission"], "enabled")
        return s.structured.store.task_id, images

    def test_independent_episodes_share_starting_images_and_reject_disabled_probe(self):
        with tempfile.TemporaryDirectory() as tmp:
            a_id, a_images = self.run_variant(True, Path(tmp) / "A")
            b_id, b_images = self.run_variant(False, Path(tmp) / "B")
        self.assertNotEqual(a_id, b_id)
        self.assertTrue(a_images == b_images, "Different starting RGB pairs reached the mock model")
