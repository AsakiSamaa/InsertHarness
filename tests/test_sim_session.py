"""Cross-backend contract. The Responses transport is replaced before every call."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np

from harness.decisions import DecisionSession, DecisionEpisode
from harness.runtime.episode import Settings
from harness.runtime.llm import Reply
from harness.runtime.responses import ResponsesGateway
from harness.structured_plan import StructuredPlan
from simulation.session import SimSession, SimEpisode
from simulation.controller import Controller
from src.control.primitives import MotionStop

ROOT = Path(__file__).resolve().parents[1]


def scenario(engine):
    return dict(engine=engine, kind="usb_a" if engine == "finest" else "circle",
                seed=1, tilt=4.0 if engine == "finest" else 0., yaw=0., azimuth=0.)


class TestSharedRuntime(unittest.TestCase):
    def test_mocked_provider_finest_physical_step(self):
        self.assertIs(SimEpisode._answer_inner, DecisionEpisode._answer_inner)
        self.assertIs(SimSession.tools, DecisionSession.tools)
        self.assertIs(SimSession.prompt_folder, DecisionSession.prompt_folder)
        calls = []
        s = SimSession(scenario("finest"), "装配测试")

        def reply(api, messages, tools, **kwargs):
            self.assertTrue(api.single_tool)
            self.assertEqual([tool["function"]["name"] for tool in tools], ["run_plan", "finish"])
            self.assertNotIn("hole_m\"", json.dumps(messages))
            self.assertNotIn("root_z", json.dumps(messages))
            calls.append(messages)
            self.assertIsNone(s.controller.fault)
            if len(calls) == 1:
                start = s.controller.tcp()[:3,3] * 1000
                via = [start + np.array([0., 0., -i]) for i in (1., 2., 3.)]
                name, args = "run_plan", dict(evidence="已有悬空起点",intent="三段连续平移后复测",
                    steps=[dict(skill="move_path",via_1=via[0].tolist(), via_2=via[1].tolist(), target=via[2].tolist()),
                           dict(skill="check_alignment",mode="current")])
            else:
                self.assertGreater(s.controller.step, 0)
                name, args = "finish", dict(evidence="已获取移动回执",intent="结束测试",status="keep_partial")
            return Reply("", [dict(function=dict(name=name, arguments=args))], "tool_calls", {})

        settings = Settings.from_config(json.loads((ROOT / "config/jaka.settings.local.json").read_text()))
        with tempfile.TemporaryDirectory() as tmp, patch.object(Settings, "api_key", return_value="fixture"), \
             patch.object(ResponsesGateway, "ask", reply), patch("httpx.Client.send", side_effect=AssertionError):
            e = SimEpisode(s, settings, Path(tmp))
            e.run()
            self.assertEqual(e.errors, [])
            self.assertEqual(e.end, "finish")
            self.assertEqual(len(calls), 2)
            events = list(map(json.loads, (e.rec.dir / "events.jsonl").read_text().splitlines()))
            plan = next(item for item in events if item["kind"] == "plan_event")
            # The fixed grasp does not implicitly activate a visually estimated TCP.
            self.assertEqual([i["status"] for i in plan["attempted_steps"]], ["ok", "partial"])
            self.assertEqual(plan["actual_tcp"]["origin"], "jaw_center")
            self.assertTrue(plan["attempted_steps"][0]["data"]["execution"]["trajectory_completed"])
            self.assertEqual({i["camera"] for i in plan["images"]}, {"wrist", "over_shoulder"})
            self.assertTrue(e.rec.dir.joinpath("trajectory.csv").is_file())

    def test_fault_in_motion_preserves_history_through_finish_and_scoring(self):
        s = SimSession(scenario("jaka"), "离线保护测试", ROOT / "config/plans/contact.json")
        gateway = s.offline_gateway
        gateway.plans = [gateway.plans[0], gateway.plans[1]]
        path = gateway.plans[0]["steps"][-1]
        gateway.plans[0]["steps"].append(path.copy())
        original_increment, ask = Controller.increment, gateway.ask

        def interrupted(p, *args, **kwargs):
            original_increment(p, *args, **kwargs)
            raise MotionStop("synthetic tracking failure")

        def archived(*args, **kwargs):
            if gateway.index == 1:
                self.assertTrue(s.over)
                self.assertFalse(kwargs["stop"]())
                rid = s.structured.store.last["result_id"]
                gateway.plans[1]["steps"] = [dict(skill="inspect", result_id=rid, fields=["stop_reason"])]
            return ask(*args, **kwargs)

        with tempfile.TemporaryDirectory() as tmp, patch.object(Settings, "api_key", side_effect=AssertionError), \
                patch.object(Controller, "increment", interrupted), patch.object(gateway, "ask", archived):
            e = SimEpisode(s, Settings(), Path(tmp))
            e.run()
            result = json.loads((e.rec.dir / "result.json").read_text())
            self.assertEqual(result["errors"], [])
            self.assertEqual(result["step"], 1)
            self.assertEqual((result["end"], result["session_status"]), ("finish", "finished"))
            self.assertEqual(result["verdict"]["fault"], "synthetic tracking failure")
            self.assertEqual(result["incident"]["reason"], result["verdict"]["fault"])
            self.assertEqual(result["motion_permission"], "locked")
            self.assertEqual(result["action_status"], "interrupted")
            events = map(json.loads, (e.rec.dir / "events.jsonl").read_text().splitlines())
            stopped, inspected = [x for x in events if x["kind"] == "plan_event"]
            self.assertEqual(stopped["session_status"], "read_only")
            self.assertEqual(stopped["discarded_steps"], 1)
            self.assertEqual(inspected["event"], "archive_read")
            self.assertEqual(inspected["last_result"]["data"]["data"]["stop_reason"], result["verdict"]["fault"])

    def test_direct_tool_contact_without_model(self):
        s = SimSession(scenario("jaka"), "回放测试", ROOT / "config/plans/contact.json")
        with tempfile.TemporaryDirectory() as tmp, patch.object(Settings, "api_key", side_effect=AssertionError), \
                patch.object(StructuredPlan, "run", autospec=True, side_effect=StructuredPlan.run) as shared:
            e = SimEpisode(s, Settings(), Path(tmp))
            e.run()
            self.assertEqual(e.errors, [])
            self.assertEqual(shared.call_count, 4)
            receipts = [json.loads(file.read_text())["public"] for file in e.rec.dir.joinpath("results").glob("*.json")]
            for step in ("move_to_contact", "probe_contact", "apply_correction"):
                result = next(item for item in receipts if item["skill"] == step)
                self.assertEqual(result["status"], "ok", result["issues"])
                self.assertIn("unload", result["data"])
            self.assertEqual(e.tokens["prompt"], 0)

    def test_pick_seat_and_release_are_scored_separately(self):
        for release in (False, True):
            with self.subTest(release=release), tempfile.TemporaryDirectory() as tmp, \
                    patch.object(Settings, "api_key", side_effect=AssertionError):
                plan = "assembly_release" if release else "assembly_high_grip"
                task = "插入后松爪抬升" if release else "插入后保持夹持"
                session = SimSession(scenario("jaka-pick"), task, ROOT / f"config/plans/{plan}.json")
                episode = SimEpisode(session, Settings(), Path(tmp))
                episode.run()
                result = json.loads((episode.rec.dir / "result.json").read_text())
                self.assertFalse(result["errors"])
                self.assertEqual(result["tokens"]["prompt"], 0)
                verdict = result["verdict"]
                self.assertIsNone(verdict["fault"])
                for key in ("lifted", "seated", "seated_in_grasp", "bottom_contact"):
                    self.assertTrue(verdict[key], key)
                self.assertEqual(verdict["released"], release)
                self.assertEqual(result["success"], release)


if __name__ == "__main__":
    unittest.main()
