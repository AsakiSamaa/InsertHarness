"""Run the real MuJoCo + Responses pipeline without a station profile or the network."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import mujoco as mj
import numpy as np

from harness.__main__ import FINEST_PICK
from harness.runtime.episode import Settings
from harness.runtime.responses import ResponsesGateway
from simulation.jaka.calibrated_cameras import CalibratedCameras
from simulation.jaka.env import PegInHoleEnv
from simulation.session import SimEpisode, SimSession
from src.planning.workpiece import Workpiece


class TestJakaFinest(unittest.TestCase):
    def test_seated_by_gravity_without_pickup_cannot_pass(self):
        with PegInHoleEnv(pick=True, hand_frame=True, finest_kind="circle", use_meshes=False) as env:
            model, data = env.model, env.data
            self.assertEqual(model.neq, 0)
            self.assertEqual(model.joint("free_peg").type.item(), mj.mjtJoint.mjJNT_FREE)
            # Negative control only. Place a loose part over the floor without
            # moving a finger. It meets native FINEST geometry but not the task.
            data.joint("free_peg").qpos[:3] = data.body("fixture").xpos + [0., 0., .0005]
            mj.mj_forward(model, data)
            for _ in range(30):
                env.step()
            score = env.metrics()
            self.assertTrue(score["native"] and score["bottom_contact"] and score["seated"])
            self.assertFalse(score["lifted"] or score["seated_in_grasp"] or score["success"])

    def test_synchronous_initial_and_feedback_images_on_agent_wire(self):
        K = np.array([[850., 0., 639.5], [0., 850., 359.5], [0., 0., 1.]])
        external = np.diag([1., -1., -1., 1.])
        external[:3, 3] = [-.18, .63, .46]
        wrist = np.eye(4)
        wrist[:3, 3] = [.11, 0., .03]
        camera = CalibratedCameras(1280, 720, dict(external=K, wrist=K), dict(external=external, wrist=wrist))
        session = SimSession(dict(engine="jaka-finest", kind="circle", seed=1), FINEST_PICK)
        session.workpiece = Workpiece.load(Path(__file__).resolve().parents[1] / "config/parts/finest_circle.json")
        counts = []

        def respond(payload, timeout):
            self.assertNotIn(b'"hole_m"', payload)
            self.assertNotIn(b"seated_in_grasp", payload)
            counts.append(payload.count(b'"input_image"'))
            if len(counts) == 1:
                self.assertFalse(session.controller.holding)
                start = session.controller.tcp()[:3, 3] * 1000
                via = [(start - [0, 0, i]).tolist() for i in (1, 2, 3)]
                name = "run_plan"
                args = dict(evidence="空夹", intent="短行程测试", steps=[
                    dict(skill="move_path", via_1=via[0], via_2=via[1], target=via[2])])
            else:
                name = "finish"
                args = dict(evidence="已观测", intent="结束", status="keep_partial")
            call = dict(id=f"call_{len(counts)}", function=dict(name=name, arguments=json.dumps(args)))
            return 200, {"choices": [{"message": {"tool_calls": [call]}}]}, None

        with tempfile.TemporaryDirectory() as tmp, patch("simulation.jaka.calibrated_cameras.load_cameras",
                return_value=camera), patch.object(Settings, "api_key", return_value="test"), \
                patch.object(ResponsesGateway, "_post", side_effect=respond):
            episode = SimEpisode(session, Settings(api="openai", responses=True, max_turns=3), Path(tmp))
            episode.run()
            self.assertEqual(episode.errors, [])
            self.assertEqual(counts, [2, 2])
            self.assertEqual(episode.end, "finish")


if __name__ == "__main__":
    unittest.main()
