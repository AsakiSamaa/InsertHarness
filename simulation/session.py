"""Bind the shared structured episode to MuJoCo measurements and physical stepping."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np

from harness.core.pose import rotation_of
from harness.decisions import CONTACT, DecisionSession, DecisionEpisode, Objective, RECORDED_CONTACT, payload
from src.planning.tcp_path import waypoints
from harness.observation_store import Archive
from harness.execution_state import execution
from harness.runtime.episode import Episode
from harness.runtime.llm import Reply
from harness.runtime.session import Session
from harness.structured_plan import envelope
from src.control.primitives import MotionStop
from tools.contact.wrench import active_tcp_wrench, tared_wrench

from .contact import ContactHost
from .controller import Controller
from .port import PICK_ENGINES, SimulationPort
from .vision import SimVision


class PlanReplay:
    """Replay named tool calls only. Does not instantiate an API client or run code."""

    def __init__(self, path):
        self.plans = json.loads(Path(path).read_text())
        if not isinstance(self.plans, list) or not self.plans:
            raise ValueError("expected a JSON list of run_plan arguments")
        self.index = 0

    def settings(self):
        return dict(model="offline", plans=len(self.plans))

    def bind_initial(self, observation):
        """Resolve fixture-local names against this run's archived first exposure."""
        for plan in self.plans:
            for step in plan.get("steps", []):
                if step.get("skill") == "locate" and step.get("id", "").startswith("initial-"):
                    step["id"] = observation.id + "-" + step["id"].removeprefix("initial-")

    def ask(self, messages, tools, **options):
        if self.index < len(self.plans):
            name, args = "run_plan", self.plans[self.index]
        else:
            name, args = "finish", dict(status="keep_partial", evidence="离线计划结束", intent="保存观测与物理评分")
        self.index += 1
        return Reply("", [dict(id=f"offline_{self.index}", function=dict(name=name, arguments=args))],
                     "tool_calls", {})

    def close(self):
        pass


class SimSession(Session):
    uses_kernel = False
    execution_mode = "agent"
    event_driven = images_on_request = allow_motion = slow_rcm_sampling = True
    hosted_tools = resume = possible_contact = False
    task_skill = "peg_in_hole"
    operator_wait_s = 0.
    scene_vision = structured = controller = device = None
    pin_start = False
    workpiece = None

    # One tool schema, system prompt and multi-step plan protocol for both devices.
    tools = DecisionSession.tools
    prompt_folder = DecisionSession.prompt_folder
    nudge_text = DecisionSession.nudge_text

    def start_pictures(self):
        if self.bench != "jaka-finest":
            return DecisionSession.start_pictures(self)
        frames = self.structured.store.latest.frames
        return [(role, frames[role]["rgb"]) for role in ("external", "wrist")]

    def __init__(self, scenario, instruction, plan=None, *, verify_bottom=True):
        self.scenario = scenario
        self.verify_bottom_enabled = verify_bottom
        self.bench = scenario["engine"]
        self.keep_held = self.bench not in PICK_ENGINES
        self._task = instruction
        self.plan = plan
        self.offline_gateway = PlanReplay(plan) if plan is not None else None
        name = scenario["kind"] if self.bench in ("finest", "jaka-finest") else "circle"
        super().__init__(dict(task_name=name, eval_seed=scenario["seed"]))

    @property
    def instruction(self):
        return self._task

    def prompt_variant(self):
        return None if self.verify_bottom_enabled else "without_verify_bottom"

    def record_name(self):
        return f'{self.bench}-{self.info["task_name"]}-s{self.info["eval_seed"]}'

    def open(self, settings, rec, attach):
        self.rec = rec
        rec.write_json("scenario.json", self.scenario)
        self.device = SimulationPort(**self.scenario)
        self.controller = Controller(self.device)
        self.host = ContactHost(self.controller)
        self.host.workpiece = self.workpiece
        self.contact_log = self.host.log
        v = self.structured = SimVision(self.device, Archive(self, rec))
        v.contact = lambda: self.contact_log.query("get_contact_response")
        v.detect(v.capture())
        if self.offline_gateway:
            self.offline_gateway.bind_initial(v.store.latest)
        self.controller.set_offset(v.tip_offset_mm)
        rec.write_json("tools.json", self.tools())

    def dispatch(self, name, args, kwargs):
        if name != "read_wrench":
            raise ValueError(name)
        p = self.controller
        s = p.read()
        tared = tared_wrench(p, s)
        return dict(time_s=s["time_s"], world=s["wrench_world"], tared=tared,
                    active_tcp=active_tcp_wrench(p, s, tared), reference_valid=tared is not None)

    def timing_note(self):
        return "MuJoCo pauses between actions. Only the controller advances physics."

    def card(self, settings):
        start = "工件已固定夹持，夹爪不能开闭。" if self.keep_held else "空夹起步，夹爪读数为两指间距。"
        if self.bench == "jaka-finest":
            from .jaka.finest_parts import part

            spec = part(self.device.kind)
            start += (f"\nFINEST 工件图纸标称长度 {spec.length_mm:g} mm，夹持参考截面距销尖 {spec.grasp_mm:g} mm。"
                      "夹指底面在夹心沿工具轴下方约 18 mm，开口范围 6–28 mm。"
                      "松爪后活动 TCP 回到夹心。仿真世界坐标原点与机器人基座相差桌面高度。")
        return (start + "\n" + payload(envelope(self, "start", [], 0)),
                dict(backend=self.bench, policy="structured", gripper="fixed" if self.keep_held else "movable"))

    @property
    def over(self):
        return bool(self.controller and (self.controller.fault or self.controller.stopped))

    def over_text(self):
        return self.controller.over_reason()

    @property
    def step(self):
        return self.controller.step if self.controller else 0

    @property
    def step_limit(self):
        return None

    def detach_after_fault(self, reason):
        self.controller.fault = self.controller.fault or str(reason)
        self.controller.stopped = True
        return {}

    def report(self, finish):
        return execution(self).snapshot() if self.structured is not None else {}

    def conclude(self, timeout_s):
        # Only the scorer reads hidden simulator geometry, after the last action.
        if self.controller is None:
            return None
        p = self.controller
        np.savetxt(self.rec.dir / "trajectory.csv", np.asarray(p.samples).reshape(-1,15), delimiter=",",
                   header="turn,t_s,x_m,y_m,z_m,qw,qx,qy,qz,Fx_N,Fy_N,Fz_N,Mx_Nm,My_Nm,Mz_Nm", comments="")
        return dict(self.device.metrics(), step=p.step, fault=p.fault, time_s=self.device.read()["time_s"])

    def close(self):
        if self.device:
            self.device.close()


class SimEpisode(DecisionEpisode):
    """Change device execution only. Replies, parsing, events and receipts use DecisionEpisode."""
    run = Episode.run

    def _setup(self):
        Episode._setup(self)

    def _progress_event(self, row):
        if self.session.plan is not None:
            if row["kind"] == "reply":
                self._single = len(row["calls"]) == 1
            self._record_event(row)
        else:
            super()._progress_event(row)

    def _skill(self, name, args, reason, *, plan_step=None):
        s = self.session
        if name == "verify_bottom" and not s.verify_bottom_enabled:
            raise ValueError("skill_unavailable")
        p, h = s.controller, s.host
        obj = self.objective = Objective(s, name, args)
        obj.plan_step = plan_step
        action = obj.proposal()
        method = action.pop("method")
        if method == "reference_wrench":
            obj.validate(h, method, action)
        if method in CONTACT:
            h.check_contact_force(method, action)
        if name in RECORDED_CONTACT or name == "unload_contact":
            if p.offset is None or not p.holding:
                raise ValueError("missing held tip estimate")
            if h.mouth_mm is None:
                raise ValueError("missing contact region")
            if p.reference is None:
                if name not in ("move_to_contact", "attempt_insertion"):
                    raise ValueError("missing force reference")
                obj.validate(h, "reference_wrench", {})
                obj.auto_tare = h.tare()
            if obj.cycle:
                obj.cycle.check(h, method, action)
            if name == "recover_contact":
                action["max_dist"] = h.check_probe(**action, reacquire=True)
        before = p.step
        self.robot_calls[method] = self.robot_calls.get(method, 0) + 1
        try:
            if method == "move_path":
                result = p.follow(waypoints(p.tcp(), **action))
            elif method == "goto":
                goal = p.tcp()
                goal[:3, :3] = rotation_of(**action)
                result = p.follow([goal], action="rotate")
            elif method == "gripper":
                obj.closing = h.sync()
                result = p.grip(action["opening"])
                obj.closing = result
                h.sync()
            elif method == "reference_wrench":
                result = h.tare()
            elif method == "move_until_contact":
                result = h._move_until_contact(**action)
            elif method == "unload_contact":
                result = h._unload_contact(**action)
            elif method == "guarded_insert":
                h._resuming = args.get("state") == "entered" and bool(h.log.state or h.log.last_seek)
                result = h._guarded_insert(**action)
            elif method == "verify_bottom":
                result = h._verify_bottom(**action)
            elif obj.cycle:
                result = obj.cycle.execute(h)
            else:
                raise ValueError(f"no simulation binding for {method}")
        except MotionStop as exc:
            p.fault = str(exc)
            raise
        finally:
            obj.started = p.step > before
            h._resuming = False
        # A first-packet local limit or zero-distance release still executed the skill.
        obj.started = True
        obj.phase = "returned"
        obj.completed = result
        return obj.feedback()
