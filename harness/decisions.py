"""JAKA decision policy. Only finite, named objectives cross the model boundary."""

from __future__ import annotations

import json
from dataclasses import replace

import numpy as np

from harness.schema import ARG
from harness.execution_state import execution
from harness.kernel.host import CallFailed
from harness.assembly import NUM, VEC, menu, unpack
from harness.continuation import SECRET
from harness.operator_stop import JakaEpisode
from harness.review import review_action
from harness.session import JakaSession
from src.vision.capture import require_capture


CONTACT_STATES = ("rim_blocked", "entered", "unresolved_jam", "tilt_jam", "lateral_jam", "bottomed")


def choice(*names):
    return dict(type="string", enum=list(names))


def decision_tools(task, keep_held=False):
    """Allowlist. In particular there is no public raw robot RPC, preview token or executor."""
    reads = {
        "observe",
        "locate",
        "measure",
        "estimate_tip",
        "measure_insert_depth",
        "verify",
        "field_check",
        "gripper",
        "reference_wrench",
    }
    tools = [t for t in menu(task, keep_held) if t["function"]["name"] in reads]

    def add(name, description, **fields):
        props = {**fields, **ARG}
        tools.append(
            dict(
                type="function",
                function=dict(
                    name=name,
                    description=description,
                    parameters=dict(type="object", properties=props, required=list(props), additionalProperties=False),
                ),
            )
        )

    add("move_to", "One clear free-space TCP goal in base metres. Local path planning and review.", xyz=VEC)
    add(
        "rotate",
        "Free-space absolute TCP orientation in degrees. Local interpolation.",
        roll=NUM,
        pitch=NUM,
        yaw=NUM,
    )
    add(
        "finish",
        "End without motion. Report observed outcome and missing evidence.",
        status=choice("done", "stuck", "keep_partial"),
    )
    if task == "insert_dimm":
        add(
            "probe",
            "Protected downward check from a verified clear aligned pose. Stop in place on contact.",
            max_dist_mm=NUM,
        )
        return tools
    if task != "peg_in_hole":
        raise ValueError("Unrecognised assembly task")
    targets = ["above_hole", "mouth", "raise"]
    if not keep_held:
        targets.append("above_peg")
        add("grasp", "Pick up the measured peg. Local alignment, descent, closure, trial lift and tip fit.")
    add(
        "approach",
        "Use measured object geometry. Move horizontally above the target or vertically at the mouth.",
        target=choice(*targets),
    )
    add("activate_tip", "Select the last consistent measured hand-to-tip transform. Clears force reference.")
    add("attempt_insertion", "Protected straight insertion within measured travel. Returns contact evidence.")
    add(
        "get_contact_response", "Read completed contact, signed motions and time-aligned RCM wrench changes. No motion."
    )
    add(
        "evaluate_contact_state",
        "Read contact evidence including the latest measured rotation response. You interpret it. No motion.",
    )
    add("recover_contact", "Guarded short axial approach with a stationary endpoint and fresh evidence.")
    add(
        "probe_contact",
        "Seek contact, test both signs of one H axis at fixed axial position and cancel the diagnostic offset.",
        axis=choice("x_mm", "y_mm", "rx_mrad", "ry_mrad"),
    )
    add(
        "apply_correction",
        "Measure preload and perform a bounded lateral shift or tip-centred RCM in the given H direction.",
        direction=choice("+x", "-x", "+y", "-y", "+rx", "-rx", "+ry", "-ry"),
    )
    add(
        "act_on_contact",
        "Rim obstruction requests spiral search, entry requests compliant feed. "
        "Other labels hold still for assessment, a separate probe, correction or verification.",
        state=choice(*CONTACT_STATES),
    )
    return tools


def payload(value):
    def convert(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, np.generic):
            return obj.item()
        return str(obj)

    return json.dumps(value, default=convert, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def measured(host, target):
    report = host.geometry.get(target)
    if host.port.m.get("motion_profile") == "insertion":
        if not report or report.get("center_mm") is None:
            raise ValueError(f"Missing measurement of {target}")
    elif not report or not report.get("accepted") or len(report.get("views", {})) != 2:
        raise ValueError(f"Need accepted two-view measurement of {target}")
    center = np.asarray(report["center_mm"], float)
    if center.shape != (3,) or not np.isfinite(center).all():
        raise ValueError("Invalid measured centre")
    return center


def tip_vector(report, tolerance):
    if not report or report.get("hand_to_tip_mm") is None:
        raise ValueError("No current tip measurement")
    lever = np.asarray(report["hand_to_tip_mm"], float)
    if lever.shape != (3,) or not np.isfinite(lever).all():
        raise ValueError("Invalid measured lever")
    return lever.tolist()


def endpoint(host, target):
    """One axis-separated goal. The existing path planner computes all intermediate poses."""
    xyz = host.port.tcp()[:3, 3].copy() * 1000
    if target == "raise":
        xyz[2] += min(20.0, host.port.m["max_step_mm"])
    else:
        obj = "peg" if target == "above_peg" else "hole"
        center = measured(host, obj)
        if obj == "hole" and (host.port.offset is None or not host.holding):
            raise ValueError("Measure and activate the held tip first")
        if obj == "peg" and host.holding:
            raise ValueError("Already holding a part")
        if target == "mouth":
            if np.linalg.norm(xyz[:2] - center[:2]) > host.tolerance or xyz[2] < center[2] + 4:
                raise ValueError("First align in clear space above the opening")
            xyz[2] = center[2] + 4.0
        else:
            if xyz[2] < center[2] + 4.0:
                raise ValueError("Insufficient clearance for translation")
            xyz[:2] = center[:2]
    return (xyz / 1000).tolist()


class DecisionSession(JakaSession):
    uses_kernel = False
    pin_start = False
    tip_report = None
    event_driven = False
    possible_contact = False
    slow_rcm_sampling = False
    scene_vision = None
    vision_mode = "legacy"
    execution_mode = "review"
    structured = None
    images_on_request = False
    workpiece = None

    def timing_note(self):
        return (
            "The controller ends each segment before a new decision. Station monitoring remains active. "
            "q or Ctrl+C ends the session."
        )

    def open(self, settings, rec, attach):
        # Load dependencies before opening any station connection.
        from skills.decision_contact import ContactLog

        self.contact_log = ContactLog()
        super().open(settings, rec, attach)
        self.host.workpiece = self.workpiece
        self.host.record_contact = self.task_skill == "peg_in_hole"
        if self.event_driven and self.peg_from_empty and self.task_skill == "peg_in_hole":
            if self.vision_mode == "structured":
                self.start_structured(rec)
                return
            from tools.vision.scene_geometry import SceneGeometry

            self.scene_vision = SceneGeometry(self.cameras.job, rec.event)

    def start_structured(self, rec):
        from tools.vision.structured_scene import StructuredScene

        if self.resume or self.hosted_tools or not self.event_driven or self.task_skill != "peg_in_hole":
            raise ValueError("Structured vision requires a fresh, local peg episode")
        self.images_on_request = True
        self.structured = StructuredScene(self, rec)

    def snapshot(self):
        return self.scene_vision.update(
            self.cameras, self.host.holding, self.controller.tcp()[:3, 3] * 1000,
            contact=self.possible_contact or self.contact_log.state is not None,
        )

    def start_pictures(self):
        if self.structured is not None:
            return []
        if self.scene_vision is None:
            return super().start_pictures()
        snap = self.snapshot()
        return [(f"{role} pair {snap.seq}", snap.picture(role)[0]) for role in ("external", "wrist")]

    def prompt_folder(self):
        if self.structured is not None:
            return "jaka_structured"
        return "jaka_events" if self.event_driven else "jaka_decision"

    def tools(self):
        skills = decision_tools(self.task_skill, self.keep_held)
        if self.structured is not None:
            from harness.structured_plan import tools
            return tools(skills, verify_bottom=getattr(self, "verify_bottom_enabled", True))
        if self.event_driven:
            from harness.event_plan import plan_tools

            return plan_tools(skills, scene=self.scene_vision is not None)
        return skills

    def nudge_text(self):
        if self.event_driven:
            return "Choose run_plan for a replacement segment from the actual state, or finish."
        return "Choose one named tool with a short observation and objective."

    def card(self, settings):
        p = self.controller
        source = self.handoff["source"] if self.handoff else None
        meta = dict(
            task=self.info["task_name"],
            task_skill=self.task_skill,
            policy="event_driven" if self.event_driven else "decision",
            slow_rcm_sampling=self.slow_rcm_sampling,
            read_only=not self.allow_motion,
            hosted_tools=False,
            resume=self.resume,
            resumed_from=source,
            started_holding=self.started_holding,
            keep_held=self.keep_held,
        )
        limits = (f"Single goal limits {p.m['max_step_mm']} mm and {p.m['max_turn_deg']} deg. "
                  if self.structured is None else "")
        lines = [
            f"JAKA ZU5 / {self.task_skill} / {p.m['gripper_driver']}",
            self.instruction,
            str(self.host._state()),
            *([] if self.structured is not None else [payload(self.host._read_wrench())]),
            f"Workspace {p.m['workspace_axes'].upper()} mm {p.m['workspace_mm']}. "
            f"{limits}"
            f"Jaw span {1000 * p.m['stroke_m']:g} mm. Payload {p.profile}.",
            "When workspace is XY only, infer no Z clearance from base height. "
            "dm_grasp=1 empty, 2 detected, 3 dropped. Read current holding feedback.",
        ]
        if self.structured is not None:
            from harness.structured_plan import envelope
            v = self.structured
            meta.update(visual_policy="structured", images="after_motion" if settings.auto_capture else "on_request")
            if getattr(self, "contact_issues", None):
                lines.append("接触操作不可用。" + "。".join(self.contact_issues))
            event = envelope(self, "scene_ready", [], 0)
            v.store.rec.event(dict(kind="initial_scene", **event))
            lines.extend(["Initial event", payload(event)])
        elif self.scene_vision is not None:
            meta["visual_policy"] = "local_scene"
            lines.extend(["Local scene enabled. Initial candidate IDs with calibrated observations.",
                          payload(self.snapshot().summary())])
        if self.handoff:
            prior = {k: self.handoff.get(k) for k in ("end", "summary", "fault", "past_reviews")}
            lines.append("Prior observations only. No previous action or approval is valid now. " + payload(prior))
        if self.started_holding:
            lines.append("Already held at startup. Skip pickup and homing. Check current hold and geometry.")
        if self.keep_held:
            lines.append("Keep the part held throughout. No release or regrasp.")
        return "\n\n".join(lines), meta

    def detach_after_fault(self, reason):
        p = self.controller
        if not p.over:
            p.trip(reason)
        if p.live:
            self.close()
        stop = p.stop_result or {}
        if stop.get("confirmed") is False:
            self.errors.append("Station stop unconfirmed. See controller-audit.json.")
        return dict(stop_confirmed=stop.get("confirmed"), stop=stop,
                    gripper_command_may_continue=p.gripper_in_flight)

    def report(self, finish):
        result = dict(super().report(finish), policy="event_driven" if self.event_driven else "decision")
        if self.structured is not None:
            result.update(execution(self).snapshot())
            # An agent report is not an independent benchmark score.
            result["evaluation"] = dict(source="agent", last_observation=self.structured.verification)
        return result


CONTACT = {"guarded_insert", "move_until_contact", "probe_contact", "apply_correction", "verify_bottom"}
LOCAL = {"probe_contact", "apply_correction"}
RECORDED_CONTACT = {"attempt_insertion", "act_on_contact", "recover_contact", "move_to_contact", "verify_bottom", *LOCAL}
# Default attitude yield for a feed inside the bore. The station tilt limit still applies.
ALIGN_DEG = 1.0
FEED_FORCE_N = 2.0


class Objective:
    """Translate one public objective into a station operation."""

    def __init__(self, session, name, args):
        self.session = session
        self.name, self.args = name, args
        self.completed = self.cycle = None
        self.started = False
        self.phase = self.plan_step = self.watch = None
        self.field_confirmed = False
        self.closing = None
        self.auto_tare = None

    def proposal(self):
        s, name, args = self.session, self.name, self.args
        h = s.host
        if name == "move_path":
            return dict(method=name, **args)
        if name == "change_view":
            h.sync()
            delta = np.asarray(args["xyz_mm"] if "xyz_mm" in args else [*args["xy_mm"], 0.], float)
            if not 0 < np.linalg.norm(delta) <= h.port.m["max_step_mm"]:
                raise ValueError("Invalid viewpoint displacement")
            if delta[2] != 0:
                raise ValueError("Use the existing held-tip approach for changes in height")
            if s.possible_contact or s.contact_log.state is not None or (h.holding and h.port.offset is None):
                raise ValueError("Need a free-space verified TCP for a viewpoint change")
            if h.port.offset is not None:
                if h.port.tcp()[2, 3] * 1000 < measured(h, "hole")[2] + 4.0:
                    raise ValueError("Insufficient clearance for changing the viewpoint")
            return dict(method="goto", by=(delta / 1000).tolist())
        if name in ("move_to", "rotate"):
            return dict(method="goto", **args)
        if name == "approach":
            h.sync()
            goal = dict(method="goto", xyz=endpoint(h, args["target"]))
            if args["target"] == "mouth":
                goal["speed"] = min(0.003, h.port.m["speed_mm_s"] / 1000)
            return goal
        if name == "activate_tip":
            return dict(method="set_tip", hand_to_tip_mm=tip_vector(s.tip_report, h.tolerance))
        if name == "grasp":
            return dict(method="grasp", read_wrench=True)
        if name in ("attempt_insertion", "act_on_contact"):
            pattern = "spiral" if args.get("state") == "rim_blocked" else "straight"
            scene = getattr(s, "structured", None)
            agent = getattr(s, "execution_mode", "review") == "agent"
            if agent:
                # The agent may specify a physical target. Optical depth is observation only.
                target = args.get("target_depth_mm", getattr(scene, "target_depth", None)
                                  if args.get("state") in ("entered", "rim_blocked") else None)
            else:
                depth = h.depth_report or {}
                if depth.get("conflict"):
                    raise ValueError("Conflicting depth evidence. Recheck the opening and floor.")
                target = depth.get("depth_mm") if depth.get("accepted") else None
            part = getattr(h, "workpiece", None)
            force = args.get("force_N", FEED_FORCE_N)
            if part is not None:
                if "force_N" in args and force != part.limit_target_force(force):
                    raise ValueError(f"force_N exceeds workpiece max_target_force_N ({part.max_target_force_N:g} N)")
                force = part.limit_target_force(force)
                if target is None and agent and (name == "act_on_contact" or
                                                 getattr(h, "initial_feed_from_part", False) is True):
                    target = part.hole_depth_mm
            goal = dict(method="guarded_insert", f_down=float(force), search_pattern=args.get("search", pattern))
            if agent:
                if "search_radius_mm" in args:
                    goal["radius_mm"] = float(args["search_radius_mm"])
                goal["align_deg"] = float(args.get("align_deg", min(ALIGN_DEG, h.port.m["max_tilt_deg"])))
            if target is not None:
                return dict(goal, z_target=float(target))
            # The station further limits travel by the measured support plane and jaw clearance.
            return dict(goal, travel_limit_mm=25.0)
        if name == "verify_bottom":
            # A previous feed can be intentionally partial. Its target is not a bore depth.
            expected = args.get("expected_depth_mm")
            return dict(method=name, **({} if expected is None else dict(expected_depth_mm=float(expected))))
        if name == "move_to_contact":
            axis = np.asarray(args.get("direction", [0, 0, -1]), dtype=float)
            if axis.shape != (3,) or not np.isfinite(axis).all() or not axis.any():
                raise ValueError("direction must be a nonzero base-frame vector")
            axis /= np.max(np.abs(axis))
            return dict(method="move_until_contact", axis=(axis / np.linalg.norm(axis)).tolist(),
                        speed=h.port.m.get("seek_mm_s", 1.), force_limit=1., max_dist=args["max_dist_mm"],
                        **(dict(datum=True) if args.get("datum") else {}))
        if name in ("recover_contact", "probe"):
            return dict(method="move_until_contact", force_limit=1.0, max_dist=args.get("max_dist_mm", 1.0))
        if name in LOCAL:
            from skills.decision_contact import ContactCycle

            self.cycle = ContactCycle(name, args)
            if getattr(s, "slow_rcm_sampling", False) is True and self.cycle.rotating:
                self.cycle.min_turn_steps = 6
            return dict(method=name, **args)
        if name in ("reference_wrench", "gripper", "field_check", "unload_contact"):
            return dict(method=name, **args)
        raise ValueError("No such objective")

    def validate(self, h, name, params, *, auto_tare=False):
        """Check only the selected operation against live station state."""
        s, p = self.session, h.port
        if name == "gripper" and params["opening"] == "close" and self.phase in ("confirmed", "authorized"):
            self.closing = h.sync()
        if name == "reference_wrench" and getattr(s, "event_driven", False):
            if s.possible_contact or s.contact_log.state is not None:
                raise ValueError("No tare in an active contact sequence.")
            if p.offset is not None and "hole" in h.geometry:
                rim = measured(h, "hole")[2]
                z = h.datum_height_mm()
                gap = 1000 * p.tcp()[2, 3] - (max(rim, z) if z is not None else rim)
                if gap <= h.tolerance:
                    raise ValueError("No verified clearance above the mouth for a fresh tare")
        if name == "grasp":
            measured(h, "peg")
        if name == "set_tip":
            if params["hand_to_tip_mm"] != tip_vector(s.tip_report, h.tolerance):
                raise ValueError("Changed tip observation")
        if name not in CONTACT and name != "unload_contact":
            return
        from src.safety.peg_readiness import peg_model_loaded, station_blockers
        from tools.contact.wrench import tare_delta

        if getattr(s, "peg_from_empty", False) is True:
            calibrated = p.profile == "jaka_static" and peg_model_loaded(p) and not station_blockers(p.m)
        else:
            calibrated = p.profile == "verified" and p.m.get("wrench_validation", {}).get("passed") is True
        error = "Contact requires verified payload, holdout, live wrench and free-space reference"
        if not calibrated or p.wrench_packets < 2 or p.fault or (p.reference is None and not auto_tare):
            raise ValueError(error)
        if s.task_skill == "peg_in_hole":
            measured(h, "hole")
            if not (h.geometry["hole"].get("radius_mm") or 0) > 0:
                raise ValueError("Incomplete measured contact region")
            if not h.holding or p.offset is None or not np.array_equal(p.offset, tip_vector(s.tip_report, h.tolerance)):
                raise ValueError("Need confirmed hold and active measured tip")
            if name in CONTACT:
                h.check_contact_force(name, params)
            if auto_tare and p.reference is None:
                # Use the original stationary sampler once, in free space, before any servo command.
                self.validate(h, "reference_wrench", {})
                self.auto_tare = h.dispatch("reference_wrench", (), {})
        if tare_delta(p, h.sync()) is None:
            raise ValueError(error)
        if s.task_skill == "peg_in_hole":
            if name == "guarded_insert" and self.args.get("state") == "entered":
                # A free stroke can also pass the mouth. The station checks actual depth and remaining travel.
                if s.contact_log.state is not None or s.contact_log.last_seek is not None:
                    params["resume"] = True
            if self.name == "recover_contact":
                params["max_dist"] = h.check_probe(**params, reacquire=True)
            if self.cycle:
                self.cycle.check(h, name, params)

    def execute_structured(self, episode, action):
        """One authorized dispatch. Start from live feedback and solve the actual path once."""
        from src.safety.motion_events import MotionWatch

        s, h = self.session, self.session.host
        p = h.port
        if not s.allow_motion or s.execution_mode != "agent" or self.plan_step is None:
            raise CallFailed("NotExecuted", "No authorized agent plan")
        episode.stop.check()
        p.guard()
        if self.cycle:
            name, params = self.cycle.parse(s.task_skill, action)
        else:
            params = action.copy()
            name = params.pop("method")
        self.phase = "authorized"
        if name in ("move_path", "goto"):
            self.watch = MotionWatch(h, episode.deadline)
        elif name != "gripper" or params["opening"] != "close":
            h.sync()
        self.validate(h, name, params, auto_tare=self.name in ("move_to_contact", "attempt_insertion"))
        episode.stop.check()
        p.guard()
        if episode._time_limit_reached():
            raise CallFailed("NotExecuted", "Task deadline reached")
        episode.robot_calls[name] = episode.robot_calls.get(name, 0) + 1
        h._resuming = params.pop("resume", False)
        h.motion_watch = self.watch
        self.started = True
        before = p.step
        try:
            self.completed = self.cycle.execute(h) if self.cycle else h.dispatch(name, (), params)
        except CallFailed as exc:
            if exc.kind == "NotExecuted" and p.step == before:
                self.started = False
            raise
        finally:
            h._resuming = False
            h.motion_watch = None
        self.phase = "returned"
        return self.feedback()

    def describe(self):
        return f"\n决策工具 {self.name}，仅本次有效。"

    def feedback(self):
        s, h = self.session, self.session.host
        if not self.started:
            return ""
        if self.name in RECORDED_CONTACT or self.name == "probe":
            # Reading a new image can invalidate the contact summary. It cannot
            # prove that the tip has left contact or authorize a new zero.
            if (self.name != "move_to_contact" or self.completed is None or self.completed["contacted"]
                    or self.completed.get("abort")):
                s.possible_contact = True
        elif self.name == "unload_contact" and (self.completed or {}).get("replan_required"):
            s.possible_contact = True
        elif self.name == "approach" and self.args["target"] == "raise" and getattr(self.completed, "reached", False):
            s.possible_contact = False
        elif (self.name in ("move_path", "rotate") and s.possible_contact
              and getattr(self.completed, "trajectory_completed", False)):
            # The prior contact label describes an old sample, not the next path.
            hole = h.geometry.get("hole")
            mouth = (hole or {}).get("center_mm")
            if mouth is not None:
                z = h.datum_height_mm()
                clearance_z = max(mouth[2], z) if z is not None else mouth[2]
                if h.port.tcp()[2, 3] * 1000 > clearance_z + h.tolerance:
                    s.possible_contact = False
        if self.name in {
            "grasp",
            "gripper",
            "activate_tip",
            "reference_wrench",
            "move_path",
            "move_to",
            "rotate",
            "approach",
            "change_view",
        }:
            s.contact_log.clear()
        if self.name == "grasp" or (self.name == "gripper" and not (self.closing and self.closing["holding"])):
            h.datum = None
            s.tip_report = None
            if self.name == "grasp" and self.completed and self.completed.get("holding"):
                s.tip_report = self.completed.get("tip")
        if self.name not in RECORDED_CONTACT:
            return ""
        if self.completed is None:
            s.contact_log.clear()
            return "\nExecution interrupted. No completed contact observation. Recheck actual state."
        try:
            state = s.contact_log.record(h, self.name, self.completed, self.cycle)
        except (KeyError, ValueError, IndexError, TypeError) as exc:
            s.contact_log.clear()
            return f"\nAction returned. Contact summary unavailable ({exc}). Verify physical state before any further action."
        s.rec.event(dict(kind="contact_evidence", turn=h.port.turn, evidence=state))
        if s.contact_log.rotation_trace is not None:
            s.rec._append(
                "rotation_windows.jsonl",
                dict(turn=h.port.turn, plan_step=self.plan_step, **s.contact_log.rotation_trace),
            )
        return "\nContact evidence before unload\n" + payload(state)


class DecisionEpisode(JakaEpisode):
    _single = False

    def __init__(self, session, settings, *args, **kwargs):
        # The last two RGB pairs share the rolling window with inspection overlays.
        limit = min(settings.images_max, 4)
        super().__init__(session, replace(settings, images_max=limit, images_low=limit), *args, **kwargs)

    def _progress_event(self, row):
        if row.get("kind") == "motion_locked":
            incident = row["incident"]
            self._console(f"[运动锁定] {incident['reason']}。会话仅可查阅历史记录。")
            if not incident.get("stop_confirmed"):
                self._console("未收到机械臂停止确认。")
        if row.get("kind") == "reply":
            self._single = len(row.get("calls") or []) == 1
        super()._progress_event(row)

    def _read(self, name, *args, **kwargs):
        self.robot_calls[name] = self.robot_calls.get(name, 0) + 1
        return self.session.dispatch(name, args, kwargs)

    def _attach(self, kind, image, caption):
        # The station keeps the full frame and fit overlay locally. Only the
        # event boundary below chooses what will enter the model's context.
        if self.session.scene_vision is None and not self.session.images_on_request:
            super()._attach(kind, image, caption)

    def inspection(self, image, meta):
        super()._attach("inspect", image, payload(meta))

    def visual_event(self, event, items, request):
        from tools.vision.scene_geometry import select_images

        s = self.session
        snap = s.snapshot()
        picks = select_images(s.scene_vision, event, items, request)
        dropped = self.conv.trim(retire_unpinned=True)
        if dropped:
            self.rec.event(dict(kind="pictures_dropped", numbers=dropped, total=self.conv.dropped))
        selected = []
        for frame, role, region in picks:
            image, mode = frame.picture(role, region)
            caption = f"{role} pair {frame.seq} @ {frame.stamps[role]:.4f}s, {mode}"
            super()._attach("scene", image, caption)
            selected.append(dict(camera=role, pair=frame.seq, mode=mode))
        self.rec.event(dict(kind="visual_feedback", event=event, turn=self.turns, selected=selected))
        info = dict(snap.summary(), sent=selected)
        if len({p["pair"] for p in selected}) > 1:
            prior = s.scene_vision.previous
            info["previous_pair"] = prior.seq
            info["tcp_delta_mm"] = np.subtract(snap.tcp_mm, prior.tcp_mm).round(3).tolist()
            info["elapsed_s"] = {k: snap.stamps[k] - prior.stamps[k] for k in snap.stamps}
        return info

    def _episode_over(self):
        # The controller's 'over' remains authoritative for *all* hardware calls.
        s = self.session
        if s.structured is None:
            return super()._episode_over()
        state = execution(s)
        if state.session_status == "active" and s.over:
            state.lock(s, s.over_text())
            self.conv.user(payload(dict(event="station_stop", **state.snapshot())))
        return state.session_status == "finished"

    def _request_stop(self):
        s = self.session
        return (s.structured is None or execution(s).session_status == "active") and s.over

    def _wrap_up(self):
        try:
            if self.session.structured is not None:
                state = execution(self.session)
                state.finish()
                self.rec.event(dict(kind="session_finished", end=self.end, **state.snapshot()))
        finally:
            super()._wrap_up()

    def _answer_inner(self, call):
        s = self.session
        if not self._single or self.finish is not None or not s.allow_motion or (s.structured is None and s.over):
            return "Rejected. Use a single named tool in an active episode."
        self.stop.check()
        if s.structured is not None and execution(s).session_status == "active" and s.over:
            execution(s).lock(s, s.over_text())
        if s.structured is None or execution(s).session_status == "active":
            s.controller.turn = self.turns
        elif call["function"]["name"] not in ("run_plan", "finish"):
            return "Read-only session"
        if s.event_driven and call["function"]["name"] == "run_plan":
            if s.structured is not None:
                from harness.structured_plan import StructuredPlan
                return StructuredPlan(self).run(call)
            from harness.event_plan import PlanRunner

            return PlanRunner(self).run(call)
        try:
            name, args, reason = unpack(call, self.tools)
            reason = SECRET.sub("[redacted]", reason)
            self.rec.event(dict(kind="decision", turn=self.turns, tool=name, reason=reason, params=args))
            self._console(reason)
            if name == "finish":
                self.finish = dict(status=args["status"], summary=reason)
                self.rec.event(dict(kind="finish", **self.finish))
                return s.finished_text()
        except (KeyError, ValueError, TypeError, OverflowError) as exc:
            return "Unavailable. No action executed. " + str(exc)[:350]
        return self._skill(name, args, reason)

    def _skill(self, name, args, reason, *, plan_step=None):
        s = self.session
        self.objective = None
        try:
            if name in ("get_scene_geometry", "inspect_view") and s.scene_vision is not None:
                s.host.sync()
                require_capture(s.cameras)
                return payload({"pair": s.snapshot().seq, "observation_only": True})
            if name == "observe":
                self._read("look", "all", grid=True)
                return f"{self._read('state')}\n" + payload(self._read("read_wrench"))
            if name == "locate":
                return payload(self._read("to_world", args["camera"], (args["u"], args["v"])))
            if name == "measure":
                target = args["target"]
                if target == "peg" and s.host.holding:
                    raise ValueError("Preserve the pickup measurement while held. Use estimate_tip.")
                s.host.geometry.pop(target, None)
                s.host.depth_report = None
                s.contact_log.clear()
                boxes = {k: args[k] for k in ("over_shoulder", "wrist")}
                obj = self._read("measure", target, method="circle", boxes=boxes)
                report = getattr(obj, "report", None)
                if not report or not report.get("accepted"):
                    s.host.geometry.pop(target, None)
                return payload(report or dict(accepted=False))
            if name == "estimate_tip":
                s.tip_report = None
                s.tip_report = self._read("estimate_tip")
                return payload(s.tip_report)
            if name in ("measure_insert_depth", "verify"):
                if name == "measure_insert_depth":
                    s.host.depth_report = None
                return payload(self._read(name))
            if name in ("get_contact_response", "evaluate_contact_state"):
                return payload(s.contact_log.query(name))
            if name == "act_on_contact" and args["state"] not in {"entered", "rim_blocked"}:
                return payload(
                    dict(
                        state=args["state"],
                        executed=False,
                        held_still=True,
                        evidence=s.contact_log.query("evaluate_contact_state"),
                    )
                )
            if self._time_limit_reached():
                return "No action executed. Task budget exhausted."
            if s.execution_mode != "agent" and not self.stop.interactive:
                return "No action executed. Interactive review is required in legacy mode."
            objective = self.objective = Objective(s, name, args)
            objective.plan_step = plan_step
            action = objective.proposal()
        except (CallFailed, KeyError, ValueError, TypeError, OverflowError) as exc:
            return "Unavailable. No action executed. " + str(exc)[:350]
        if s.execution_mode == "agent":
            return objective.execute_structured(self, action)
        s.review_pending = True
        text = review_action(self, reason, action, None, local=objective)
        if name in LOCAL and not objective.started:
            text += "\n" + payload(dict(executed=False, observation_available=False, reason="not_approved_or_invalid"))
        return text + objective.feedback()
