"""Structured peg plans. Measurements never authorize or veto free motion."""

from __future__ import annotations

import json
import time

import cv2
import numpy as np
from src.common.safety import SafetyError
from src.common.telemetry import TelemetryError
from src.control.primitives import MotionStop
from src.vision.capture import ObservationUnavailable
from src.planning.tcp_path import waypoints

from harness.core.pose import rotation_of
from harness.schema import ARG
from harness.kernel.host import CallFailed, Stop
from harness.execution_state import execution
from harness.assembly import NUM, VEC, _valid
from harness.continuation import SECRET
from harness.decisions import CONTACT_STATES, choice, payload
from harness.event_plan import CONTACT, ENDPOINTS, PlanRunner
from harness.observation_policy import camera_status
from harness.observation_store import agent_receipt
from tools.contact.structured_feedback import compact_contact_receipt, contact_report, wrench_report
from tools.vision.vision_evidence import FEATURES

PROTECTION_ERRORS = (MotionStop, Stop, SafetyError, TelemetryError)
TOOL_ERRORS = (
    cv2.error,
    CallFailed,
    ValueError,
    KeyError,
    TypeError,
    OverflowError,
    OSError,
    RuntimeError,
    np.linalg.LinAlgError,
)
# Query names and physical operations available to the structured peg agent.
READS = {"locate", "get_contact_response", "inspect", "check_alignment", "measure_tip", "measure_alignment"}
SELECTIONS = {"set_tcp", "select_hole", "select_datum"}
TEXT = dict(type="string", minLength=1)
CAMERA = choice("over_shoulder", "wrist")
WAYPOINT = dict(anyOf=[
    VEC,
    dict(type="object", properties=dict(xyz_mm=VEC, rpy_deg=VEC),
         required=["xyz_mm", "rpy_deg"], additionalProperties=False),
])


def tools(skills, *, verify_bottom=True):
    """One ordered program of existing skills, plus the original reads/action form."""
    by_name = {item["function"]["name"]: item for item in skills}
    reads, actions = [], []

    def add(skill, description, optional=(), **args):
        fields = dict(skill=choice(skill), **args)
        group = reads if skill in ("locate", "get_contact_response") else actions
        group.append(dict(type="object", description=description, properties=fields,
                          required=[k for k in fields if k not in optional], additionalProperties=False))

    for name in ("gripper", "rotate", "reference_wrench", "probe_contact", "apply_correction", "get_contact_response"):
        if name in by_name:
            f = by_name[name]["function"]
            fields = {k: v for k, v in f["parameters"]["properties"].items() if k not in ARG}
            if name == "apply_correction":
                add(name, f["description"] + " Optional amount in mm (max 0.2) or mrad (max 10).",
                    ("amount",), **fields, amount=NUM)
            else:
                add(name, f["description"], **fields)
    add("move_to_contact", "Optional first touch. Nonzero base XYZ direction (default -Z), normalized locally. "
        "Auto-tare in free space if needed. Stop on contact or travel. "
        "datum=true records the rim Z candidate at touch without changing the active datum.",
        ("direction", "datum"), max_dist_mm=NUM, direction=VEC, datum=dict(type="boolean"))
    add("act_on_contact", "force_N limits forward feed against axial resistance. Without state: initial feed with local free-space tare. "
        "Initial tip height above the reference plane must be at most 6 mm. target_depth_mm is independent "
        "of nominal hole depth and subject to physical travel limits. Without an explicit target, the first feed "
        "uses bounded travel on hardware, or the declared depth for JAKA-FINEST circle when available. "
        "stop_observation reports measured window data. "
        "rim_blocked: spiral by default. entered: resume. unresolved_jam: recovery only, no feed parameters.",
        ("state", "target_depth_mm", "force_N", "search", "search_radius_mm", "align_deg"),
        state=choice("rim_blocked", "entered", "unresolved_jam"), target_depth_mm=NUM, force_N=NUM,
        search=choice("straight", "spiral", "wiggle"), search_radius_mm=NUM, align_deg=NUM)
    add("unload_contact", "Relieve contact in small steps using the measured reaction while maintaining grasp. "
        "No arguments required. Returns force_reduction_N (before minus after, possibly negative), "
        "force_after_N and status (completed, unchanged, partial, aborted, stopped).",
        ("mode",), mode=choice("axial", "lateral", "combined"))
    if verify_bottom:
        add("verify_bottom", "Optional measurement. Record two bounded downward touches with axial relief, "
            "then probe both ways along the horizontal projection of the jaw opening axis. An initial "
            "load at the threshold counts as the first touch. Keeps the grip. Returns measurements and "
            "execution status. Optional expected_depth_mm is a reference only.",
            ("expected_depth_mm",), expected_depth_mm=NUM)
    add("move_path", "P0 is live TCP. Give absolute base xyz in mm or xyz_mm with absolute RUA roll, pitch, yaw in rpy_deg.",
        via_1=WAYPOINT, via_2=WAYPOINT, target=WAYPOINT)
    add("locate", "With no arguments, capture candidates or reuse this plan's current post-action pair. "
        "A target or id fits the selected face on the latest or specified frame.",
        ("obs_id", "target", "id", "feature"), obs_id=TEXT, target=choice("peg", "hole"), id=TEXT,
        feature=choice(*FEATURES["peg"], "rim", "depth"))
    add("locate", "Read one registered depth pixel.", ("obs_id",), camera=CAMERA, obs_id=TEXT,
        pixel_xy=dict(type="array", items=dict(type="integer", minimum=0), minItems=2, maxItems=2))
    names = dict(type="array", items=TEXT, minItems=1, uniqueItems=True)
    add("inspect", "Request current RGB, optionally cropped. Supply obs_id to inspect an archived frame.",
        ("ids", "obs_id"), camera=CAMERA, obs_id=TEXT, ids=names)
    add("inspect", "Read archived public fields without new RGB.", result_id=TEXT, fields=names)
    add("measure_tip", "Measure the held tip. Returns a stored TCP candidate without activating it.",
        ("peg_id",), peg_id=TEXT)
    add("measure_alignment", "Read current geometry in the active frame. No new exposure or TCP change.",
        ("peg_id", "hole_id"), peg_id=TEXT, hole_id=TEXT)
    add("set_tcp", "Activate a stored measure_tip result for this grasp. Changes the motion origin.",
        measurement_id=TEXT)
    add("select_hole", "Activate a measured rim and its visual depth zero by result_id.", measurement_id=TEXT)
    add("select_datum", "Set the active hole depth zero from its rim or a stored datum touch by result_id.",
        measurement_id=TEXT)
    add("check_alignment", "verify: insertion observations. current and refresh alias measure_alignment and measure_tip.",
        ("mode", "peg_id", "hole_id"), mode=choice("current", "refresh", "verify"), peg_id=TEXT, hole_id=TEXT)
    annotation = dict(choice(*CONTACT_STATES), description="Optional agent assessment. No operation is implied.")
    props = dict(ARG, contact_state=annotation, steps=dict(type="array", minItems=1, items=dict(anyOf=reads + actions)),
                 reads=dict(type="array", minItems=1, items=dict(anyOf=reads)), action=dict(anyOf=actions))
    command = dict(name="run_plan", description="Use steps for ordered observations and actions. Return before a decision "
                   "that needs a new result. Legacy reads/action cannot be mixed with steps.",
                   parameters=dict(type="object", properties=props, required=list(ARG), additionalProperties=False))
    return [dict(type="function", function=command), by_name["finish"]]


def _value(x, spec):
    if "anyOf" in spec:
        return any(_value(x, option) for option in spec["anyOf"])
    if spec["type"] == "boolean":
        return type(x) is bool
    if spec["type"] == "object":
        fields = spec["properties"]
        return (isinstance(x, dict) and set(spec["required"]) <= x.keys() <= fields.keys()
                and all(_value(value, fields[key]) for key, value in x.items()))
    if spec.get("type") == "array":
        return (
            isinstance(x, list)
            and spec["minItems"] <= len(x) <= spec.get("maxItems", len(x))
            and all(_value(a, spec["items"]) for a in x)
            and (not spec.get("uniqueItems") or len(x) == len(set(x)))
        )
    if spec["type"] == "string" and "enum" not in spec:
        return isinstance(x, str) and bool(x.strip())
    return _valid(x, spec) and ("minimum" not in spec or x >= spec["minimum"])


def parse(call, schema, store):
    args = json.loads(call["function"]["arguments"])
    props = schema[0]["function"]["parameters"]["properties"]
    if not isinstance(args, dict):
        raise ValueError("invalid_plan_envelope")
    # Use the provider call ID and the revision the agent saw.
    if args.pop("task_id", store.task_id) != store.task_id:
        raise ValueError("foreign_task")
    rev = args.pop("based_on_rev", getattr(store, "sent_rev", store.rev))
    if type(rev) is not int or rev != store.rev:
        raise ValueError("stale_state_rev")
    plan_id = args.pop("plan_id", call.get("id") or f"{store.task_id}-plan-{len(store.plans) + 1}")
    if not _valid(plan_id, TEXT) or not all(_value(args.get(k), props[k]) for k in ("evidence", "intent")):
        raise ValueError("invalid_plan_envelope")
    if plan_id in store.plans:
        raise ValueError("duplicate_plan")
    if "contact_state" in args and not _value(args["contact_state"], props["contact_state"]):
        raise ValueError("invalid_contact_state")
    contact_state = args.pop("contact_state", None)
    ordered = "steps" in args
    if ordered:
        steps = args.pop("steps")
        if not isinstance(steps, list):
            raise ValueError("invalid_step_count")
        specs = [props["steps"]["items"]] * len(steps)
    else:
        steps = args.pop("reads", [])
        if not isinstance(steps, list):
            raise ValueError("invalid_step_count")
        specs = [props["reads"]["items"]] * len(steps)
        if "action" in args:
            steps.append(args.pop("action"))
            specs.append(props["action"])
    if args.keys() != {"evidence", "intent"} or not steps:
        raise ValueError("invalid_plan_envelope")
    # Reject malformed suffixes before sending even the first command.
    for i, (step, spec) in enumerate(zip(steps, specs, strict=True)):
        if not _value(step, spec):
            raise ValueError(f"invalid_step_{i + 1}")
        if step["skill"] in SELECTIONS and getattr(store.session, "offline_gateway", None) is None:
            # A decision can only name a candidate already issued before this plan.
            if step["measurement_id"] == "latest":
                raise ValueError("explicit_measurement_id_required")
            if step["measurement_id"] not in store.issued:
                raise ValueError("unissued_measurement_id")
        if step["skill"] == "move_to_contact" and (
            step["max_dist_mm"] <= 0 or ("direction" in step and not any(step["direction"]))
        ):
            raise ValueError(f"invalid_step_{i + 1}")
        if (step["skill"] == "act_on_contact" and step.get("state") == "unresolved_jam"
                and set(step) != {"skill", "state"}):
            raise ValueError(f"invalid_step_{i + 1}_recovery_has_no_feed_parameters")
    store.plans.add(plan_id)
    return dict(args, steps=steps, plan_id=plan_id, contact_state=contact_state)


def _rpy_deg(rotation):
    """Absolute RUA Rz(yaw) Ry(pitch) Rx(roll), without display rounding."""
    r = np.asarray(rotation)
    horizontal = np.hypot(r[0, 0], r[1, 0])
    pitch = np.arctan2(-r[2, 0], horizontal)
    # At gimbal lock either yaw or roll is free. Fix yaw to zero only there.
    yaw = np.arctan2(r[1, 0], r[0, 0]) if horizontal > np.finfo(float).eps else 0.
    # Removing yaw exposes [0, cos(roll), -sin(roll)] even near vertical.
    y = np.cos(yaw) * r[1] - np.sin(yaw) * r[0]
    return np.rad2deg([np.arctan2(-y[2], y[1]), pitch, yaw]).tolist()


def envelope(s, event, steps, discarded, reply=None, issues=(), *, last=None):
    v = s.structured
    store = v.store
    last = last or store.last
    state = execution(s)
    camera = camera_status(s)
    live = state.session_status == "active" and not s.over
    if live:
        camera.poll(s)
        state.camera(camera.paused)
    store.sent_rev = store.rev
    data = dict(
        event=event,
        task_id=store.task_id,
        state_rev=store.rev,
        reply_to=reply,
        goal=dict(instruction=s.instruction),
        workpiece=None if s.host.workpiece is None else s.host.workpiece.summary(),
        effective_contact_limits=s.host.effective_contact_limits(),
        state=v.state() if live else dict(archived=True),
        **state.snapshot(),
        motion_paused=state.motion_permission == "paused",
        camera_warning=camera.warning,
        attempted_steps=steps,
        discarded_steps=discarded,
        images=[],
        last_result=compact_contact_receipt(last) if steps else None,
        issues=list(issues),
        stats=vars(store.stats),
        actual_tcp=None,
        wrench=None,
    )
    if steps and last["skill"] == "locate" and "candidates" in last["data"]:
        # Candidates are already in state. The full list is available by result_id.
        data["last_result"] = dict(last, data=dict(obs_id=last["data"]["obs_id"]))
    if live:
        tcp = s.controller.tcp()
        data["actual_tcp"] = dict(
            xyz_mm=tcp[:3, 3] * 1000,
            rotation=tcp[:3, :3],
            rpy_deg=_rpy_deg(tcp[:3, :3]),
            origin="peg_tip" if s.controller.offset is not None else "jaw_center",
        )
        data["wrench"] = wrench_report(s.dispatch("read_wrench", (), {}))
        data["wrench"]["raw_scale_to_N_Nm"] = (getattr(s.controller, "fit", None) or {}).get("raw_unit_scale")
        if s.contact_log.state is not None:
            data["contact_evidence"] = s.contact_log.brief()
    return data


def brief(row, *, intermediate=False):
    entry = {k: row[k] for k in ("skill", "result_id", "status", "issues")}
    if row["skill"] == "locate":
        entry["data"] = {k: row["data"][k] for k in ("obs_id", "id", "target", "center_mm", "radius_mm", "source",
                         "xyz_mm", "hole_depth_mm", "support_z_mm", "candidate_ids", "historical", "confidence")
                         if k in row["data"]}
    elif intermediate:
        # Keep each step's own result even if later measurements or actions replace it.
        entry["data"] = dict(compact_contact_receipt(row)["data"])
        motion = row["data"].get("motion") or {}
        if motion:
            entry["data"]["stop_reason"] = motion.get("stop_reason")
    return entry


def _pose(tcp, origin):
    return dict(xyz_mm=tcp[:3, 3] * 1000, rpy_deg=_rpy_deg(tcp[:3, :3]),
                rotation=tcp[:3, :3].copy(), origin=origin)


def _goal(start, skill, args):
    if skill == "move_path":
        return waypoints(start, **args)[-1]
    goal = start.copy()
    goal[:3, :3] = rotation_of(**args)
    return goal


def _motion_receipt(port, goal, completed, started, reason):
    origin = "jaw_center" if port.offset is None else "peg_tip"
    done = getattr(completed, "trajectory_completed", getattr(completed, "reached", False))
    # The backend may refresh P0 immediately before solving the trajectory.
    if getattr(completed, "target_pose", None) is not None:
        goal = np.asarray(completed.target_pose)
    actual = np.asarray(completed.actual_pose) if getattr(completed, "actual_pose", None) is not None else port.tcp()
    return dict(
        execution=dict(started=started, trajectory_completed=bool(done and not reason), stop_reason=reason),
        target=_pose(goal, origin), actual=_pose(actual, origin),
        error=dict(position_mm=getattr(completed, "err_mm", None), rotation_deg=getattr(completed, "err_deg", None)),
    )


class StructuredPlan(PlanRunner):
    def _finish(self, event, issues=()):
        if self.life.session_status == "active" and self.s.over:
            return self._stopped(Stop(self.s.over_text()))
        live = self.life.session_status == "active"
        if live:
            self.v.reconcile()
        data = envelope(self.s, event, self.attempts, len(self.steps) - self.index, self.reply, issues,
                        last=self.last_receipt)
        data["observations"] = self.observations
        if self.annotation is not None:
            data["agent_contact_state"] = self.annotation
        if live:
            explicit = {(m["obs_id"], m["camera"]) for _, m in self.images if not m.get("automatic")}
            for image, meta in self.images:
                if meta.get("automatic") and (meta["obs_id"], meta["camera"]) in explicit:
                    continue
                try:
                    self.ep.inspection(image, meta)
                    data["images"].append(meta)
                except (cv2.error, ValueError, OSError) as exc:
                    data["issues"].append(f"image_unavailable: {str(exc)[:160]}")
        self.v.attachment = None
        self.rec.event(dict(kind="plan_event", turn=self.ep.turns, **data))
        self.ep._console(f"[计划事件] {event}")
        # Keep the full receipt for execution decisions and the local event log.
        data["last_result"] = agent_receipt(data["last_result"])
        data["attempted_steps"] = [agent_receipt(step) for step in data["attempted_steps"]]
        return payload(data)

    def _observe_after_motion(self, receipt, *, shared=None, failure=None):
        # The durable motion receipt precedes all camera work, even a guard fault.
        observation = dict(after_result_id=receipt["result_id"], available=False)
        obs = shared
        if failure is not None:
            observation.update(failure)
        elif obs is None:
            try:
                obs = self.v.capture()
            except PROTECTION_ERRORS:
                raise
            except ObservationUnavailable as exc:
                self.camera.observe(self.store.serial, exc.result)
                observation.update(exc.result.as_dict())
            except TOOL_ERRORS as exc:
                observation["warning"] = str(exc)[:180]
        if obs is not None:
            observation.update(available=True, obs_id=obs.id)
            if "time_s" in obs.meta:
                observation["time_s"] = obs.meta["time_s"]
            exposure = observation["exposure_s"] = {}
            for role, camera in (("external", "over_shoulder"), ("wrist", "wrist")):
                frame = obs.frames[role]
                exposure[camera] = frame["time_s"]
                self.images.append((frame["rgb"], dict(camera=camera, obs_id=obs.id, automatic=True)))
            # Detection may archive its own locate receipt. Leave the last explicit
            # action or query selected, including when processing the pair fails.
            last = self.store.last
            try:
                if not obs.detection:
                    try:
                        self.v.detect(obs)
                    except PROTECTION_ERRORS:
                        raise
                    except TOOL_ERRORS as exc:
                        observation["warning"] = str(exc)[:180]
                try:
                    observation["visual"] = dict(self.v.visual_evidence(obs), obs_id=obs.id)
                except PROTECTION_ERRORS:
                    raise
                except TOOL_ERRORS as exc:
                    observation["visual"] = dict(obs_id=obs.id, issues=[str(exc)[:180]])
            finally:
                self.store.last = last
        self.photo_serial = self.store.serial if obs is not None else None
        self.observations.append(observation)
        self.rec.event(dict(kind="automatic_observation", **observation))
        return "observation_ready" if observation["available"] else "observation_unavailable"

    def _query(self, skill, args):
        # A frame can be reused only in this plan, before the next action.
        obs = self.store.latest
        if skill == "inspect" and "camera" in args and "obs_id" not in args:
            # An earlier action or a failed exposure can leave an older pair in the archive.
            if obs is None or not self.v._current(obs) or obs.meta["holding"] != self.v.holding:
                raise ValueError("current_observation_unavailable")
        self.v.shared_observation = obs if self.photo_serial == self.store.serial else None
        try:
            return self.v.query(skill, args)
        finally:
            self.v.shared_observation = None

    def _execute(self, skill, args):
        v = self.v
        start = time.monotonic()
        public_skill, inputs = skill, args
        if skill == "act_on_contact":
            if "state" not in args:
                skill = "attempt_insertion"
            elif args["state"] == "unresolved_jam":
                skill, args = "recover_contact", {}
        prior_rev = self.s.contact_log.revision
        prior_samples = getattr(self.h, "contact_samples", None)
        try:
            event = self._do(skill, args)
        finally:
            obj = self.ep.objective
            if obj and obj.started:
                v.verification = None
                if skill not in CONTACT and skill != "unload_contact":
                    v.target_depth = None
                if obj.completed is None:
                    if skill in CONTACT and getattr(self.h, "contact_samples", None) is not prior_samples:
                        # A force stop cannot certify free space.
                        self.s.possible_contact = True
                    if not self.s.over:
                        self.s.contact_log.clear()
                        v.history_ref = None
                # A past insertion remains in the archive and contact log. A later
                # physical action cannot reuse it as a current completion result.
                if skill not in ("attempt_insertion", "act_on_contact", "verify_bottom") or obj.completed is None:
                    self.h.insert_geometry = None
                    if skill not in CONTACT:
                        self.h.insertion = None
            elif obj and obj.auto_tare is not None:
                # A rejected command must not install its own reference for a later action.
                self.h.port.reference = self.h.port.tare_info = None
        ran = bool(obj and obj.started)
        phase = obj.phase if obj else None
        completed = obj.completed if obj else None
        stopped = event and event not in ("observation_ready", "contact_feedback")
        status = ("interrupted" if ran else "blocked") if stopped else "ok"
        issues = [event] if stopped else []
        data = dict(phase=phase, started=ran, completion=event)
        local = dict(result=completed, feedback=self.feedback)
        if isinstance(completed, dict) and "status_10004" in completed:
            data["status_10004"] = completed["status_10004"]
        if ran and obj.auto_tare is not None:
            data["auto_tare"] = True
            local["auto_tare"] = obj.auto_tare
        if ran:
            self.store.bump("action_" + skill)
            if isinstance(completed, dict):
                for key in ("end_policy", "replan_required"):
                    if key in completed:
                        data[key] = completed[key]
            if skill == "unload_contact" and completed:
                data.update(completed)
                if completed.get("abort"):
                    status = "partial"
                    issues.append(completed["abort"]["reason"])
                elif (completed.get("unload") or {}).get("status") == "partial":
                    status = "partial"
                    if completed["unload"].get("reason"):
                        issues.append(completed["unload"]["reason"])
            if skill in CONTACT:
                if completed and "bottom" in completed:
                    data["bottom"] = completed["bottom"]
                    if not completed.get("abort") and completed["reason"] != "completed":
                        status = "partial"
                        issues.append(completed["reason"])
                if completed and "unload" in completed:
                    data["unload"] = completed["unload"]
                if skill in ("act_on_contact", "attempt_insertion"):
                    v.target_depth = (completed.get("force_trace_summary") or {}).get("target_depth_mm") if completed else None
                    data["target_insert_depth_mm"] = v.target_depth
                log = self.s.contact_log
                if log.revision != prior_rev and (log.state or log.last_seek):
                    local["samples"] = self.h.contact_samples
                    v.history_ref = None
                    if log.last_seek:
                        data.update(log.last_seek)
                    if log.state:
                        v.history_ref = f"{self.store.task_id}-contact-{log.revision}"
                        data.update(contact_report(self.h, log, v.history_ref, obj.cycle, completed))
                    if skill == "probe_contact" and data.get("validity") != "paired" and not completed.get("abort"):
                        status = "partial" if data.get("executed") else "blocked"
                        issues.append(data.get("stop_reason") or "probe_not_comparable")
                else:
                    v.history_ref = None
                    issues.append("no_new_contact_evidence")
                    status = "interrupted" if stopped else "partial"
                    if v.grasp and (completed is None or not self.h.holding):
                        v.invalidate("peg", "contact_uncertain")
                if completed and completed.get("abort"):
                    # A first-packet limit can precede any usable contact history.
                    status = "partial"
                    issues.append(completed["abort"]["reason"])
                    count = log.aborts if log.revision != prior_rev else None
                    data["abort"] = dict(completed["abort"], consecutive=count)
            elif skill == "gripper" and not stopped:
                v.after_gripper(obj.closing)
                data.update(holding=v.holding, opening=args["opening"])
            if event is None:
                event = data["completion"] = "action_complete"
            if skill not in CONTACT and self.s.contact_log.state is None:
                v.history_ref = None
        if skill in ENDPOINTS and not self.s.over:
            data = _motion_receipt(self.h.port, self.goal, completed, ran, event if stopped else None)
        if skill == "probe_contact" and "legs" not in data:
            data.update(
                executed=False if not ran else None, observation_available=False, legs=[], stop_reason=event
            )
        if stopped:
            data["detail"] = self.feedback[:450]
            if not ran:
                data["executed"] = False
            if ran and skill in CONTACT and getattr(self.h, "contact_samples", None) is not prior_samples:
                local["samples"] = self.h.contact_samples
        receipt = self.store.put(
            public_skill, status, data, issues, local=local, inputs=inputs, seconds=time.monotonic() - start
        )
        if public_skill == "move_to_contact" and inputs.get("datum") and completed:
            v.record_datum(receipt, completed)
        return receipt, event

    def run(self, call):
        self.v = self.s.structured
        self.store = self.v.store
        self.reply = None
        self.attempts = []
        self.steps = []
        self.images = []
        self.observations = []
        self.photo_serial = None
        self.last_receipt = None
        self.annotation = None
        self.life = execution(self.s)
        self.camera = camera_status(self.s)
        self.v.attachment = None
        try:
            return self._run(call)
        except PROTECTION_ERRORS as exc:
            return self._stopped(exc)

    def _stopped(self, exc):
        # Never infer a completed stop from a command or a missing feedback packet.
        result = getattr(exc, "result", None) or {}
        if result.get("abort"):
            self.life.action_status = "aborted"
        self.life.lock(self.s, exc)
        if self.index > len(self.attempts):
            step = self.steps[self.index - 1].copy()
            skill = step.pop("skill")
            obj = self.ep.objective
            data = dict(started=bool(obj and obj.started), stop_reason=str(exc)[:240])
            for key in ("unload", "abort", "end_policy", "replan_required"):
                if key in result:
                    data[key] = result[key]
            local = dict(result=result)
            if skill in CONTACT and data["started"]:
                local["samples"] = getattr(self.h, "contact_samples", None)
            self.last_receipt = self.store.put(skill, "interrupted", data, ["station_stop"],
                                               local=local, inputs=step)
            self.attempts.append(brief(self.last_receipt, intermediate=self.index < len(self.steps)))
        return self._finish("station_stop", [str(exc)[:240]])

    def _archive_only(self):
        # No reconciliation, camera, live TCP, wrench or contact callbacks after a latch.
        if any(step["skill"] != "inspect" or "result_id" not in step for step in self.steps):
            return self._finish("motion_locked", ["read_only"])
        for i, step in enumerate(self.steps, 1):
            self.ep.stop.check()
            if self.ep._time_limit_reached():
                return self._finish("budget_or_station_stop")
            self.index = i
            args = dict(result_id=step["result_id"], fields=step["fields"])
            try:
                data = self.store.read(args["result_id"], args["fields"])
                receipt = self.store.put("inspect", "ok", data, inputs=args)
            except (ValueError, OSError, KeyError) as exc:
                receipt = self.store.put("inspect", "failed", {}, [str(exc)[:160]], inputs=args)
            self.last_receipt = receipt
            self.attempts.append(brief(receipt, intermediate=i < len(self.steps)))
        return self._finish("archive_read")

    def _run(self, call):
        if self.life.session_status == "active":
            if self.s.over:
                return self._stopped(Stop(self.s.over_text()))
            self.v.reconcile()
        try:
            plan = parse(call, self.ep.tools, self.store)
        except (TypeError, ValueError, KeyError, OverflowError) as exc:
            return self._finish("invalid_plan", [str(exc)[:160]])
        self.steps = plan["steps"]
        self.reply = plan["plan_id"]
        self.annotation = plan["contact_state"]
        self.reason = SECRET.sub("[redacted]", plan["evidence"] + "。" + plan["intent"])
        self.rec.event(
            dict(
                kind="decision",
                turn=self.ep.turns,
                tool="run_plan",
                plan_id=self.reply,
                intent=SECRET.sub("[redacted]", plan["intent"]),
                skills=[x["skill"] for x in self.steps],
                agent_contact_state=self.annotation,
            )
        )
        self.ep._console("[行动计划] " + SECRET.sub("[redacted]", plan["intent"]))
        if self.life.session_status != "active":
            return self._archive_only()
        pending_photo = None
        self.camera.poll(self.s)
        # Recovery always yields to the agent before dispatching another plan.
        paused = self.camera.paused
        expected_tcp = self.v.tcp_key()
        original_offset = expected_tcp[1]
        event = None
        pause = None
        for i, step in enumerate(self.steps, 1):
            self.index = i
            args = step.copy()
            skill = args.pop("skill")
            self.ep.stop.check()
            if self.s.over or self.ep._time_limit_reached():
                self.index -= 1
                return self._finish("budget_or_station_stop")
            started = time.monotonic()
            self.ep.objective = None
            self.goal = None
            before_capture = self.store.serial
            try:
                self.v.reconcile()
                self.camera.poll(self.s)
                paused |= self.camera.paused
                if skill not in READS:
                    stale = self.v.tcp_key() != expected_tcp
                    moved_origin = skill in ENDPOINTS and expected_tcp[1] != original_offset
                    if skill not in SELECTIONS and paused:
                        pause = "motion_paused"
                    if pause or stale or moved_origin:
                        self.index -= 1
                        return self._finish(pause or "tcp_changed")
                if skill in READS or skill in SELECTIONS:
                    receipt = self._query(skill, args)
                    event = None
                    if skill == "inspect" and self.v.attachment is not None:
                        self.images.append(self.v.attachment)
                        self.v.attachment = None
                        event = "inspection_ready"
                    elif skill in ("check_alignment", "measure_alignment", "measure_tip"):
                        event = "alignment_observed"
                        if args.get("mode") == "verify":
                            event = "insertion_observed"
                            self.v.verification = dict(result_id=receipt["result_id"], **receipt["data"])
                else:
                    self.photo_serial = None
                    self.life.action_status = "running"
                    if skill == "move_to_contact" and args.get("datum"):
                        self.v.latest_datum_id = None
                    if skill in ENDPOINTS:
                        self.goal = _goal(self.h.port.tcp(), skill, args)
                    receipt, event = self._execute(skill, args)
            except PROTECTION_ERRORS:
                raise
            except TOOL_ERRORS as exc:
                if self.s.over:
                    raise Stop(self.s.over_text()) from exc
                ran = self.ep.objective is not None and self.ep.objective.started
                status = "interrupted" if ran else "failed" if skill in READS else "blocked"
                failed = dict(executed=False if not ran else None)
                if isinstance(exc, ObservationUnavailable):
                    self.camera.observe(self.store.serial, exc.result)
                    failed.update(exc.result.as_dict())
                if self.goal is not None and not self.s.over:
                    failed = _motion_receipt(self.h.port, self.goal, None, ran, str(exc)[:160])
                if skill == "probe_contact":
                    failed.update(observation_available=False, legs=[], stop_reason=str(exc)[:160])
                receipt = self.store.put(
                    skill, status, failed, [str(exc)[:240]], inputs=args, seconds=time.monotonic() - started
                )
                event = "recheck_actual_state" if ran else "tcp_changed" if self.v.tcp_key() != expected_tcp else None
            # An explicit query can reuse a detection archived by an automatic observation.
            self.last_receipt = self.store.last = receipt
            if skill not in READS and skill not in SELECTIONS:
                self.life.resolved(receipt)
            self.attempts.append(brief(receipt, intermediate=i < len(self.steps)))
            if self.s.over:
                return self._finish("station_stop")
            self.camera.poll(self.s)
            paused |= self.camera.paused
            if pending_photo is not None and not self.s.over:
                if self.store.serial > before_capture:
                    self._observe_after_motion(pending_photo, shared=self.store.latest)
                elif receipt["data"].get("available") is False or self.v.capture_error:
                    failure = dict(warning=self.v.capture_error)
                    failure.update({k: v for k, v in receipt["data"].items()
                                    if k in ("reason", "waited_s", "missing_roles", "frame_age_s", "detail")})
                    self._observe_after_motion(pending_photo, failure=failure)
                else:
                    self._observe_after_motion(pending_photo)
                pending_photo = None
            data = receipt["data"]
            endpoint = skill in ENDPOINTS and receipt["status"] == "ok"
            executed = data.get("executed", (data.get("motion") or {}).get("executed"))
            acted = (skill in CONTACT | {"gripper", "unload_contact"} and data.get("started")
                     and receipt["status"] in ("ok", "partial")
                     and (executed is not False or data.get("abort")))
            if (endpoint or acted) and not self.s.over and self.ep.s.auto_capture:
                # Keep each grasp/contact boundary. Only adjacent free paths coalesce.
                nxt = self.steps[i] if i < len(self.steps) else {}
                can_continue = (receipt["status"] == "ok" and not
                                (skill == "gripper" and args["opening"] == "close" and not data["holding"]))
                if can_continue and (nxt == {"skill": "locate"} or nxt.get("skill") == "measure_tip"
                                     or (nxt.get("skill") == "check_alignment" and nxt.get("mode") == "refresh")):
                    pending_photo = receipt
                elif not endpoint or nxt.get("skill") not in ENDPOINTS:
                    photo_event = self._observe_after_motion(receipt)
                    if endpoint:
                        event = photo_event
                self.camera.poll(self.s)
                paused |= self.camera.paused
            if self.s.over:
                return self._finish("station_stop")
            if event in ("recheck_actual_state", "tcp_changed"):
                return self._finish(event)
            data = receipt["data"]
            if skill not in READS and receipt["status"] != "ok":
                if skill in CONTACT and data.get("history_ref"):
                    # A partial probe can still be inspected, but cannot trigger another action.
                    pause = "contact_feedback"
                    continue
                return self._finish(event or "blocked")
            if data.get("replan_required"):
                pause = "contact_feedback"
            if skill == "set_tcp":
                expected_tcp = self.v.tcp_key()
            elif skill == "gripper":
                if args["opening"] == "close" and not data["holding"] and i < len(self.steps):
                    return self._finish("grasp_not_confirmed")
                expected_tcp = self.v.tcp_key()
            elif skill in CONTACT:
                motion = data.get("motion") or {}
                # Queue control uses the execution result, never a projected measurement.
                result = self.ep.objective.completed if self.ep.objective else None
                trace = (result or {}).get("force_trace_summary") or {}
                reason = trace.get("reason") or (result or {}).get("reason")
                if (data.get("result") in ("no_contact", "aborted") or motion.get("contacted") is False
                        or motion.get("executed") is False or (reason and reason not in ("returned", "seated", "completed"))):
                    pause = "contact_feedback"
        return self._finish(pause or ("motion_paused" if self.camera.paused else event) or "segment_complete")
