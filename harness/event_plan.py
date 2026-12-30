"""Event-driven execution of finite plans in the JAKA decision policy.

A plan conveys intent, never operator authorization. The existing terminal reviews
each physical objective. A new model request occurs only after returning an event.
"""

from __future__ import annotations

import json
import time

import numpy as np

from harness.schema import ARG
from harness.kernel.host import CallFailed
from harness.assembly import NUM, _valid
from harness.continuation import SECRET
from harness.decisions import RECORDED_CONTACT, choice, payload, tip_vector
from src.vision.capture import require_capture

XY = dict(type="array", items=NUM, minItems=2, maxItems=2)
READS = {"observe", "locate", "get_contact_response", "evaluate_contact_state", "verify",
         "get_scene_geometry", "inspect_view"}
CONTACT = RECORDED_CONTACT | {"probe"}
ENDPOINTS = {"move_path", "approach", "move_to", "rotate", "change_view"}
VIEWS = ("over_shoulder", "wrist")


def plan_tools(skills, *, scene=False):
    commands = []
    finish = None
    for entry in skills:
        f = entry["function"]
        name = f["name"]
        if name == "finish":
            finish = entry
            continue
        args = {k: v for k, v in f["parameters"]["properties"].items() if k not in ARG}
        fields = dict(skill=choice(name), **args)
        required = list(fields)
        if name == "measure":
            fields["on_failure_xy_mm"] = dict(
                XY,
                description="Optional preplanned horizontal free-space view shift in base mm. Once only, separately reviewed.",
            )
        commands.append(
            dict(
                type="object",
                description=f["description"],
                properties=fields,
                required=required,
                additionalProperties=False,
            )
        )
    commands.append(
        dict(
            type="object",
            properties=dict(skill=choice("change_view"), xy_mm=XY),
            required=["skill", "xy_mm"],
            additionalProperties=False,
            description="One reviewed horizontal observation move at unchanged height and orientation.",
        )
    )
    if scene:
        def visual_skill(name, description, **props):
            fields = dict(skill=choice(name), **props)
            commands.append(dict(type="object", description=description, properties=fields,
                                 required=list(fields), additionalProperties=False))

        visual_skill("get_scene_geometry", "Fresh paired local detection and diagnostic geometry only.")
        visual_skill("refine_geometry", "Remeasure the chosen visible candidate for the named target. "
                     "Use the ID in the scene, never a pixel guess.", target=choice("peg", "hole"),
                     anchor_id=dict(type="string"))
        visual_skill("inspect_view", "Request fresh RGB. Crops are for interpretation only.",
                     camera=choice("external", "wrist", "both"), region=choice("full", "peg", "hole"),
                     compare=choice("current", "previous"))
    fields = dict(
        roadmap=dict(type="string", description="Whole task and stopping conditions in Chinese."),
        steps=dict(type="array", minItems=1, maxItems=16, items=dict(anyOf=commands)),
        **ARG,
    )
    return [
        dict(
            type="function",
            function=dict(
                name="run_plan",
                description="Replace the old plan. Execute named objectives locally until a decision event. No pending commands survive an event.",
                parameters=dict(type="object", properties=fields, required=list(fields), additionalProperties=False),
            ),
        ),
        finish,
    ]


def parse_plan(call, tools):
    spec = tools[0]["function"]["parameters"]["properties"]
    args = json.loads(call["function"]["arguments"])
    if not isinstance(args, dict) or args.keys() != spec.keys():
        raise ValueError("Expected roadmap, steps, evidence and intent")
    for name in ("roadmap", *ARG):
        if not _valid(args[name], spec[name]):
            raise ValueError("Invalid plan description")
    steps = args["steps"]
    if not isinstance(steps, list) or not 1 <= len(steps) <= spec["steps"]["maxItems"]:
        raise ValueError("Invalid number of objectives")
    variants = {v["properties"]["skill"]["enum"][0]: v for v in spec["steps"]["items"]["anyOf"]}
    # Validate the entire suffix before any skill or review.
    for i, item in enumerate(steps):
        schema = variants.get(item.get("skill")) if isinstance(item, dict) else None
        if (
            not schema
            or not set(schema["required"]) <= item.keys() <= schema["properties"].keys()
            or not all(_valid(v, schema["properties"][k]) for k, v in item.items())
        ):
            raise ValueError(f"Invalid or disabled skill at step {i + 1}")
        if i + 1 < len(steps) and item["skill"] in READS | CONTACT | {"field_check", "gripper"}:
            raise ValueError(f"{item['skill']} is a decision boundary. End this segment there.")
    return (
        steps,
        SECRET.sub("[redacted]", args["roadmap"]),
        SECRET.sub("[redacted]", args["evidence"] + "。" + args["intent"]),
    )


def reproject_box(old, new, box):
    """Reacquire a static object in image space. Never produce a robot goal from rejected fits."""
    if old is new or (old.frame_id and old.frame_id == new.frame_id):
        return box
    left, top, right, bottom = box
    if not (0 <= left < right <= old.depth.shape[1] and 0 <= top < bottom <= old.depth.shape[0]):
        raise ValueError("Invalid image box")
    pixels = old.depth[top:bottom, left:right]
    valid = pixels[np.isfinite(pixels) & (pixels > 0)]
    if not valid.size:
        raise ValueError("No depth support for new image box")
    corners = np.array([[left, top], [left, bottom], [right, top], [right, bottom]])
    # Depth images carry optical Z, whereas Camera.rays returns unit directions.
    rays = old.camera.rays(corners)
    world = old.camera.position + rays * (np.median(valid) / (rays @ old.camera.axis))[:, None]
    projected, depth = new.camera.project(world)
    if np.any(depth <= 0) or not np.all(np.isfinite(projected)):
        raise ValueError("Target outside new camera")
    low = np.floor(projected.min(0) + 1e-6).astype(int)
    high = np.ceil(projected.max(0) - 1e-6).astype(int)
    if np.any(low < 0) or np.any(high > new.depth.shape[::-1]) or np.any(high <= low):
        raise ValueError("Projected crop leaves the image, need localization")
    return np.r_[low, high].tolist()


class PlanRunner:
    """Single-owner, stop-and-replan loop. No model worker has access to a moving controller."""

    def __init__(self, episode):
        self.ep = episode
        self.s = episode.session
        self.h = self.s.host
        self.rec = episode.rec
        self.items = []
        self.index = 0
        self.leg = 0
        self.feedback = ""
        self.scene = getattr(self.s, "scene_vision", None)
        self.image_request = None
        self.pending_view = getattr(self.s, "pending_view", None)
        if not hasattr(self.s, "measurements"):
            self.s.measurements = {}

    def _end(self, event, **extra):
        if self.pending_view:
            extra["target"] = self.pending_view
        data = dict(
            event=event,
            plan_turn=self.ep.turns,
            attempted_steps=self.items,
            discarded_steps=len(self.steps) - self.index,
            roadmap=self.roadmap,
            **extra,
        )
        if not self.s.over:
            try:
                data["actual_tcp"] = str(self.ep._read("state"))
                wrench = self.ep._read("read_wrench")
                data["wrench"] = {
                    k: wrench.get(k) for k in ("world", "tared", "active_tcp", "reference_valid", "frame", "units")
                }
            except (CallFailed, ValueError, KeyError) as exc:
                data["state_error"] = str(exc)[:300]
        if self.feedback:
            data["last_result"] = self.feedback.partition("\nContact evidence before unload\n")[0][:6500]
        if self.s.contact_log.state is not None:
            data["contact_evidence"] = self.s.contact_log.query("evaluate_contact_state")
        if self.scene is not None and not self.s.over:
            data["scene"] = self.ep.visual_event(event, self.items, self.image_request)
        self.rec.event(
            dict(
                kind="plan_event",
                turn=self.ep.turns,
                event=event,
                steps=self.leg,
                discarded_steps=data["discarded_steps"],
                **extra,
            )
        )
        self.ep._console(f"[计划事件] {event}，本地处理 {self.leg} 步，剩余计划已撤销。")
        return payload(data)

    def _do(self, skill, args):
        self.ep.stop.check()
        if self.s.over or self.ep._time_limit_reached():
            return "budget_or_station_stop"
        self.leg += 1
        if skill == "inspect_view":
            self.image_request = args
        start = time.monotonic()
        reason = f"{self.reason} · 本地第 {self.leg} 步 {skill}"
        self.feedback = self.ep._skill(skill, args, reason, plan_step=self.leg)
        obj = self.ep.objective
        item = dict(step=self.leg, skill=skill)
        if obj is not None:
            item["phase"] = obj.phase
            if obj.watch is not None and obj.watch.event:
                item["interruption"] = obj.watch.event
        self.items.append(item)
        self.rec.event(dict(kind="plan_step", turn=self.ep.turns, seconds=time.monotonic() - start, **item))
        if self.s.over:
            return "station_stop"
        if "interruption" in item:
            return item["interruption"]["cause"]
        if obj is not None and obj.phase not in ("returned", "checked"):
            return "review_" + (obj.phase or "unavailable")
        if self.feedback.startswith(("Unavailable.", "No action executed.")):
            return "unavailable"
        if skill in ENDPOINTS:
            if obj is None or not getattr(obj.completed, "trajectory_completed", getattr(obj.completed, "reached", False)):
                return "goal_not_reached"
            self.s.pending_view = None
            self.pending_view = None
        if skill == "grasp":
            result = obj.completed
            if (
                not result.get("holding")
                or not result.get("reached")
                or not result.get("visual_lift", {}).get("confirmed")
            ):
                return "check_grasp"
        if skill in ("estimate_tip", "grasp"):
            try:
                tip_vector(self.s.tip_report, self.h.tolerance)
            except (ValueError, TypeError, KeyError):
                return "tip_uncertain"
        if skill == "measure_insert_depth" and not (self.h.depth_report or {}).get("accepted"):
            return "depth_uncertain"
        if skill in CONTACT:
            return "contact_feedback"
        if skill in READS | {"field_check", "gripper"}:
            return "observation_ready"
        return None

    def _blocked_view(self):
        # A repeated same-pose request never silently becomes a robot move or
        # another paid perception loop. Wait for genuinely new field evidence.
        self.index -= 1
        event = self._do(
            "field_check", dict(condition=f"已确认 {self.pending_view} 附近遮挡或成像问题有变化，可重新采集双机画面。")
        )
        if event == "observation_ready" and self.ep.objective.field_confirmed:
            self.s.pending_view = self.pending_view = None
            self.ep._read("look", "all", grid=True)
            return self._end("scene_rechecked")
        return self._end(event or "view_change_required")

    def _refine(self, target, anchor_id):
        """Reacquire locally. Never move or promote a preview to a motion target."""
        self.h.sync()
        if self.s.possible_contact or self.s.contact_log.state is not None or (target == "peg" and self.h.holding):
            self.feedback = "Preserve the held peg and contact history. Use observation tools only."
            return "unavailable"
        self.h.geometry.pop(target, None)
        self.h.depth_report = None
        if not self.scene.current or not self.scene.current.find(target, anchor_id):
            self.feedback = "No paired match for that ID in the last observation."
            return "target_lost"
        for attempt in range(2):
            self.ep.stop.check()
            require_capture(self.s.cameras)
            snapshot = self.s.snapshot()
            row = snapshot.find(target, anchor_id)
            if row is None:
                self.feedback = "Target no longer matched across both cameras. Request a new view."
                return "target_lost"
            boxes = dict(over_shoulder=row["boxes"]["external"], wrist=row["boxes"]["wrist"])
            # Use exactly the same validation as an operator-provided ROI.
            result = self._measure(dict(target=target, **boxes), self.s.cameras.tracking_views(), anchor_id)
            if result != "view_change_required" or attempt or not any(
                "depth" in reason or "height" in reason for reason in row["issues"]
            ):
                return result
            self.rec.event(dict(kind="visual_retry", pair=snapshot.seq, anchor_id=anchor_id,
                                issues=row["issues"], turn=self.ep.turns))
            self.pending_view = self.s.pending_view = None

    def _measure(self, args, source=None, anchor_id=None):
        target = args["target"]
        if self.scene is not None and (self.s.possible_contact or self.s.contact_log.state is not None):
            self.feedback = "Keep the current reference and contact evidence. Use get_scene_geometry or inspect_view."
            return "unavailable"
        shift = args.pop("on_failure_xy_mm", None)
        if self.pending_view == target:
            if not shift:
                return "view_change_required"
            # A failed measurement at this pose cannot lead to another identical read.
            outcome = self._do("change_view", dict(xy_mm=shift))
            if outcome:
                return outcome
            shift = None
        for attempt in range(2):
            now = self.s.cameras.tracking_views()
            old = self.initial if source is None else source
            try:
                boxes = {cam: reproject_box(old[cam], now[cam], args[cam]) for cam in VIEWS}
            except ValueError as exc:
                self.h.geometry.pop(target, None)
                self.h.depth_report = None
                self.feedback = f"Supply fresh {target} boxes from the current pair. {exc}"
                return "new_boxes_required"
            outcome = self._do("measure", dict(target=target, **boxes))
            if outcome:
                return outcome
            report = self.h.geometry.get(target, {})
            self.items[-1].update(target=target, accepted=bool(report.get("accepted")))
            if anchor_id:
                self.items[-1].update(anchor_id=anchor_id, pair=self.s.cameras.seq, source="raw")
                measured = json.loads(self.feedback)
                if measured.get("issues"):
                    self.items[-1]["issues"] = measured["issues"]
                # The scene carries both fits and any rejection reasons. Keep the
                # full station measurement on disk without sending it twice.
                self.rec.event(dict(kind="scene_measurement", anchor_id=anchor_id,
                                    pair=self.s.cameras.seq, result=self.feedback))
                self.feedback = ""
            if report.get("accepted"):
                self.items[-1].update(center_mm=report["center_mm"], difference_mm=report.get("difference_mm"))
                alignment = getattr(self.s.cameras, "nominal_from_fitted", np.eye(4))
                center = alignment[:3, :3].T @ (np.asarray(report["center_mm"]) - 1000 * alignment[:3, 3])
                previous = self.s.measurements.get(target)
                if previous is not None:
                    shift_mm = float(np.linalg.norm(center - previous["center"]))
                    self.items[-1]["center_shift_mm"] = shift_mm
                    if shift_mm > self.h.tolerance:
                        self.h.geometry.pop(target, None)
                        self.s.measurements.pop(target, None)
                        return "target_changed"
                self.s.measurements[target] = dict(views=now, boxes=boxes, center=center,
                                                   step=self.h.port.step, anchor_id=anchor_id)
                return None
            if self.scene is not None and source is None and not self.s.possible_contact:
                # A box covering the shaft is recoverable when it uniquely encloses
                # a paired cap. Never switch to an object outside either supplied box.
                from tools.vision.scene_geometry import CAM, midpoint

                snap = self.s.snapshot()
                matches = [item for item in snap.targets if snap.find(target, item["id"]) is not None
                           and all(np.all(midpoint(box) >= boxes[CAM[role]][:2])
                                   and np.all(midpoint(box) < boxes[CAM[role]][2:])
                                   for role, box in item["boxes"].items())]
                if len(matches) == 1 and any(matches[0]["boxes"][role] != boxes[cam] for role, cam in CAM.items()):
                    return self._refine(target, matches[0]["id"])
            self.pending_view = self.s.pending_view = target
            if not shift or attempt:
                return "view_change_required"
            outcome = self._do("change_view", dict(xy_mm=shift))
            if outcome:
                return outcome
        return "view_change_required"

    def _checkpoint(self, skill, args):
        """Reacquire from rest after moving, before descent into the grasp or mouth."""
        if skill == "grasp":
            target = "peg"
        elif skill == "approach" and args.get("target") == "mouth":
            target = "hole"
        elif self.scene is not None and skill == "approach" and args.get("target") in ("above_peg", "above_hole"):
            target = args["target"].removeprefix("above_")
            tracked = self.s.measurements.get(target, {}).get("anchor_id")
            if tracked and self.scene.current.find(target, tracked) is None:
                # Do not use an old accepted center if a newer inspection lost this object.
                self.feedback = "The chosen target is no longer paired. Reacquire before approach."
                return "target_lost"
            return None
        else:
            return None
        previous = self.s.measurements.get(target)
        if previous is None or previous["step"] == self.h.port.step:
            return None
        if self.scene is not None and previous.get("anchor_id"):
            return self._refine(target, previous["anchor_id"])
        return self._measure(dict(target=target, **previous["boxes"]), previous["views"])

    def run(self, call):
        try:
            self.steps, self.roadmap, self.reason = parse_plan(call, self.ep.tools)
        except (ValueError, TypeError, KeyError, OverflowError) as exc:
            self.rec.event(dict(kind="plan_event", turn=self.ep.turns, event="invalid_plan", steps=0))
            return payload(dict(event="invalid_plan", executed=False, reason=str(exc)[:240]))
        self.ep._console(f"[行动计划] {self.roadmap}")
        self.initial = self.s.cameras.tracking_views()
        self.rec.event(
            dict(
                kind="decision",
                turn=self.ep.turns,
                tool="run_plan",
                reason=self.reason,
                roadmap=self.roadmap,
                skills=[s["skill"] for s in self.steps],
            )
        )
        for index, step in enumerate(self.steps, 1):
            self.index = index
            args = step.copy()
            skill = args.pop("skill")
            try:
                if self.pending_view and not (
                    skill in ("change_view", "field_check", "get_scene_geometry", "inspect_view")
                    or (skill == "measure" and args["target"] == self.pending_view and "on_failure_xy_mm" in args)
                ):
                    return self._blocked_view()
                event = self._checkpoint(skill, args)
                if event:
                    self.index -= 1
                    return self._end(event)
                if skill == "refine_geometry":
                    event = self._refine(**args)
                elif skill == "measure":
                    event = self._measure(args)
                else:
                    event = self._do(skill, args)
            except (CallFailed, ValueError, TypeError, KeyError, OverflowError) as exc:
                return self._end("recheck_actual_state", detail=str(exc)[:300])
            if event:
                return self._end(event)
        return self._end("segment_complete")
