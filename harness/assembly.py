"""Opt-in direct tool menu. All physical proposals reuse JakaEpisode's reviewed path.

No code-generation tool, no simulation gains and no unreviewed hardware calls.
The normal station session and check mode remain unchanged.
"""

from __future__ import annotations

import json
import math

from harness.schema import ARG
from harness.kernel.host import CallFailed
from harness.operator_stop import JakaEpisode
from harness.review import _parse
from harness.session import JakaSession

NUM = dict(type="number")
CAM = dict(type="string", enum=["over_shoulder", "wrist"])
VEC = dict(type="array", items=NUM, minItems=3, maxItems=3)
BOX = dict(type="array", items=dict(type="integer"), minItems=4, maxItems=4)
PATTERN = {"insert": "straight", "search": "spiral", "wiggle": "wiggle"}


def menu(task, keep_held=False):
    base = {
        "observe": ("Fresh RGB pair, actual state and current wrist wrench.", {}),
        "locate": ("Read one current depth pixel in base metres.", dict(camera=CAM, u=NUM, v=NUM)),
        "move_to": (
            "Preview absolute free-space TCP xyz in base metres. Speed in m/s.",
            dict(xyz=VEC, speed=NUM),
        ),
        "rotate": (
            "Preview a free-space rotation at the active TCP. Absolute angles in degrees.",
            dict(roll=NUM, pitch=NUM, yaw=NUM),
        ),
        "execute_preview": (
            "Submit only the last unconsumed preview from the immediately preceding turn for review.",
            {},
        ),
        "reference_wrench": ("Propose a stationary free-space reference.", {}),
        "probe": (
            "Propose a guarded downward probe. N, mm, mm/s.",
            dict(force_limit=NUM, max_dist=NUM, speed=NUM),
        ),
        "field_check": (
            "Ask for one physical fact in Chinese. Never moves.",
            dict(condition=dict(type="string")),
        ),
        "finish": ("End the task with a verified status report and uncertainties.", {}),
    }
    if not keep_held:
        base["gripper"] = (
            "Propose a single jaw action.",
            dict(opening=dict(type="string", enum=["open", "close"])),
        )
    if task == "peg_in_hole":
        base.update(
            {
                "measure": (
                    "Measure a round peg TOP CAP only or the opening rim using two current full-image boxes [xmin,ymin,xmax,ymax].",
                    dict(target=dict(type="string", enum=["peg", "hole"]), over_shoulder=BOX, wrist=BOX),
                ),
                "estimate_tip": ("Inspect held round peg offsets.", {}),
                "set_tip": ("Review a measured hand-to-tip offset in mm.", dict(hand_to_tip_mm=VEC)),
                "measure_insert_depth": ("Measure the hole/depth from the two views.", {}),
                "verify": ("Inspect seating of a released peg.", {}),
            }
        )
        if not keep_held:
            base["grasp"] = ("Propose one calibrated peg pickup.", dict(lift_mm=NUM))
        for name, pattern in PATTERN.items():
            base[name] = (
                f"Propose protected round-peg insertion ({pattern}). Force in N, measured travel limit in mm.",
                dict(f_down=NUM, travel_limit_mm=NUM),
            )
    return [
        dict(
            type="function",
            function=dict(
                name=k,
                description=desc,
                parameters=dict(
                    type="object",
                    properties={**props, **ARG},
                    required=[*props, *ARG],
                    additionalProperties=False,
                ),
            ),
        )
        for k, (desc, props) in base.items()
    ]


def _valid(x, spec):
    if "enum" in spec:
        return x in spec["enum"]
    if spec["type"] == "array":
        return isinstance(x, list) and len(x) == spec["minItems"] and all(_valid(v, spec["items"]) for v in x)
    if spec["type"] == "string":
        return isinstance(x, str) and x.isprintable() and 0 < len(x.strip()) <= 240
    return (
        type(x) in ((int,) if spec["type"] == "integer" else (int, float))
        and -1e6 < x < 1e6
        and math.isfinite(x)
    )


def unpack(call, tools):
    name = call["function"]["name"]
    args = json.loads(call["function"]["arguments"])
    schema = {t["function"]["name"]: t["function"]["parameters"]["properties"] for t in tools}
    props = schema.get(name)
    if (
        not props
        or not isinstance(args, dict)
        or args.keys() != props.keys()
        or not all(_valid(v, props[k]) for k, v in args.items())
    ):
        raise ValueError("Tool unavailable or invalid parameters")
    reason = args.pop("evidence") + "。" + args.pop("intent")
    return name, args, reason


class SkillSession(JakaSession):
    def prompt_folder(self):
        return "jaka_assembly"

    def tools(self):
        return menu(self.task_skill, self.keep_held)

    def nudge_text(self):
        return "Choose one named tool with a short observation and objective. Use observe to recheck the station."

    def card(self, settings):
        text, meta = super().card(settings)
        return text, dict(meta, assembly_tools=True)


class SkillEpisode(JakaEpisode):
    _single = False

    def _progress_event(self, row):
        if row.get("kind") == "reply":
            self._single = len(row["calls"]) == 1
        super()._progress_event(row)

    def _answer_inner(self, call):
        s = self.session
        if not self._single or self.finish is not None or s.over or not s.allow_motion:
            return "Rejected. One tool per turn during an active episode."
        self.stop.check()
        s.controller.turn = self.turns
        try:
            name, args, reason = unpack(call, self.tools)
            self.rec.event(dict(kind="skill", turn=self.turns, tool=name, reason=reason))
            self._console(reason)

            def read(operation, /, *a, **kw):
                self.robot_calls[operation] = self.robot_calls.get(operation, 0) + 1
                return s.dispatch(operation, a, kw)

            if name == "observe":
                read("look", "all", grid=True)
                return f"{read('state')}\n{read('read_wrench')}"
            if name == "locate":
                return str(read("to_world", args["camera"], (args["u"], args["v"])))
            if name == "measure":
                target = args.pop("target")
                obj = read("measure", target, method="circle", boxes=args)
                return str(getattr(obj, "report", obj))[:6000]
            if name in ("estimate_tip", "measure_insert_depth", "verify"):
                return str(read(name))[:6000]
            if name in ("move_to", "rotate"):
                return "Preview only. " + str(read("goto", dry_run=True, **args))
            status = "done" if name == "finish" else "needs_operator"
            payload = dict(summary=reason, status=status)
            if name != "finish":
                method = {"execute_preview": "last_preview", "probe": "move_until_contact"}.get(name, name)
                if name in PATTERN:
                    method = "guarded_insert"
                    args["search_pattern"] = PATTERN[name]
                action = dict(method=method, **args)
                _parse(s.task_skill, action)
                payload["action"] = action
        except (KeyError, TypeError, ValueError, CallFailed) as error:
            return "Tool rejected or unavailable. Recheck before acting. " + str(error)[:300]
        # Pass the original tool id to the existing terminal workflow. Never dispatch writes here.
        return super()._answer_inner(dict(call, function=dict(name="finish", arguments=json.dumps(payload))))
