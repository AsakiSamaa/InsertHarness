"""Run a task conversation, dispatch local tools and record results."""

from __future__ import annotations

import json
import math
import os
import time
import traceback
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import numpy as np

from harness import __version__
from harness.kernel.host import Kernel
from harness.runtime import card as cards
from harness.runtime.conversation import Conversation
from harness.runtime.llm import AnthropicGateway, Gateway, GatewayError
from harness.runtime.records import Records
from harness.runtime.session import Session

#: Longest tool result kept in the conversation (characters); the middle of a longer one is cut.
TOOL_TEXT_MAX = 16_000
#: Pictures one turn may add (the latest are kept).
PICTURES_PER_TURN = 8

TOOLS = [
    {"type": "function", "function": {
        "name": "python",
        "description": ("Run Python code in your persistent session (`robot`, `np` and `math` are defined; "
                        "variables stay between calls). Returns what the code printed, the value of a final "
                        "expression, and any error. Pictures from robot.look() follow the result."),
        "parameters": {"type": "object", "properties": {
            "code": {"type": "string", "description": "Python code to run."}},
            "required": ["code"]}}},
    {"type": "function", "function": {
        "name": "finish",
        "description": ("End the episode now; the scene is judged as it is. The episode ends by itself the moment "
                        "the task is complete, so only call this when nothing you can still do would raise the "
                        "score."),
        "parameters": {"type": "object", "properties": {
            "status": {"type": "string", "enum": ["no_budget", "stuck", "keep_partial"],
                       "description": ("no_budget: what is left cannot cover another attempt; stuck: no way "
                                       "forward; keep_partial: more attempts would risk the partial result.")},
            "summary": {"type": "string", "description": "What was achieved and what is missing."}},
            "required": ["status", "summary"]}}},
]

NUDGE = ("The episode is still running, so the task is not complete yet (it ends by itself the moment it is). "
         "Continue with the python tool; call finish only if nothing you can still do would raise the score.")


@dataclass
class Settings:
    #: "openai" (chat completions) or "anthropic" (Messages API, for Claude)
    api: str = "openai"
    api_base: str = "https://api.example.com/v1"
    api_proxy: str = ""
    responses: bool = False
    api_key_file: str = "~/.config/rua_harness/api-key"
    #: a private CA for the gateway's certificate (empty: the usual ones)
    ca_file: str = ""
    model: str = "gpt-6-astra"
    reasoning_effort: str = "high"
    #: Anthropic only: what the thinking blocks show ("summarized" or "omitted")
    thinking_display: str = "summarized"
    max_tokens: int = 8192
    skills: bool = False
    ladder: bool = True
    #: Zero disables the corresponding episode limit. Request and cell timeouts are independent.
    max_turns: int = 100
    budget_s: float = 5400.0
    nudges: int = 3
    #: the picture window (runtime/conversation.py): at most images_max pictures and images_bytes_max bytes of
    #: data URIs (as sent) per request; beyond either the oldest go, down to images_low and 70% of the bytes
    images_max: int = 90
    images_low: int = 60
    images_bytes_max: int = 10_000_000
    jpeg_quality: int = 90
    auto_capture: bool = True
    cell_cpu_s: float = 120.0
    cell_idle_s: float = 150.0
    cell_total_s: float = 1800.0
    sam3_url: str = ""
    depth: bool = False
    request_timeout_s: float = 900.0
    #: stream the replies (the gateway allows each user only a few non-streaming requests a minute)
    stream: bool = True
    #: only for a self-hosted Qwen on vLLM (api openai): send each reply's reasoning back with it in the
    #: history (a "reasoning" key, which vLLM hands to the chat template as reasoning_content), as a model
    #: trained on whole conversations with their thinking expects.  Off by default; keep it off for
    #: gpt-6-astra and other hosted models (only short reasoning titles, unused; a gateway may refuse the key).
    history_reasoning: bool = False
    motion: str = "v1"
    #: a file of cells to run instead of asking the model (see runtime/script.py); {task}, {seed} and
    #: {layout} in the path are filled in per episode
    script: str = ""

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> Settings:
        """deploy.yml values, overridden by RUA_HARNESS_<NAME> environment variables."""
        out = cls()
        for f in fields(cls):
            value = cfg.get(f.name, getattr(out, f.name))
            env = os.environ.get("RUA_HARNESS_" + f.name.upper())
            if env is not None:
                value = env
            if value is None:
                continue
            kind = type(getattr(out, f.name))
            if kind is bool and isinstance(value, str):
                value = value.strip().lower() in ("1", "true", "yes", "on")
            setattr(out, f.name, kind(value))
        return out

    def api_key(self) -> str:
        path = Path(self.api_key_file).expanduser() if self.api_key_file else None
        if path is not None and path.exists():
            return path.read_text().strip()
        key = os.environ.get("OPENAI_API_KEY", "").strip()
        if not key:
            raise RuntimeError(f"no API key: {path} does not exist and OPENAI_API_KEY is not set")
        return key


class Episode:
    def __init__(self, session: Session, settings: Settings, result_dir: Path):
        self.session = session
        self.info = session.info
        self.s = settings
        self.rec = Records(result_dir, session.info, name=session.record_name())
        self.t0 = time.monotonic()
        self.t_agent = self.t0
        self.open_s: float | None = None
        self.deadline = self.t0 + session.deadline_budgets * self._time_budget_s
        self.tools: list[dict] = []
        self.conv: Conversation | None = None
        self.gateway: Gateway | None = None
        self.kernel: Kernel | None = None
        self.turn_pictures: list = []
        self.turns = 0
        self.cells = 0
        self.tokens = {"prompt": 0, "completion": 0, "cached": 0, "reasoning": 0}
        self.robot_calls: dict[str, int] = {}
        self.end = "unknown"
        self.finish: dict[str, str] | None = None
        self.errors: list[str] = []
        self.used: dict[str, Any] = {}

    @property
    def _time_budget_s(self) -> float:
        # Keep zero in the JSON settings and use a numeric deadline for gateway requests.
        return self.s.budget_s or math.inf

    def _turn_limit_reached(self) -> bool:
        return self.s.max_turns != 0 and self.turns >= self.s.max_turns

    def _time_limit_reached(self) -> bool:
        return time.monotonic() >= self.deadline or self._agent_seconds() >= self._time_budget_s

    # -- the whole episode -----------------------------------------------------------------------
    def run(self) -> None:
        try:
            self._setup()
            self._loop()
        except Exception as exc:  # noqa: BLE001 - recorded; the scene is judged as it stands
            self.end = "error"
            self.errors.append(f"{type(exc).__name__}: {exc}")
            self.rec.event({"kind": "error", "traceback": traceback.format_exc()})
        finally:
            self._wrap_up()

    def _setup(self) -> None:
        session, s = self.session, self.s
        session.open(s, self.rec, self._attach)
        self.t_agent = time.monotonic()
        self.open_s = round(self.t_agent - self.t0, 1)
        self.deadline = self.t_agent + session.deadline_budgets * self._time_budget_s
        self.tools = session.tools()
        self.conv = Conversation(cards.system_prompt(session.prompt_folder(), variant=session.prompt_variant()),
                                 images_max=s.images_max, images_low=s.images_low,
                                 bytes_max=s.images_bytes_max, quality=s.jpeg_quality)
        if getattr(session, "offline_gateway", None) is not None:
            self.gateway = session.offline_gateway
        elif s.script:
            from harness.runtime.script import ScriptGateway

            self.gateway = ScriptGateway(s.script.format(**session.labels()), log=self.rec.event)
        elif s.api == "anthropic":
            self.gateway = AnthropicGateway(s.api_base, s.api_key(), s.model, display=s.thinking_display,
                                            reasoning_effort=s.reasoning_effort, max_tokens=s.max_tokens,
                                            request_timeout_s=s.request_timeout_s, stream=s.stream, log=self.rec.event,
                                            ca_file=s.ca_file or None)
        elif s.api == "openai":
            gateway_type = Gateway
            if s.responses:
                from harness.runtime.responses import ResponsesGateway
                gateway_type = ResponsesGateway
            self.gateway = gateway_type(s.api_base, s.api_key(), s.model, reasoning_effort=s.reasoning_effort,
                                   max_tokens=s.max_tokens, request_timeout_s=s.request_timeout_s, stream=s.stream,
                                   log=self.rec.event, ca_file=s.ca_file or None, proxy=s.api_proxy or None)
        else:
            raise ValueError(f"unknown api {s.api!r}: use openai or anthropic")
        if getattr(session, "uses_kernel", True):
            self.kernel = Kernel(self.rec.workspace, session.dispatch, cpu_s=s.cell_cpu_s, idle_s=s.cell_idle_s,
                                 total_s=s.cell_total_s, proxy=session.proxy, log=self.rec.event,
                                 timing=session.timing)
            self.kernel.start()
        elif any(t.get("function", {}).get("name") == "python" for t in self.tools):
            raise ValueError("A direct tool session cannot advertise a Python kernel")
        elif s.api == "openai" and not s.script:
            self.gateway.single_tool = True
        if getattr(session, "images_on_request", False) is True:
            self.gateway.images_on_request = True
            # Structured plans may return multiple synchronized camera pairs.
            # Only images from this turn may cross the gateway.
            if getattr(session, "structured", None) is not None:
                self.gateway.max_new_images = PICTURES_PER_TURN
        text, self.used = session.card(s)
        if s.max_turns and s.budget_s:
            text += (f"\nYou have up to {s.max_turns} replies and {s.budget_s / 60:.0f} minutes for this episode; "
                     f"{session.timing_note()}\n")
        else:
            replies = f"up to {s.max_turns} replies" if s.max_turns else "unlimited replies"
            duration = f"a time limit of {s.budget_s:g} seconds" if s.budget_s else "no time limit"
            text += f"\nYou have {replies} and {duration} for this episode. {session.timing_note()}\n"
        pin_start = getattr(session, "pin_start", True)
        pictures = [self._keep(self.conv.picture(image, f"{cam} at the start", pinned=pin_start, kind=f"start_{cam}"))
                    for cam, image in session.start_pictures()]
        self.conv.user(text, pictures)
        self.rec.write_text("prompt.md", self.conv.messages[0]["content"] + "\n\n" + text)
        self.rec.event({"kind": "start", "settings": self._settings_record(), "card": self.used,
                        "perception": session.perception})

    def _episode_over(self) -> bool:
        return self.session.over

    def _request_stop(self) -> bool:
        return self.session.over

    def _loop(self) -> None:
        s = self.s
        nudges = s.nudges
        private_terminal_feedback = self.session.private_terminal_feedback
        while True:
            if self._episode_over():
                self.end = "episode_over"
                return
            if self._turn_limit_reached():
                self.end = "turn_limit"
                return
            if self._time_limit_reached():
                self.end = "time_limit"
                return
            dropped = self.conv.trim()
            if dropped:
                self.rec.event({"kind": "pictures_dropped", "numbers": dropped, "total": self.conv.dropped,
                                "thinking_cleared": self.conv.thinking_cleared})
            try:
                reply = self.gateway.ask(self.conv.wire(), self.tools, deadline=self.deadline,
                                         stop=self._request_stop)
            except GatewayError as exc:
                if exc.kind == "stopped" and self.session.over and not self._episode_over():
                    continue
                self.end = {"time": "time_limit", "stopped": "episode_over"}.get(exc.kind, "gateway_error")
                if exc.kind in ("refused", "failing"):
                    self.errors.append(str(exc))
                return
            self.turns += 1
            for k in self.tokens:
                self.tokens[k] += reply.usage.get(k, 0)
            calls = [self._normalise(c, i) for i, c in enumerate(reply.calls)]
            on_request = getattr(self.session, "images_on_request", False) is True
            if on_request:
                # All transport retries use one payload. Consume the inspection even on a nudge.
                gone = self.conv.trim(retire_unpinned=True)
                if gone:
                    self.rec.event(dict(kind="inspection_retired", numbers=gone, turn=self.turns))
            self.conv.assistant(reply.text, calls, None if on_request else reply.raw_message.get("_blocks"),
                                reply.reasoning if not on_request and self.s.history_reasoning
                                and self.s.api == "openai" else None)
            self.rec.event({"kind": "reply", "turn": self.turns, "text": reply.text,
                            "reasoning": reply.reasoning, "calls": [c["function"]["name"] for c in calls],
                            "finish_reason": reply.finish_reason, "usage": reply.usage,
                            "seconds": round(reply.seconds, 2), "attempts": reply.attempts})
            if not calls:
                if nudges <= 0:
                    self.end = "no_tool_call"
                    return
                nudges -= 1
                self.conv.user(self.session.nudge_text())
                self.rec.event({"kind": "nudge", "left": nudges})
                continue
            self.turn_pictures = []
            for call in calls:
                if private_terminal_feedback and call["function"]["name"] != "python":
                    self.conv.tool(call["id"], self.session.nudge_text())
                    continue
                answer = self._answer(call)
                if private_terminal_feedback and self.session.over:
                    self.turn_pictures = []
                    self.end = "episode_over"
                    return
                self.conv.tool(call["id"], answer)
            if self.turn_pictures:
                pics = self.turn_pictures[-PICTURES_PER_TURN:]
                skipped = len(self.turn_pictures) - len(pics)
                intro = ("Pictures from robot.look() in this turn" if self.kernel else "New station observations") + (
                    f" (the first {skipped} were left out: at most {PICTURES_PER_TURN} per turn)" if skipped else "")
                self.conv.user(intro + ":", pics)
            self.session.pictures_shown()
            if self.finish is not None:
                self.end = "finish"
                return

    def _normalise(self, call: dict[str, Any], index: int) -> dict[str, Any]:
        function = call.get("function") or {}
        return {"id": call.get("id") or f"call_{self.turns}_{index}", "type": "function",
                "function": {"name": str(function.get("name") or ""),
                             "arguments": function.get("arguments") if isinstance(function.get("arguments"), str)
                             else json.dumps(function.get("arguments") or {})}}

    def _answer(self, call: dict[str, Any]) -> str:
        before = self.session.timing()
        started = time.monotonic()
        try:
            return self._answer_inner(call)
        finally:
            elapsed = time.monotonic() - started
            after = self.session.timing()
            counters = {k: round(max(0.0, v - before.get(k, 0.0)), 6) for k, v in after.items()}
            self.rec.event({"kind": "tool_call_timing", "turn": self.turns,
                            "name": call["function"]["name"], "call_id": call.get("id"),
                            "s": round(elapsed, 6), **counters,
                            "non_sim_s": round(max(0.0, elapsed - counters.get("simulator_s", 0)), 6),
                            "host_s": round(max(0.0, elapsed - counters.get("simulator_wait_s", 0)), 6)})

    def _answer_inner(self, call: dict[str, Any]) -> str:
        name = call["function"]["name"]
        if self.finish is not None:
            return "Not run: finish was called earlier in this reply."
        if self.session.over:
            return "Not run: " + self._over_text()
        try:
            args = json.loads(call["function"]["arguments"] or "{}")
            if not isinstance(args, dict):
                raise ValueError("the arguments are not a JSON object")
        except ValueError as exc:
            return f"Could not read the arguments of {name}: {exc}. Send them as a JSON object."
        if name == "python":
            if self.kernel is None:
                return "Python is unavailable in this session."
            code = args.get("code")
            if not isinstance(code, str) or not code.strip():
                return "python needs `code`: the Python source to run."
            return self._cell(code)
        if name == "finish":
            status = str(args.get("status") or "")
            self.finish = {"status": status, "summary": str(args.get("summary") or "")}
            self.rec.event({"kind": "finish", **self.finish})
            return self.session.finished_text()
        return f"There is no tool named {name!r}; use python or finish."

    # -- cells -----------------------------------------------------------------------------------
    def _cell(self, code: str) -> str:
        self.cells += 1
        number = self.cells
        session = self.session
        before = session.step
        result = self.kernel.run(code)
        for c in result.calls:
            self.robot_calls[c["name"]] = self.robot_calls.get(c["name"], 0) + 1
        text = result.output
        if result.error:
            text = (text.rstrip("\n") + "\n" if text.strip() else "") + result.error
        text = _clip(text.strip("\n") or "(no output)")
        after = session.step
        moved = after is not None and before is not None and after != before
        reply = f"reply {self.turns}" + (f" of {self.s.max_turns}" if self.s.max_turns else "")
        status = [f"step {after} of {session.step_limit}" if after is not None else "", reply]
        if result.restarted:
            status.append("the Python session was restarted")
        text += "\n— " + " · ".join(x for x in status if x)
        if result.stopped or session.over:
            text += "\n" + self._over_text()
        self.rec.cell(number, code, {"output": result.output, "error": result.error, "stopped": result.stopped,
                                     "restarted": result.restarted, "seconds": round(result.elapsed, 2),
                                     "calls": result.calls, "step_before": before, "step_after": after,
                                     "turn": self.turns})
        if moved:
            self.rec.frames(f"cell{number:03d}", session.frames())
        return text

    def _over_text(self) -> str:
        return self.session.over_text()

    def _attach(self, kind: str, image: np.ndarray, caption: str) -> None:
        self.turn_pictures.append(self._keep(self.conv.picture(image, caption, kind=kind)))

    def _keep(self, pic):
        pic.file = self.rec.picture(pic.number, pic.kind, pic.data)
        return pic

    # -- the end ---------------------------------------------------------------------------------
    def _wrap_up(self) -> None:
        verdict = None
        try:
            verdict = self.session.conclude(60.0)
        except Exception as exc:  # noqa: BLE001
            self.errors.append(f"verdict: {exc}")
        for closer in (self.kernel, self.gateway, self.session):
            try:
                if closer is not None:
                    closer.close()
            except Exception:  # noqa: BLE001
                pass
        v = verdict or {}
        try:
            head = self.session.result_fields(v)
        except Exception as exc:  # noqa: BLE001 - the record is still written
            head = {"task": self.info.get("task_name"), "seed": self.info.get("eval_seed")}
            self.errors.append(f"result fields: {exc}")
        head = {"bench": self.session.bench, **head}
        result = {
            **head,
            "success": bool(v.get("success")), "progress": v.get("progress"),
            "step": v.get("step"), "step_limit": v.get("step_limit"), "verdict": v,
            "end": self.end, "finish": self.finish,
            "turns": self.turns, "cells": self.cells, "robot_calls": self.robot_calls,
            "tokens": self.tokens,
            "pictures": {"shown": len(self.conv.pictures) if self.conv else 0,
                         "dropped": self.conv.dropped if self.conv else 0},
            "seconds": round(time.monotonic() - self.t0, 1), "open_s": self.open_s,
            "gateway_lost_s": round(self._lost_seconds(), 1),
            "settings": self._settings_record(), "card": self.used,
            "errors": self.session.errors + self.errors, "rua_harness": __version__,
            **self.session.report(self.finish),
        }
        try:
            if self.conv is not None:
                self.rec.write_json("transcript.json", self.conv.for_record())
            self.rec.write_json("result.json", result)
        finally:
            self.rec.close()

    def _lost_seconds(self) -> float:
        """Seconds the gateway's failed attempts and the pauses after them took so far."""
        return float(getattr(self.gateway, "lost_s", 0.0) or 0.0)

    def _agent_seconds(self) -> float:
        """Seconds since the episode opened, less what gateway failures took (given back up to one budget)."""
        return time.monotonic() - self.t_agent - min(self._lost_seconds(), self._time_budget_s)

    def _settings_record(self) -> dict[str, Any]:
        s = {f.name: getattr(self.s, f.name) for f in fields(self.s)}
        s.pop("api_key_file", None)
        if self.gateway is not None:
            s["sent"] = self.gateway.settings()  # what every request carried
        return s


def _clip(text: str) -> str:
    if len(text) <= TOOL_TEXT_MAX:
        return text
    head = text[: TOOL_TEXT_MAX * 5 // 8]
    tail = text[-TOOL_TEXT_MAX * 3 // 8:]
    return f"{head}\n[... {len(text) - len(head) - len(tail)} characters cut ...]\n{tail}"
