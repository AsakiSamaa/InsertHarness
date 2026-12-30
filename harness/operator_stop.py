"""JAKA operator decisions, startup clearance and Franka terminal cancellation."""
import codecs
import json
import os
import select
import signal
import threading
import time
import unicodedata
from contextlib import contextmanager, nullcontext

from harness.runtime.episode import Episode
from harness.terminal import OperatorEpisode, TerminalStop
from harness.response_history import ResponseHistory
from harness.review import OperatorGuidance, review_action


class _Decision(threading.Event):
    """One prompt, one reader. Only the terminal thread edits the pending line."""
    limit = 500

    def __init__(self, allow_text):
        super().__init__()
        self.allow_text = allow_text
        self.decoder = None
        self.line = ""
        self.invalid = False

    def feed(self, data):
        if self.decoder is None:
            if data in (b's', b's\n', b'n', b'n\n'):
                self.key = data[:1].decode()
                self.set()
                return
            if not self.allow_text or not data.startswith(b't'):
                return
            self.decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
            print(f"[给模型的文字] 单行最多 {self.limit} 字，回车提交并记录，空行取消。"
                  "输入期间 q / Q / Ctrl+C 仍会中止任务。\n> ", end="", flush=True)
            data = data[1:]

        # The terminal is in cbreak mode. Keep editing here so the main thread
        # still polls the live guards, even halfway through a UTF-8 character.
        for char in self.decoder.decode(data):
            if char in "\r\n":
                print(flush=True)
                if self.invalid:
                    self.decoder.reset()
                    print("输入过长或包含无效字符，整行未发送。请重新输入。\n> ", end="", flush=True)
                elif self.line.strip():
                    self.key = OperatorGuidance(self.line.strip())
                    self.set()
                else:
                    self.decoder = None
                    print("已取消文字输入，仍在等待本轮选择（s / n / t / q）。", flush=True)
                self.line = ""
                self.invalid = False
                return  # Never interpret a pasted suffix as another decision.
            if self.invalid:
                continue
            if char in "\t\u3000\u00a0":
                char = " "
            if char in "\b\x7f":
                if self.line:
                    width = 2 if unicodedata.east_asian_width(self.line[-1]) in "WF" else 1
                    self.line = self.line[:-1]
                    print("\b \b" * width, end="", flush=True)
            elif not char.isprintable() or char == "\ufffd" or len(self.line) >= self.limit:
                self.invalid = True
            else:
                self.line += char
                print(char, end="", flush=True)


class JakaTerminalStop(TerminalStop):
    def __init__(self, stream=None):
        super().__init__(stream)
        self._clearance = None
        self._decision = None
        self.clearance_wait = nullcontext

    @property
    def interactive(self):
        return self.thread is not None and self.thread.is_alive()

    def _keys(self):
        # Snapshot the current prompts before reading. Never queue a key for a future prompt.
        while not self.done.is_set():
            try:
                if not select.select([self.fd], [], [], .1)[0]:
                    continue
                pending = self._clearance
                decision = self._decision
                chars = os.read(self.fd, 4096)
                if not chars:
                    return
                if b'q' in chars.lower():
                    self.key_reason = 'q'
                    os.kill(os.getpid(), signal.SIGINT)
                    return
                if pending is not None and chars in (b'S', b'S\n'):
                    pending.set()
                elif decision is not None and not decision.is_set():
                    decision.feed(chars)
            except (OSError, ValueError):
                return

    def choose_action(self, prompt, guard, *, allow_text=False):
        """A lower-case s approves only the displayed action. No default on EOF or timeout."""
        guard()
        if not self.interactive or self._clearance is not None or self._decision is not None:
            raise RuntimeError("现场确认需要独立的交互终端提示")
        print(prompt, flush=True)
        self._decision = decision = _Decision(allow_text)
        try:
            while not decision.wait(.02):
                guard()
                if not self.interactive:
                    raise RuntimeError("现场确认终端已断开")
            self.check()
            guard()
            if not self.interactive:
                raise RuntimeError("现场确认终端已断开")
            return decision.key
        finally:
            self._decision = None

    def confirm_hand_clear(self, position, guard, *, dm=False):
        guard()
        if self.thread is None or not self.thread.is_alive():
            raise RuntimeError("夹爪初始化需要操作员在交互终端确认夹爪已清空")
        prompt = ("DM-Tac G 未初始化，首次开合前将单向张开回零。回零期间软件无法保证停爪，请准备独立停机手段。"
                  if dm else f"HAND-E 未激活，当前位置码 {position}。自检会完全开合夹指。")
        print(prompt + "确认夹爪空载，手和障碍物均已离开夹指和连杆行程后，在此终端按大写 S。"
              "按 q 或 Ctrl+C 中止。", flush=True)
        self._clearance = pending = threading.Event()
        try:
            with self.clearance_wait():
                while not pending.wait(.02):
                    guard()
                    if not self.thread.is_alive():
                        raise RuntimeError("夹爪初始化确认终端已断开")
            guard()
            return True
        finally:
            self._clearance = None


class CellTrace:
    def _cell(self, code):
        port = self.session.controller
        port.turn, port.cell = self.turns, self.cells + 1
        try:
            return super()._cell(code)
        finally:
            port.cell = 0


class JakaEpisode(CellTrace, OperatorEpisode):
    def __init__(self, *args, stop=None, **kwargs):
        super().__init__(*args, stop=stop or JakaTerminalStop(), **kwargs)
        self._mixed_finish = False

    def _agent_seconds(self):
        return max(0., super()._agent_seconds() - self.session.operator_wait_s)

    @contextmanager
    def operator_wait(self, kind="gripper_clearance"):
        """Pause only the episode budget. Never renew a hardware deadline."""
        p = self.session.controller
        p.guard()
        if p.live and (p.link.armed.value or p.gripper_in_flight or p.active):
            raise RuntimeError("cannot wait for operator input during a command")
        start = time.monotonic()
        if self._time_limit_reached():
            raise TimeoutError("任务时间已用完，候选动作未执行")
        p.operator_waiting = True
        try:
            yield
        finally:
            p.operator_waiting = False
            elapsed = time.monotonic() - start
            self.session.operator_wait_s += elapsed
            self.deadline += elapsed
            self.rec.event(dict(kind="operator_wait", turn=self.turns, method=kind,
                                seconds=elapsed, total_s=self.session.operator_wait_s))

    def _answer_inner(self, call):
        # Intercept before Episode commits finish. Keep the original loop, conversation,
        # kernel and tool-call IDs. Never run another tool bundled with a review.
        if self._mixed_finish:
            return "No calls executed. Send finish alone, with one action if operator review is needed."
        fn = call["function"]
        if (fn["name"] != "finish" or self.finish is not None or self.session.over
                or not self.session.allow_motion):
            return super()._answer_inner(call)
        try:
            args = json.loads(fn["arguments"])
        except (ValueError, TypeError):
            return super()._answer_inner(call)
        if not isinstance(args, dict):
            return super()._answer_inner(call)
        status = args.get("status")
        if status == "done" and args.get("action") is None:
            return super()._answer_inner(call)
        if not self.stop.interactive:
            self._console("[现场确认] 没有可用交互终端，未执行任何候选动作。")
            return super()._answer_inner(call)
        if self._turn_limit_reached():
            return "No further inference turn available. No action executed."
        if getattr(self.session.host, "hosted_turn", None) == self.turns:
            return "Not executed. Reobserve locally after using hosted tools, then request review alone."
        if status not in ("stuck", "keep_partial", "no_budget", "needs_operator"):
            return "Use done only for verified completion. For uncertainty use needs_operator."
        preview = self.session.last_preview
        if self.session.preview_turn != self.turns - 1:
            preview = None
        self.session.last_preview = None
        if not self.session.review_pending and not args.get("action") and not preview and status != "needs_operator":
            self.session.review_pending = True
            self.rec.event(dict(kind="review", turn=self.turns, phase="requested"))
            self._console("[现场确认] 任务保持中，请 Agent 提交拿不准的下一步动作。")
            return ("The episode remains open. Review the evidence. Submit the one specific action you "
                    "would otherwise abandon via finish(status='needs_operator', summary=reason, action=...). "
                    "No ordinary writes until reviewed. If no action is supportable, omit action for a "
                    "field check. Describe the unresolved physical condition. Never invent coordinates "
                    "or bypass a stop.")
        self.session.review_pending = True
        return review_action(self, args.get("summary"), args.get("action"), preview)

    def _setup(self):
        super()._setup()
        # The core episode starts its clock after session.open(), so startup
        # clearance and the initial held-part confirmation are already excluded.
        self.stop.clearance_wait = self.operator_wait
        source = self.used.get("resumed_from")
        native = False
        if self.session.resume and self.s.api == "openai" and self.s.responses and not self.s.script:
            self.gateway = ResponseHistory(self.gateway, self.conv, self.tools, self.rec.event)
            if source:
                native = self.gateway.restore(self.rec.dir.parent / source)
        self.used["history_prefix"] = native
        self.rec.event(dict(kind="history", source=source, history_prefix=native))
        if source:
            mode = "实验摘要和加密上下文" if native else "实验摘要与近期观测"
            self._console(f"[任务续接] {source} · {mode}。重新核对当前状态，不重放旧动作。")
        else:
            self._console("[任务续接] " + ("未找到匹配的历史实验。" if self.session.resume else "已关闭。"))

    def _wrap_up(self):
        # Always finish cancellation, close hardware and commit normal records first.
        super()._wrap_up()
        if isinstance(self.gateway, ResponseHistory):
            try:
                self.gateway.save(self.rec.dir)
            except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
                self._console(f"[任务续接] 加密上下文未保存 ({type(exc).__name__})，下次使用实验摘要。")

    def _progress_event(self, row):
        if row.get("kind") == "reply":
            calls = row.get("calls") or []
            self._mixed_finish = "finish" in calls and len(calls) != 1
        if row.get("kind") == "history_fallback":
            self.used["history_prefix"] = False
            self._console("[任务续接] 已切换为实验摘要与当前观测。")
        if row.get("kind") == "reply" and self.session.hosted_tools:
            # The Responses gateway retains the full items for the next API call.
            # Record tool usage without copying remote code or private reasoning.
            calls = [{"tool": item["type"], "status": item.get("status")}
                     for item in self.gateway.outputs[-1]
                     if item["type"] in ("web_search_call", "code_interpreter_call")]
            if calls:
                row["hosted_calls"] = calls
                self.session.host.hosted_turn = row["turn"]
                for call in calls:
                    name = "联网检索" if call["tool"] == "web_search_call" else "云端代码计算"
                    self._console(f"[回合 {row['turn']}] {name} · {call['status']}")
        super()._progress_event(row)
        if row.get("kind") == "gripper_activating":
            dm = row["hand"].get("driver") == "dm_tac_g"
            self._console("DM-Tac G 开始单向张开回零，请保持夹爪周围清空。" if dm else
                          "HAND-E 开始激活自检，请保持夹爪周围清空。")
        elif row.get("kind") == "gripper_ready":
            hand = row["hand"]
            if hand.get("driver") == "dm_tac_g":
                self._console(f"DM-Tac G 已就绪，开度 {hand['opening_permille']}‰。")
            else:
                self._console(f"HAND-E 已就绪，位置码 {hand['position_raw']}。")


class CheckEpisode(CellTrace, Episode):
    pass
