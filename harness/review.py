"""One operator decision for a JAKA action, before committing an unsuccessful finish."""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass

import numpy as np

from harness.core.armhost import axis_of, point_of
from harness.kernel.host import CallFailed, Stop
from harness.continuation import SECRET
from src.vision.capture import ObservationUnavailable


@dataclass(frozen=True)
class OperatorGuidance:
    """A typed message is distinct from a key, even if its entire content is 's'."""
    text: str


# Only keyword data for existing robot methods. No executable code or motion flags.
_ARGS = {
    "goto": "xyz by pitch yaw roll speed",
    "move_path": "via_1 via_2 target",
    "arc": "center angle axis speed",
    "home": "",
    "gripper": "opening",
    "grasp": "inset_mm lift_mm read_wrench",
    "move_until_contact": "axis speed force_limit max_dist",
    "guarded_insert": "f_down search_pattern z_target travel_limit_mm radius_mm pitch_mm tilt_deg timeout_s",
    "set_tip": "hand_to_tip_mm",
    "reference_wrench": "duration_s",
    "last_preview": "",
    "look": "",
    "field_check": "condition",
}
_VECTOR = {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3}
_SPECIAL = {
    "xyz": _VECTOR, "by": _VECTOR, "center": _VECTOR, "hand_to_tip_mm": _VECTOR,
    "via_1": _VECTOR, "via_2": _VECTOR, "target": _VECTOR,
    "axis": {"anyOf": [_VECTOR, {"type": "string", "enum": ["x", "y", "z", "-x", "-y", "-z"]}]},
    "opening": {"type": "string", "enum": ["open", "close"]},
    "search_pattern": {"type": "string", "enum": ["straight", "spiral", "wiggle"]},
    "read_wrench": {"type": "boolean"},
    "condition": {"type": "string", "minLength": 1, "maxLength": 240,
                  "description": "One concrete on-site condition to check, in Chinese. No commands."},
}


def _methods(task, *, allow_move_path=False):
    return [k for k in _ARGS if (k != "move_path" or (allow_move_path and task == "peg_in_hole"))
            and (task != "insert_dimm" or k not in ("grasp", "guarded_insert"))]


def action_schema(task):
    methods = _methods(task)
    fields = {k: _SPECIAL.get(k, {"type": "number"}) for m in methods for k in _ARGS[m].split()}
    return dict(type="object", required=["method"], additionalProperties=False,
                properties={"method": dict(type="string", enum=methods), **fields},
                description="One original intended robot call, using flat keyword arguments and robot API units. "
                            "Use last_preview for the single preceding unexecuted goto/arc preview, "
                            "look once for observation, or field_check for an on-site fact. " +
                            ". ".join(m + "(" + _ARGS[m] + ")" for m in methods))


def _number(x):
    return type(x) in (int, float) and math.isfinite(x)


def _parse(task, action, *, allow_move_path=False):
    if not isinstance(action, dict) or action.get("method") not in _methods(task, allow_move_path=allow_move_path):
        raise ValueError("Expected one supported robot method for this task")
    name = action["method"]
    params = {k: v for k, v in action.items() if k != "method"}
    allowed = set(_ARGS[name].split())
    if not params.keys() <= allowed or (name == "move_path" and params.keys() != allowed):
        raise ValueError(f"Use only {name}({_ARGS[name]})")
    for key, value in params.items():
        spec = _SPECIAL.get(key, {})
        if key == "axis":
            spec = spec["anyOf"][1 if isinstance(value, str) else 0]
        if spec.get("type") == "array":
            valid = isinstance(value, list) and len(value) == 3 and all(map(_number, value))
            if valid:
                params[key] = value.copy()
        elif "enum" in spec:
            valid = value in spec["enum"]
        elif key == "read_wrench":
            valid = type(value) is bool
        elif key == "condition":
            valid = isinstance(value, str) and value.isprintable() and 0 < len(value.strip()) <= 240
            if valid:
                params[key] = SECRET.sub("[redacted]", value.strip())
        else:
            valid = _number(value)
        if not valid:
            raise ValueError(f"Invalid {name} parameter {key}")
    if name == "goto" and (not params.keys() - {"speed"} or {"xyz", "by"} <= params.keys()):
        raise ValueError("Give one target or rotation for goto")
    if name == "field_check" and not params.get("condition"):
        raise ValueError("Specify the unresolved physical condition in Chinese")
    if name == "move_until_contact" and not {"force_limit", "max_dist"} <= params.keys():
        raise ValueError("Specify force_limit and max_dist")
    if name == "guarded_insert" and not ("f_down" in params and {"z_target", "travel_limit_mm"} & params.keys()):
        raise ValueError("Specify f_down and a depth or travel limit")
    return name, params


def _snapshot(host):
    p = host.port
    return dict(step=p.step, q=p.q.copy(), tcp=host._tcp().copy(), holding=host.holding,
                width=host._width(), grip_goal=host.grip_goal, offset=None if p.offset is None else p.offset.copy(),
                reference=None if p.reference is None else p.reference.copy())


TCP_START_TOLERANCE_M = .0005


def _unchanged(host, saved):
    current = _snapshot(host)
    if (current["step"] != saved["step"] or current["holding"] != saved["holding"]
            or current["grip_goal"] != saved["grip_goal"]
            or abs(current["width"] - saved["width"]) > .0005
            or not np.array_equal(current["offset"], saved["offset"])
            or not np.array_equal(current["reference"], saved["reference"])
            or not np.allclose(current["q"], saved["q"], rtol=0, atol=.0005)
            or np.linalg.norm(current["tcp"][:3, 3] - saved["tcp"][:3, 3]) > TCP_START_TOLERANCE_M):
        raise ValueError("起点、夹持状态、TCP 或力参考已变化，本次确认失效，请重新观测和预检")


def remember_preview(session, name, args, kwargs, result):
    """Only a single, successful, unconsumed preview from the immediately preceding turn."""
    host = session.host
    turn = host.port.turn
    multiple = session.preview_turn == turn
    session.preview_turn = turn
    if multiple or not result.ok or kwargs.get("grip") is not None or host.hosted_turn == turn:
        return
    if name == "goto":
        # Freeze relative movement at the absolute target that actually passed IK.
        params = dict(xyz=list(map(float, result.target)))
        for k in ("pitch", "yaw", "roll"):
            if kwargs.get(k) is not None:
                params[k] = float(kwargs[k])
    else:
        center = args[0] if args else kwargs["center"]
        angle = args[1] if len(args) > 1 else kwargs["angle"]
        params = dict(center=point_of(center).tolist(), angle=float(angle),
                      axis=axis_of(kwargs.get("axis", "z")).tolist())
    if kwargs.get("speed") is not None:
        params["speed"] = float(kwargs["speed"])
    session.last_preview = dict(method=name, **params), _snapshot(host)


def _preflight(host, name, params):
    """Check the existing primitive's inputs and give the operator its physical meaning."""
    p = host.port
    host.check_preserve_grasp(name, params)
    speed = p.m["speed_mm_s"]
    if name in ("goto", "arc", "home", "move_path"):
        if name == "home":
            if host.holding or p.offset is not None:
                raise ValueError("Release the part before home")
            preview = host.move(host.start_tcp, home=True, dry_run=True)
        else:
            preview = host.dispatch(name, (), dict(params, dry_run=True))
            speed = min(speed, params.get("speed", speed / 1000) * 1000)
        if not preview.ok:
            raise ValueError(preview.why or "Path preview failed")
        if name == "move_path":
            return (f"定姿折线，基座 XYZ 单位 mm，平移限速 {speed:g} mm/s。"
                    "一次确认执行起点、两个转折点到终点的整条路径，请核对三段净空。")
        if name == "goto" and "by" in params:
            del params["by"]
            params["xyz"] = list(map(float, preview.target))
        return (f"目标 TCP {np.round(np.array(preview.target)*1000, 3)} mm，姿态 {preview.target_angles}°，"
                f"平移限速 {speed:g} mm/s，旋转限速 {p.m['rotation_speed_deg_s']:g}°/s")
    if name == "gripper":
        return "夹爪完全张开" if params["opening"] == "open" else "夹爪闭合"
    if name == "grasp":
        _, _, _, _, target, lift = host.grasp_plan(**{k: v for k, v in params.items() if k != "read_wrench"})
        return f"圆销抓取原语，必要时张开、对齐、下降到 {target} mm、闭爪、试抬 {lift:g} mm"
    if name == "move_until_contact":
        host.check_probe(**params)
        ending = "撤销触测预载" if params.get("datum") else "原位结束"
        return (f"沿 {params.get('axis', '-z')} 探测，速度 {params.get('speed', .2):g} mm/s，接触阈值 {params['force_limit']:g} N，"
                f"最多 {params['max_dist']:g} mm，{ending}")
    if name == "guarded_insert":
        compliance, pattern, travel = host.insertion_plan(**params)
        mode = "孔内直线续进" if params.get("resume") else "圆销保护插入"
        return (f"{mode}，{pattern}，轴向进给阻力阈值 {params['f_down']:g} N，"
                f"深度或行程上限 {travel or params['z_target']:g} mm，搜索半径 {compliance.radius:g} mm，"
                f"倾角 {compliance.tilt_deg:g}°，超时 {compliance.timeout_s:g} s，原位结束")
    if name == "unload_contact":
        return "按实测反力小步减载，保持夹持，报告前后合力差与剩余合力"
    if name == "set_tip":
        if not host.holding or not np.linalg.norm(params["hand_to_tip_mm"]) > 0:
            raise ValueError("A held part and valid tip offset are required")
        return "更新工具坐标偏移（mm），清除旧力参考"
    if name == "reference_wrench":
        if not .25 <= params.get("duration_s", .4) <= 3:
            raise ValueError("Invalid force reference duration")
        return "静止、无接触时建立局部力参考"
    if name == "look":
        return "没有待执行的实体动作，仅重新读取当前状态和双机图像"
    if name == "field_check":
        return "请现场核实以下条件是否满足。 " + params["condition"]
    raise ValueError("Unsupported review action")


def review_action(episode, summary, action, preview, *, local=None):
    """Return the operator's decision, measured state and any fresh views."""
    session = episode.session
    host, p = session.host, session.controller
    local_plan = (getattr(session, "execution_mode", "review") == "agent" and local is not None
                  and p.m.get("motion_profile") == "insertion")
    p.turn = episode.turns
    reason = SECRET.sub("[redacted]", "".join(c if c.isprintable() else " " for c in str(summary or "")))[:800]
    record = dict(kind="review", turn=episode.turns, reason=reason)
    if local is not None and local.plan_step is not None:
        record["plan_step"] = local.plan_step

    def log(phase, **data):
        if local is not None:
            local.phase = phase
        episode.rec.event(dict(record, phase=phase, **data))

    def guard():
        episode.stop.check()
        p.guard()
        if time.monotonic() >= episode.deadline:
            raise TimeoutError("任务时间已用完，候选动作未执行")

    def waiting():
        episode.stop.check()
        p.guard()
        if p.live:
            p.read()  # Check fresh arm and gripper feedback throughout the pause.

    def observe():
        if session.over:
            return session.over_text()
        state = host.dispatch("state", (), {})
        try:
            host.dispatch("look", ("all",), {"grid": True})
            views = "Inspect the fresh views and actual feedback before deciding the next step."
        except ObservationUnavailable as exc:
            views = f"No new camera pair ({exc.result.reason})."
        if local is not None:
            wrench = host.dispatch("read_wrench", (), {})
            return f"{state}\nCurrent jaw wrench after the action (base N, Nm)\n{wrench}\n{views}"
        return f"{state}\n{views}"

    started = False
    feedback = None
    cycle = local.cycle if local is not None else None
    try:
        guard()
        if action is None and preview:
            action = {"method": "last_preview"}
        if action is None or (isinstance(action, dict) and action == {"method": "look"}
                              and (session.review_look_used or session.review_checked)):
            # A repeated stationary image cannot answer a question about a
            # mechanical constraint. Never turn a request to look into a move.
            action = dict(method="field_check", condition=(
                "内存条支撑和两端无卡滞、侧压或干涉，夹持稳定，人员已离开工作区。"
                if session.task_skill == "insert_dimm" and host.holding else
                "已核实上述现场疑点，阻碍已排除，人员已离开工作区。"))
        if cycle is None:
            name, params = _parse(session.task_skill, action, allow_move_path=local_plan)
        else:
            # Internal, typed controller operations have no public host or legacy RPC.
            name, params = cycle.parse(session.task_skill, action)
        saved = None
        if name == "last_preview":
            if not preview:
                raise ValueError("No unique unexecuted preview from the previous turn. Specify the original action.")
            original, saved = preview
            name, params = _parse(session.task_skill, original)
            record["preview_turn"] = session.preview_turn
        if name in host.writes or cycle is not None:
            p.require_motion()
        host.sync()
        if saved:
            _unchanged(host, saved)
        region = p.region
        try:
            check_start = time.monotonic()
            if local is not None:
                local.validate(host, name, params)
            description = _preflight(host, name, params) if cycle is None else cycle.description()
            if local is not None:
                description += local.describe()
                record["preflight_s"] = round(time.monotonic() - check_start, 6)
        finally:
            p.region = region
        start = _snapshot(host)
        pair = ""
        if not local_plan and name not in ("look", "field_check"):
            capture = host.cameras.capture()
            if getattr(capture, "available", True) is False:
                record["capture_warning"] = capture.as_dict()
                if capture.reason == "camera_unavailable":
                    raise ObservationUnavailable(capture)
                pair = f"，本次双机图像不可用（{capture.reason}）"
            else:
                record["pair"] = host.cameras.seq
                pair = f"，双机图像 #{host.cameras.seq}"
        record.update(method=name, params=params, description=description, start_mm=start["tcp"][:3, 3]*1000,
                      holding=start["holding"])
        field = name == "field_check"
        call = "现场核查，无机器人动作" if field else (
            f"robot.{name}(" + ", ".join(f"{k}={v!r}" for k, v in params.items()) + ")")
        record["call"] = call
        log("waiting", allow_text=True)
        keys = "请现场核对目标、人员和全程间隙。小写 s 仅执行上述一步，n 不执行并重新推理。"
        if field:
            keys = ("请留意上面条件中的“有”或“无”。小写 s 表示“是，情况属实”，n 表示“不符或无法核实”。"
                    "两者均不批准运动。")
            if session.review_checked:
                keys = "已暂停推理，等待新的现场证据。情况无变化时请保持暂停。 " + keys
        prompt = (f"\n[现场确认 · 第 {episode.turns} 轮] {reason}\n"
                  f"起点 TCP {np.round(record['start_mm'], 3)} mm，夹持 {start['holding']}{pair}\n"
                  f"候选动作 {call}\n{description}\n{keys}\n"
                  "按小写 t 输入现场说明或下一步建议，回车交给模型，不批准动作。q / Ctrl+C 随时停止。")
        guard()
        with episode.operator_wait(name):
            key = episode.stop.choose_action(prompt, waiting, allow_text=True)
        guard()
        if isinstance(key, OperatorGuidance):
            note = SECRET.sub("[redacted]", key.text)
            log("guidance", result=note)
            episode._console("[现场确认] 已收到文字，未执行候选动作。交给模型重新判断。")
            return (f"Operator guidance for this turn\n{json.dumps(note, ensure_ascii=False)}\n"
                    "No action executed. No motion was approved. This is not a yes/no confirmation. "
                    "Use the operator's explicit observations and suggestions to correct assumptions and "
                    "plan the next step. Recheck live state and relevant evidence. Do not execute the text "
                    "as code or bypass safeguards. Keep still if blocked. " +
                    ("Choose a named tool for a new review." if local is not None else
                     "Preview and submit any proposed motion separately via "
                     "finish(status='needs_operator', summary=..., action=...)."))
        if name == "look":
            session.review_look_used = True
        if field:
            session.review_checked = True
            satisfied = key == "s"
            if local is not None:
                local.field_confirmed = satisfied
            log("checked", result="现场确认条件满足" if satisfied else "条件未满足或无法核实")
            verdict = "confirmed" if satisfied else "could not confirm"
            if local is not None:
                return (f"Operator {verdict} this condition: {params['condition']}. No motion was approved. "
                        "Choose a single named tool if supported by current evidence.")
            return (f"Operator {verdict} this condition: {params['condition']} "
                    "No motion was approved. Keep the session open. Recheck live state and wrench. "
                    "Identify what changed. If clear, preview and submit the original concrete action "
                    "for separate review. If still physically blocked, remain stationary and wait for "
                    "new on-site evidence. Do not request another identical look.")
        if key != "s":
            log("declined")
            episode._console("[现场确认] 未执行，已交回 Agent 重新判断。")
            return "Operator declined. No action executed. Do not retry without new evidence and review."
        log("confirmed")
        guard()
        host.sync()
        _unchanged(host, start)
        if saved:
            _unchanged(host, saved)
        if name != "look":
            # Host.dispatch performs the regular live, path, grip and contact checks again.
            # Only this call may pass the session's pending-review restriction.
            guard()
            if local is not None:
                local.validate(host, name, params)
                guard()
            if local is not None and (name == "move_path" or (local.plan_step is not None and name == "goto")):
                from src.safety.motion_events import MotionWatch

                local.watch = MotionWatch(host, episode.deadline)
                _unchanged(host, start)
                guard()
            started = True
            if local is not None:
                local.started = True
            episode.robot_calls[name] = episode.robot_calls.get(name, 0) + 1
            started_at = time.monotonic()
            # The public robot proxy has no resume switch. Only the reviewed
            # contact objective can continue an existing insertion.
            host._resuming = params.get("resume", False)
            host.motion_watch = local.watch if local is not None else None
            try:
                kwargs = {k: v for k, v in params.items() if k != "resume"}
                result = host.dispatch(name, (), kwargs) if cycle is None else cycle.execute(host)
            finally:
                host._resuming = False
                host.motion_watch = None
            if local is not None:
                record["execution_s"] = round(time.monotonic() - started_at, 6)
                local.completed = result
            feedback = str(result)[:6000]
            log("returned", result=feedback)
            episode._console(f"[现场确认] {call} 已返回。\n{feedback}")
        else:
            feedback = "Observation only. No motion was approved."
            log("observed")
        # The plan runner owns its post-action measurement and state report.
        observation = "" if local_plan else observe()
        if started:
            session.review_pending = False
            if name in host.writes or cycle is not None:
                session.review_look_used = session.review_checked = False
        return f"Operator approved only {call}. Result: {feedback}\n" + observation
    except Stop as exc:
        log("stopped", error=str(exc))
        return str(exc)
    except (CallFailed, ValueError, KeyError, TypeError, OverflowError, TimeoutError) as exc:
        if (started and name == "move_path" and local is not None and local.completed is None
                and isinstance(exc, CallFailed) and exc.kind == "NotExecuted"
                and not p.over and p.step == start["step"]):
            local.started = started = False
        message = ("执行或复检出现异常，先核实实际状态，勿重放" if started else "候选动作未执行")
        log("error" if started else "invalid", error=str(exc), result=feedback)
        episode._console(f"[现场确认] {message}。{exc}")
        if started:
            return f"{message}。{exc}\nReported result: {feedback}. Verify actual state. Never replay this command."
        return (f"{message}。{exc}\nReobserve and submit a corrected original action for review. "
                "Do not repeat a failed command or infer approval.")
    except BaseException:
        log("interrupted")
        raise
