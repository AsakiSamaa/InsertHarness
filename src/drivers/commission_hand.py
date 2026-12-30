
"""HAND-E commissioning with one external serial owner and no arm controller.

The caller checks physical clearance and supervises the session. Activation can
cycle the fingers. The open-position code alone cannot prove absence of a part.
"""
import math
import time
from src.control.primitives import MotionStop

_MAX_AGE = 0.15

_OPEN_SETTLE_S = 1.0


def _validate(state, *, idle_timeout=False):
    if not isinstance(state, dict):
        raise MotionStop("missing HAND-E status")
    for name, upper in (("gACT", 1), ("gSTA", 3), ("gFLT", 15), ("position_raw", 255)):
        value = state.get(name)
        if type(value) is not int or not 0 <= value <= upper:
            raise MotionStop(f"invalid HAND-E {name}")
    if state.get("gGTO") != 0:
        raise MotionStop("HAND-E has a pending or unknown go-to request")
    # The object bits are invalid whenever gGTO is clear.
    if state["gFLT"] and not (idle_timeout and state["gFLT"] == 9):
        raise MotionStop(f"HAND-E fault {state['gFLT']}")
    if state["gSTA"] == 2 or (state["gSTA"] and not state["gACT"]):
        raise MotionStop("unexpected HAND-E activation state")
    ready = state["gSTA"] == 3 and state["gFLT"] == 0
    if state.get("ready") is not ready:
        raise MotionStop("inconsistent HAND-E readiness")


def _stable(samples, *, require_open):
    if samples is None or len(samples) < 4:
        raise MotionStop("need four fresh HAND-E status packets")
    last = list(samples)[-4:]
    previous = None
    for state in last:
        _validate(state)
        stamp = state.get("status_time")
        if type(stamp) not in (int, float) or not math.isfinite(stamp):
            raise MotionStop("invalid HAND-E timestamp")
        if previous is not None and not 0 < stamp - previous <= _MAX_AGE:
            raise MotionStop("noncontiguous HAND-E status")
        previous = stamp
        if state["gSTA"] == 1:
            raise MotionStop("HAND-E activation in progress")
        if require_open and state["position_raw"] > 5:
            raise MotionStop("HAND-E open position not confirmed")
    if not 0 <= time.monotonic() - previous <= _MAX_AGE:
        raise MotionStop("stale HAND-E status")
    positions = [s["position_raw"] for s in last]
    if max(positions) - min(positions) > 1 or len({(s["gACT"], s["gSTA"]) for s in last}) != 1:
        raise MotionStop("HAND-E did not remain stationary")
    return last[-1]


def check_open(samples):
    """Require four fresh, healthy, stationary readings at the open endpoint."""
    state = _stable(samples, require_open=True)
    if not state["ready"]:
        raise MotionStop("HAND-E is not activated")
    return state


def _read(device, publish):
    state = dict(device.read(), status_time=time.monotonic())
    publish(state.copy())
    return state


def _wait(period, guard):
    until = time.monotonic() + period
    while True:
        guard()
        remaining = until - time.monotonic()
        if remaining <= 0:
            return
        time.sleep(min(remaining, 0.005))


def _stop_and_verify(device, publish):
    # A cancelled guard must never interrupt stop or the post-stop evidence.
    result = device.stop()
    samples = []
    notification_error = None

    def notify(state):
        nonlocal notification_error
        try:
            publish(state)
        except Exception as exc:  # noqa: BLE001 - finish the physical stop check on IPC failure
            notification_error = exc

    for _ in range(4):
        if samples:
            time.sleep(0.1)
        samples.append(_read(device, notify))
    _stable(samples, require_open=False)
    if not isinstance(result, dict) or result.get("verified") is not True:
        raise MotionStop("HAND-E stop acknowledgement missing")
    if notification_error is not None:
        raise MotionStop("HAND-E stop telemetry could not be published") from notification_error


def prepare_hand(device, cfg, guard, publish, *, allow_activation=False, cleared_position=None):
    """Read-only by default. A literal True permits a single guarded self-test.

    Keep the HAND-E handle in the caller's process throughout. No go-to request
    is permitted. The caller remains responsible for closing the handle.
    An operator can confirm clearance at a specific stationary reset position.
    This never changes the required open endpoint after the self-test.
    """
    if cleared_position is not None and (
        allow_activation is not True
        or type(cleared_position) is not int
        or not 0 <= cleared_position <= 255
    ):
        raise MotionStop("invalid HAND-E activation clearance")

    def at_start(state):
        if cleared_position is None:
            return state["position_raw"] <= 5
        if abs(state["position_raw"] - cleared_position) > 1:
            raise MotionStop("HAND-E moved from the confirmed position")
        return True

    def read():
        guard()
        state = _read(device, publish)
        guard()
        return state

    # An idle link can report gFLT=9 until polling resumes. Do not attempt to
    # clear a fault by writing. Require four clean replies after it clears.
    start = time.monotonic()
    window = []
    while len(window) < 4:
        state = read()
        _validate(state, idle_timeout=not window)
        if state["gSTA"] == 1 or not at_start(state):
            raise MotionStop("HAND-E is moving or not at the open endpoint")
        if state["gFLT"] == 9:
            if time.monotonic() - start >= 1.0:
                raise MotionStop("HAND-E communication timeout did not clear")
        else:
            window.append(state)
        if len(window) < 4:
            _wait(cfg.period, guard)
    state = _stable(window, require_open=cleared_position is None)
    if state["ready"]:
        return state
    if allow_activation is not True:
        raise MotionStop("HAND-E self-test is not authorized")

    deadline = time.monotonic() + cfg.activation_timeout

    def checkpoint():
        guard()
        if time.monotonic() >= deadline:
            raise MotionStop("HAND-E activation timed out")

    checkpoint()
    try:
        # Even a lost write acknowledgement may have started a transition.
        device.write(0)
        while True:
            _wait(cfg.period, checkpoint)
            state = read()
            checkpoint()
            _validate(state)
            if state["gSTA"] != 0 or not at_start(state):
                raise MotionStop("HAND-E unexpected state during reset")
            if state["gACT"] == 0:
                break
        checkpoint()
        device.write(1)
        window = []
        ready_since = None
        while len(window) < 4:
            _wait(cfg.period, checkpoint)
            state = read()
            checkpoint()
            _validate(state)
            if not state["ready"]:
                if ready_since is not None:
                    raise MotionStop("HAND-E lost readiness")
                continue
            # gSTA can become 3 while gPO still reports the closing end of
            # the self-test. Stay read-only and require a fresh open window.
            if ready_since is None:
                ready_since = state["status_time"]
            if state["status_time"] - ready_since >= _OPEN_SETTLE_S:
                raise MotionStop(
                    f"HAND-E 激活后未稳定张开，最后位置码 {state['position_raw']}，要求 0–5"
                )
            if state["position_raw"] > 5:
                window.clear()
                continue
            window.append(state)
            while (
                max(s["position_raw"] for s in window) - min(s["position_raw"] for s in window) > 1
            ):
                window.pop(0)
        return check_open(window)
    except BaseException as error:
        try:
            _stop_and_verify(device, publish)
        except BaseException as failure:
            raise MotionStop(f"{error!r} / HAND-E stop not confirmed: {failure}") from failure
        raise
