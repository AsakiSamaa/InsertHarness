"""Exclusive asynchronous gripper and an independent JAKA progress watchdog."""

import ctypes
import json
import multiprocessing as mp
import os
import signal
import time
from types import SimpleNamespace

from src.control import motion
from src.drivers.commission_hand import prepare_hand
from src.drivers.hand_adapter import hand_profile
from src.control.primitives import MotionStop

CTX = mp.get_context("spawn")
HOLD_FEEDBACK_MAX_AGE_S = .100


class Signals:
    def __init__(self, *, wait_for_clearance=False, allow_held_start=False):
        self.parent = os.getpid()
        self.armed = CTX.RawValue("b", 0)
        self.cancel = CTX.RawValue("b", 0)
        self.paused = CTX.RawValue("b", 0)
        self.closing = CTX.RawValue("b", 0)
        self.done = CTX.RawValue("b", 0)
        self.pulse = CTX.RawValue("d", 0)
        self.telemetry = CTX.RawValue("d", 0)
        self.deadline = CTX.RawValue("d", 0)
        self.alive = CTX.RawValue("d", 0)
        self.stop_reason = CTX.RawArray(ctypes.c_char, 1024)
        # Confirmation refers to the observed native position (HAND-E
        # closure byte or DM-Tac G opening permille), never a motion target.
        self.cleared_position = CTX.RawValue("i", -1) if wait_for_clearance is True else None
        self.allow_held_start = allow_held_start is True
        self.initial_grasp = CTX.RawValue("i", -1)
        self.prepare_until = CTX.RawValue("d", 0)
        self.prepared = CTX.RawValue("b", 0)
        self.request = CTX.RawValue("i", -1)
        self.sent = CTX.RawValue("i", -1)
        self.writes = CTX.RawValue("i", 0)
        self.hand_error = CTX.RawArray(ctypes.c_char, 1024)
        # Opt-in from a client that has already confirmed a stable closing grasp.
        # A negative width keeps the normal fail-fast serial policy.
        self.confirmed_opening = CTX.RawValue("i", -1)
        self.rechecking_from = CTX.RawValue("d", 0.)
        self.recovered_at = CTX.RawValue("d", 0.)
        self.hold_recoveries = CTX.RawValue("i", 0)
        self.hand_seq = CTX.RawValue("Q", 0)
        self.hand = CTX.RawArray(ctypes.c_char, 4096)

    def snapshot(self):
        for _ in range(3):
            seq = self.hand_seq.value
            if seq and not seq % 2:
                data = self.hand.value
                if seq == self.hand_seq.value and not self.rechecking_from.value:
                    return json.loads(data)
        return None

    def publish(self, state):
        self.hand_seq.value += 1
        self.hand.value = json.dumps(state, allow_nan=False).encode()
        self.hand_seq.value += 1


def guard_failure(link, station, path, now, parent):
    if link.parent != parent:
        return "station owner disappeared"
    if link.cancel.value or (path / "STOP").exists():
        return "stop requested"
    if link.hand_error.value:
        return link.hand_error.value.decode(errors="replace")
    if link.armed.value and link.rechecking_from.value:
        return "gripper feedback unavailable during an active command"
    if now - link.pulse.value > station.watchdog_timeout:
        return "monitor heartbeat lost"
    if now - link.telemetry.value > station.input_stop_age:
        return "JAKA telemetry expired"
    if link.deadline.value and now > link.deadline.value:
        return "JAKA command progress expired"
    return None


def _watchdog(link, station, path):
    from src.safety.stop import fallback_stop, latch

    signal.signal(signal.SIGINT, signal.SIG_IGN)
    while not link.done.value:
        now = link.alive.value = time.monotonic()
        fault = guard_failure(link, station, path, now, os.getppid())
        if fault and link.armed.value:
            link.stop_reason.value = fault.encode()[:1023]
            link.cancel.value = 1
            latch(path, fault)
            # The normal SDK owner stops immediately. Recover independently
            # if it is stuck or has exited without acknowledging a stop.
            deadline = now + station.watchdog_timeout
            while (
                not link.done.value and time.monotonic() < deadline and os.getppid() == link.parent
            ):
                time.sleep(0.005)
            if not link.done.value:
                fallback_stop(station, path, include_gripper=False, include_feedback=False)
            return
        if os.getppid() != link.parent:
            return
        time.sleep(0.005)


class _PreparationCancelled(Exception):
    pass


def _home_dm(device, link, state, guard, write_guard):
    """One operator-cleared OPEN homing, using GelloJaka's native direction check."""
    from src.drivers.dm_tac_g import FEEDBACK, settled

    if (link.cleared_position is None
            or link.cleared_position.value != state["opening_permille"]):
        raise MotionStop("DM-Tac G missing clearance or jaw position changed")
    # Use two stationary preflight reads, just like the standalone tool.
    time.sleep(.04)
    guard()
    again = device.read()
    if any(again[k] != state[k] for k in ("dm_init", "dm_grasp", "opening_permille",
                                         "requested_opening_permille")):
        raise MotionStop("DM-Tac G changed before homing")
    link.publish(dict(again, status_time=time.monotonic()))
    device.home_open(guard=write_guard)
    until = time.monotonic() + 6.
    positions = []
    while time.monotonic() < until:
        time.sleep(.04)
        guard()
        # 0x0202 is uncalibrated during homing and can exceed 1000.
        init = device.register(FEEDBACK)
        if init not in (0, 1, 2):
            raise MotionStop(f"DM-Tac G invalid homing state {init}")
        if init != 1:
            link.publish(dict(driver="dm_tac_g", status_time=time.monotonic(),
                              dm_init=init, ready=False, homing=True))
            positions.clear()
            continue
        h = device.read()
        link.publish(dict(h, status_time=time.monotonic()))
        if h["dm_grasp"] in (2, 3):
            raise MotionStop("DM-Tac G obstruction or drop during homing")
        if settled(h) and h["requested_opening_permille"] == 1000:
            positions.append(h["opening_permille"])
            if len(positions) >= 3 and max(positions[-3:]) - min(positions[-3:]) <= 1:
                return
        else:
            positions.clear()
    raise MotionStop("DM-Tac G homing timeout, standstill unconfirmed")


def _read_confirmed_hold(device, link, closed, running):
    """Revalidate one missing FC03 reply at rest, without publishing cached feedback."""
    from src.drivers.dm_tac_g import ReadFrameError, holding

    baseline = link.confirmed_opening.value
    if baseline < 0 or link.armed.value:
        return device.read()
    try:
        return device.read()
    except ReadFrameError as exc:
        previous = link.snapshot()
        if not previous or not holding(previous, closed):
            raise
        stamp = previous["status_time"]
        link.rechecking_from.value = stamp

        def idle():
            return (running() and not link.armed.value and not link.paused.value
                    and link.prepared.value and link.confirmed_opening.value == baseline
                    and link.request.value == link.sent.value
                    and 0 <= time.monotonic() - stamp <= HOLD_FEEDBACK_MAX_AGE_S)

        if not idle() or abs(previous["opening_permille"] - baseline) > 1:
            raise
        # Only FC03. Any further read error, valid drop, changed opening,
        # target or configuration propagates directly to the watchdog.
        first = device.read()
        if not idle():
            raise MotionStop("DM-Tac G hold recheck interrupted or expired") from exc
        verified = device.verify_hold(first, closed, baseline_opening=baseline)
        if not idle():
            raise MotionStop("DM-Tac G hold recheck interrupted or expired") from exc
        return dict(verified, recovered_read=str(exc))


def _serial(link, hcfg, positions, path, factory=None):
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    if factory is None:
        from src.drivers.gripper import make_gripper

        factory = make_gripper
    dm = getattr(hcfg, "driver", "hande") == "dm_tac_g"
    if dm:
        from src.drivers.dm_tac_g import holding, opening, settled

    name = "DM-Tac G" if dm else "HAND-E"
    device = None
    attempted = False
    was_ready = False
    homing = False
    initial_dm = None
    clearance = link.cleared_position
    reset_limit = 5 if clearance is None else 255

    def running():
        return (
            not link.closing.value
            and not link.cancel.value
            and os.getppid() == link.parent
            and not (path / "STOP").exists()
        )

    def preparation_guard():
        motion.require_motion()
        if link.paused.value or link.closing.value or link.cancel.value:
            raise _PreparationCancelled()
        if (
            not running()
            or not link.armed.value
            or link.request.value != -1
            or (dm and time.monotonic() >= link.deadline.value)
            or time.monotonic() >= link.prepare_until.value
        ):
            raise MotionStop(f"{name} startup supervision lost")

    def setting_guard():
        preparation_guard()
        link.writes.value += 1

    def home_guard():
        nonlocal homing
        setting_guard()
        homing = True

    def command_guard():
        motion.require_motion()
        if (not running() or link.paused.value or not link.armed.value
                or link.request.value != target or target not in positions
                or (dm and not link.prepared.value)
                or time.monotonic() >= link.deadline.value):
            raise MotionStop(f"no active command for {name}")

    def activation_write(action):
        preparation_guard()
        device.write(action)
        link.writes.value += 1

    try:
        device = factory(hcfg)
        if dm:
            device.check_bus()
        idle_until = time.monotonic() + 1.0
        while running():
            reading = (_read_confirmed_hold(device, link, positions[1], running)
                       if dm and link.confirmed_opening.value >= 0 else device.read())
            state = dict(reading, status_time=time.monotonic())
            # The first status after an idle link may still report timeout.
            # Allow passive polling only, before the first healthy publication.
            if (
                not link.hand_seq.value
                and state["gFLT"] == 9
                and (state["gSTA"] == 0 or (state["gACT"] == 1 and state["gSTA"] == 3))
                and state.get("gGTO") == 0
                and state["status_time"] < idle_until
            ):
                time.sleep(0.05)
                continue
            ready = (
                state["ready"] and state["gFLT"] == 0 and state["gACT"] == 1 and state["gSTA"] == 3
            )
            # A reset hand can wait passively for operator clearance. The
            # original open-only rule remains the default for other owners.
            if dm:
                if link.initial_grasp.value == -1:
                    link.initial_grasp.value = state["dm_grasp"]
                if state["dm_grasp"] == 3:
                    link.publish(state)
                    raise MotionStop(f"DM-Tac G object dropped (dm_grasp=3, "
                                     f"opening={state['opening_permille']}/1000, "
                                     f"target={state['requested_opening_permille']}/1000)")
                if link.confirmed_opening.value >= 0 and not holding(state, positions[1]):
                    raise MotionStop("DM-Tac G confirmed grasp lost or close target changed")
                ready = state["ready"] and state["dm_init"] == 1 and not state["gFLT"]
                if not ready and not (clearance is not None and not was_ready
                                      and state["dm_init"] == 0 and state["dm_grasp"] == 1
                                      and link.request.value == -1):
                    raise MotionStop("DM-Tac G not initialized or readiness lost")
                if not attempted:
                    observed = (state["dm_init"], state["opening_permille"], state["requested_opening_permille"])
                    if initial_dm is None:
                        initial_dm = observed
                    if (initial_dm[0] != observed[0] or initial_dm[2] != observed[2]
                            or abs(initial_dm[1] - observed[1]) > 1):
                        raise MotionStop("DM-Tac G unexpected state change before first command")
                    if link.allow_held_start and link.initial_grasp.value == 2:
                        # Never accept an empty endpoint in place of the original grasp,
                        # even when the part is thinner than the endpoint tolerance.
                        if not holding(state, positions[1]):
                            raise MotionStop("DM-Tac G initial grasp lost or wrong close target")
                        if not link.prepared.value:
                            verified = device.adopt_hold(state, positions[1])
                            state = dict(verified, status_time=time.monotonic())
                            link.prepared.value = 1
                    elif ready and not settled(state):
                        raise MotionStop("DM-Tac G must start empty and at rest")
            elif not ready and not (
                not was_ready
                and state["gACT"] in (0, 1)
                and state["gSTA"] == 0
                and state["gFLT"] == 0
                and state.get("gGTO") == 0
                and 0 <= state.get("position_raw", -1) <= reset_limit
                and link.request.value == -1
            ):
                raise MotionStop(
                    f"HAND-E not activated or in fault (gACT={state['gACT']}, "
                    f"gSTA={state['gSTA']}, gFLT={state['gFLT']}, position={state.get('position_raw')})"
                )
            link.publish(state)
            if link.rechecking_from.value:
                if (link.armed.value or not running() or
                        time.monotonic() - link.rechecking_from.value > HOLD_FEEDBACK_MAX_AGE_S):
                    raise MotionStop("DM-Tac G hold recheck interrupted or expired")
                link.recovered_at.value = state["status_time"]
                link.hold_recoveries.value += 1
                link.rechecking_from.value = 0.
            if link.prepare_until.value and not link.prepared.value:
                preparation_guard()
                if dm:
                    if not ready:
                        _home_dm(device, link, state, preparation_guard, home_guard)
                        homing = False
                        preparation_guard()
                    device.prepare(guard=setting_guard)
                    state = dict(device.read(), status_time=time.monotonic())
                    if not settled(state):
                        raise MotionStop("DM-Tac G not settled after preparation")
                    initial_dm = (state["dm_init"], state["opening_permille"], state["requested_opening_permille"])
                    link.publish(state)
                elif not ready:
                    # Reuse this serial handle and the existing stop-and-verify
                    # implementation, including its four fresh open readings.
                    prepare_hand(
                        SimpleNamespace(read=device.read, write=activation_write, stop=device.stop),
                        hcfg,
                        preparation_guard,
                        link.publish,
                        allow_activation=True,
                        cleared_position=clearance.value if clearance is not None else None,
                    )
                preparation_guard()
                was_ready = True
                link.prepared.value = 1
                continue
            if not ready:
                time.sleep(0.01)
                continue
            was_ready = True
            target = link.request.value
            if target >= 0 and target != link.sent.value and running() and not link.paused.value:
                command_guard()
                if dm:
                    # Do not re-issue a closure against an already held part.
                    if state["requested_opening_permille"] != opening(target):
                        attempted = True
                        device.move(target, guard=command_guard)
                        link.writes.value += 1
                else:
                    attempted = True
                    device.write(9, target)
                    link.writes.value += 1
                link.sent.value = target
            time.sleep(0.01)
    except _PreparationCancelled:
        # prepare_hand verifies the stop if activation has begun. Any failure
        # of that verification is a MotionStop and is still propagated below.
        pass
    except BaseException as exc:  # noqa: BLE001 - publish across the process boundary
        link.hand_error.value = str(exc).encode()[:1023]
    finally:
        if device is not None:
            try:
                if homing:
                    raise MotionStop("DM-Tac G homing unconfirmed, check independent stop")
                # Stop the current action. Never issue an opening on failure.
                if attempted:
                    # A completed close can legitimately still hold the part at normal
                    # shutdown. Verify without retargeting. Keep the emergency path intact.
                    parked = (dm and link.allow_held_start and link.closing.value
                              and not link.armed.value and not link.cancel.value
                              and not link.hand_error.value and not (path / "STOP").exists()
                              and link.sent.value == link.request.value == positions[1])
                    current = device.read() if parked else None
                    if parked and current["dm_grasp"] == 3:
                        raise MotionStop("DM-Tac G object dropped at shutdown")
                    if parked and holding(current, positions[1]):
                        device.verify_hold(current, positions[1])
                    elif not device.stop().get("verified"):
                        raise MotionStop(f"{name} standstill unconfirmed")
            except BaseException as exc:  # noqa: BLE001 - publish across the process boundary
                errors = (link.hand_error.value, str(exc).encode())
                link.hand_error.value = b" / ".join(filter(None, errors))[:1023]
            finally:
                device.close()


class StationIO:
    def __init__(self, station, path, positions=None, *, wait_for_clearance=False, allow_held_start=False):
        self.cfg, self.path = station, path
        hand_cfg, raw = hand_profile(station, positions)
        self.dm = hand_cfg.driver == "dm_tac_g"
        self.positions = tuple(raw)
        self.prepare_timeout = hand_cfg.activation_timeout + 2.0
        self.link = link = Signals(wait_for_clearance=wait_for_clearance, allow_held_start=allow_held_start)
        self.watch = CTX.Process(target=_watchdog, args=(link, station, path))
        self.grip = CTX.Process(target=_serial, args=(link, hand_cfg, self.positions, path))
        self.last = None

    def __enter__(self):
        try:
            self.watch.start()
            self.grip.start()
            deadline = time.monotonic() + self.cfg.startup_timeout
            while self.snapshot() is None or not self.link.alive.value:
                if time.monotonic() > deadline or not self.watch.is_alive():
                    raise MotionStop("station IO unavailable")
                time.sleep(0.01)
            return self
        except BaseException:
            self.close()
            raise

    def snapshot(self):
        if self.link.hand_error.value:
            raise MotionStop(self.link.hand_error.value.decode(errors="replace"))
        if not self.grip.is_alive():
            raise MotionStop("gripper reader unavailable")
        sample = self.link.snapshot()
        if self.link.rechecking_from.value:
            self.last = None
            return None
        if sample:
            self.last = sample
        return self.last

    def prepare(self, guard, *, cleared_position=None):
        """Prepare through the serial owner. Only initialization needs clearance."""
        motion.require_motion()
        guard()
        link = self.link
        if not link.armed.value or link.prepare_until.value or link.request.value != -1:
            raise MotionStop("invalid gripper preparation request")
        dm = getattr(self, "dm", False)
        if dm and cleared_position is None and self.snapshot()["ready"]:
            # Prepare speed and force only. No homing clearance is granted.
            pass
        elif link.cleared_position is not None:
            if type(cleared_position) is not int or not 0 <= cleared_position <= (1000 if dm else 255):
                raise MotionStop("missing gripper operator clearance")
            link.cleared_position.value = cleared_position
        elif cleared_position is not None:
            raise MotionStop("gripper position clearance not enabled")
        link.prepare_until.value = time.monotonic() + self.prepare_timeout
        while not link.prepared.value:
            guard()
            self.snapshot()
            if time.monotonic() >= link.prepare_until.value:
                raise MotionStop("gripper preparation timed out")
            time.sleep(0.005)
        guard()
        state = self.snapshot()
        if not state or not state["ready"]:
            raise MotionStop("gripper readiness lost after preparation")
        return state

    @motion.actuator
    def request_raw(self, raw):
        link = self.link
        if (
            not link.armed.value
            or link.cancel.value
            or link.paused.value
            or (link.prepare_until.value and not link.prepared.value)
            or type(raw) is not int
            or raw not in self.positions
            or link.sent.value != link.request.value
            or time.monotonic() >= link.deadline.value
        ):
            raise MotionStop("unavailable gripper request")
        self.snapshot()
        link.request.value = raw

    def close(self):
        self.link.closing.value = 1
        if not self.link.armed.value:
            self.link.done.value = 1
        for proc in (self.grip, self.watch):
            if proc.pid:
                proc.join(2 if proc is self.grip else 4 * self.cfg.stop_call_timeout + 4)
                if proc.is_alive():
                    if proc is self.grip:
                        proc.kill()
                        proc.join()
                    raise MotionStop(f"{proc.name} failed to shut down")
                if proc.exitcode:
                    raise MotionStop(f"{proc.name} exited with {proc.exitcode}")
        if self.link.hand_error.value:
            raise MotionStop(self.link.hand_error.value.decode(errors="replace"))

    def __exit__(self, *args):
        self.close()
