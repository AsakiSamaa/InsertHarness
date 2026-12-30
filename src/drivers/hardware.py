
"""Only this module talks to hardware. No automatic power-on or robot enable."""
from dataclasses import dataclass
from contextlib import nullcontext
import math
import json
import subprocess
import time
from src.common.safety import SafetyError, vector, fresh


def checked(result, operation, data=False):
    if not isinstance(result, (tuple, list)) or not result or result[0] != 0:
        raise SafetyError(f'{operation} failed: {result!r}')
    if data:
        if len(result) != 2:
            raise SafetyError(f'{operation}: unexpected SDK return shape: {result!r}')
        return result[1]
    return result


def flag(value, name):
    if value not in (0, 1):
        raise SafetyError(f'{name}: invalid state {value!r}')
    return bool(value)


def require_route(ip, interface):
    try:
        result = subprocess.run(['ip', '-j', 'route', 'get', ip], capture_output=True,
                                text=True, check=True, timeout=2)
    except (OSError, subprocess.SubprocessError) as error:
        raise SafetyError(f'cannot verify robot network route: {error}') from error
    routes = json.loads(result.stdout)
    if not routes or routes[0].get('dev') != interface:
        raise SafetyError(f'JAKA must use dock interface {interface}; current route: {routes}')


@dataclass
class RobotSample:
    q: list
    estop: bool
    powered: bool
    enabled: bool
    collision: bool
    drag: bool
    error: int
    timestamp: float
    observation: dict = None

    def require_ready(self):
        if self.estop or self.collision or self.drag or self.error or not self.powered or not self.enabled:
            reasons = [text for failed, text in (
                (self.estop, '急停已触发'), (not self.powered, '本体未上电'),
                (not self.enabled, '机器人未使能'), (self.collision, '碰撞状态'),
                (self.drag, '拖拽模式已开启')) if failed]
            if self.error:
                reasons.append(f'控制柜报警 {self.error} (0x{self.error:06X})')
                # JAKA official fault table: https://www.jaka.com/zh/commonQuestion
                if self.error == 0x0F0003:
                    reasons.append('当前模式下无法进行此操作；需核对报警中的模式和命令名称')
                controller = (self.observation or {}).get('controller_status') or {}
                if controller.get('errmsg'):
                    reasons.append(f'控制柜原文：{controller["errmsg"]}')
            raise SafetyError(f'JAKA not ready（不满足运动条件）：{"；".join(reasons)}; '
                              f'{self}; prepare on teach pendant, then retry')


class JakaRobot:
    def __init__(self, ip, rc=None, interface=None):
        if rc is None:
            if interface is None:
                raise SafetyError('explicit robot network interface required')
            require_route(ip, interface)
            from src.drivers.native_sdk import NativeRC
            rc = NativeRC(ip)
        self.rc = rc
        self.logged_in = False
        checked(rc.login(), 'login')
        self.logged_in = True

    def sample(self):
        # One controller packet supplies arm angles, readiness, TCP and force.
        # Its acquisition continues independently while SDK calls are in flight.
        snapshot = self.rc.status_snapshot() if hasattr(self.rc, 'status_snapshot') else nullcontext()
        with snapshot:
            return self._sample_snapshot()

    def _sample_snapshot(self):
        started = time.monotonic()
        state = checked(self.rc.get_robot_state(), 'get_robot_state', True)
        if not isinstance(state, (list, tuple)) or len(state) != 3:
            raise SafetyError(f'unsupported get_robot_state layout: {state!r}')
        q = vector(checked(self.rc.get_joint_position(), 'get_joint_position', True), 'JAKA')
        collision = flag(checked(self.rc.is_in_collision(), 'is_in_collision', True), 'collision')
        drag = flag(checked(self.rc.is_in_drag_mode(), 'is_in_drag_mode', True), 'drag')
        status = checked(self.rc.get_robot_status(), 'get_robot_status', True)
        if not isinstance(status, (list, tuple)) or not status or type(status[0]) is not int:
            raise SafetyError('unsupported get_robot_status layout')
        observation = self.rc.observation() if hasattr(self.rc, 'observation') else None
        sample = RobotSample(q.tolist(), *(flag(v, 'robot_state') for v in state),
                             collision, drag, status[0], min(started, getattr(self.rc, 'status_time', started)),
                             observation)
        # Receiver-thread result for this same pinned packet (not a dataclass
        # field, so asdict()/logging never serializes it).
        sample.derived = getattr(self.rc, 'status_derived', None)
        return sample

    def preflight(self):
        sample = self.sample()
        sample.require_ready()
        if checked(self.rc.is_in_pos(), 'is_in_pos', True) != 1:
            raise SafetyError('JAKA is still moving')
        if checked(self.rc.get_program_state(), 'get_program_state', True) != 0:
            raise SafetyError('stop the controller program on the teach pendant first')
        level = checked(self.rc.get_collision_level(), 'get_collision_level', True)
        if level not in range(1, 6):
            raise SafetyError('controller collision detection must already be enabled')
        return sample

    def configure_watchdog(self, milliseconds):
        checked(self.rc.set_network_exception_handle(milliseconds, 2), 'network disconnect MOT_ABORT')

    def enable_servo(self):
        # Select continuous position-control mode. This is not enable_robot;
        # drive power/enable remain the operator's teach-pendant responsibility.
        checked(self.rc.servo_move_enable(True), 'servo_move_enable(True)')

    def send(self, q, steps):
        # ABS = 0. Sending absolute angles as INCR would be dangerous.
        checked(self.rc.servo_j(vector(q, 'command').tolist(), 0, steps), 'servo_j(ABS)')

    def stop(self):
        """Abort, disable and leave servo mode; then verify from telemetry.

        The raised error records which SDK operations returned success, so a
        supervisor can distinguish "stop commands failed" from "stop commands
        succeeded but verification was unavailable" (for example when these
        same blocking calls stalled the controller's status stream).
        """
        errors, operations = [], {}
        for name, args in [('motion_abort', ()), ('disable_robot', ()), ('servo_move_enable', (False,))]:
            try:
                checked(getattr(self.rc, name)(*args), name)
                operations[name] = True
            except Exception as error:
                operations[name] = False
                errors.append(str(error))
        try:
            self.verify_stopped()
        except Exception as error:
            errors.append(str(error))
        if errors:
            failure = SafetyError('; '.join(errors))
            failure.stop_operations = operations
            raise failure
        return operations

    def verify_stopped(self):
        state = checked(self.rc.get_robot_state(), 'stop get_robot_state', True)
        if not isinstance(state, (tuple, list)) or len(state) != 3 or state[2] != 0:
            raise SafetyError(f'robot disable NOT confirmed: {state!r}')
        if checked(self.rc.is_in_pos(), 'stop is_in_pos', True) != 1:
            raise SafetyError('robot standstill NOT confirmed')

    def close(self):
        if self.logged_in:
            checked(self.rc.logout(), 'logout')
            self.logged_in = False
