"""Controller-native constant-force compliance for manual GELLO following."""
from concurrent.futures import Future
import math
from threading import Thread

import numpy as np

from src.common.safety import SafetyError
from src.control.contact_guard import check_contact_wrench
from src.drivers.hardware import checked


RESTORE_FILE = 'jaka-compliance-restore.json'
TOOL_FRAME = 0
CONSTANT_FORCE = 1
SERVO_MOTION_MODE = 6  # Observed on the 1.5.13_22_X86 controller.
Z_AXIS = 2
TRIAL_FORCE_STOP_N = 8.0
TRIAL_MOMENT_STOP_NM = 0.5
TRIAL_TRACKING_STOP_M = 0.008


def require_neutral(state, now):
    # Match require_free_space: controller contact wrench carries ~1-1.7 N of
    # thermal DC drift plus grasped-peg weight even in free space.
    check_wrench(state, now, force_stop_n=3.0, moment_stop_nm=0.3)


def require_free_space(state, now, compensated):
    check_contact_wrench(compensated, state.timestamp, now, force_stop_n=3.0, moment_stop_nm=0.3)


def check_wrench(state, now, *, force_stop_n=TRIAL_FORCE_STOP_N, moment_stop_nm=TRIAL_MOMENT_STOP_NM):
    sensor = (state.observation or {}).get('force')
    if not sensor or not sensor.get('working') or sensor.get('error') != 0:
        raise SafetyError('JAKA 恒力柔顺需要正常的六轴力传感器')
    check_contact_wrench(sensor.get('contact'), state.timestamp, now,
                         force_stop_n=force_stop_n, moment_stop_nm=moment_stop_nm)


def check_following(state, mapper, now):
    check_wrench(state, now)
    actual = mapper.chain.sensor_pose(state.q, mapper.tcp_mount)[:3, 3]
    commanded = mapper.chain.sensor_pose(mapper.command, mapper.tcp_mount)[:3, 3]
    distance = float(np.linalg.norm(actual - commanded))
    if not math.isfinite(distance) or distance > TRIAL_TRACKING_STOP_M:
        raise SafetyError(f'JAKA 恒力柔顺 TCP 跟踪差 {distance * 1000:.2f} mm，'
                          f'超过 {TRIAL_TRACKING_STOP_M * 1000:g} mm 试用限值')


def configuration(rc):
    frame = checked(rc.get_ft_ctrl_frame(), 'JAKA read force frame', True)
    axes = checked(rc.get_admit_ctrl_config(), 'JAKA read compliance parameters', True)
    if frame not in (0, 1) or len(axes) != 6 or any(
            axis['opt'] not in range(7) or axis['normal_track'] not in (0, 1)
            or not all(math.isfinite(value) for value in axis.values()) for axis in axes):
        raise SafetyError('JAKA returned an invalid force compliance configuration')
    return dict(frame=frame, axes=axes)


def read_mode(rc):
    compensation, mode = checked(rc.get_compliant_type(), 'JAKA read compliance mode', True)
    if compensation not in (0, 1) or mode not in (0, 1, 2):
        raise SafetyError(f'JAKA 柔顺状态无效：初始化={compensation}，模式={mode}')
    return compensation, mode


def require_initialized(rc):
    compensation, mode = read_mode(rc)
    if (compensation, mode) != (1, CONSTANT_FORCE):
        raise SafetyError(f'JAKA 恒力柔顺初始化读回不一致：初始化={compensation}，模式={mode}')


def require_servo_motion(state):
    controller = (state.observation or {}).get('controller_status') or {}
    if controller.get('motion_mode') != SERVO_MOTION_MODE:
        raise SafetyError(f'JAKA 恒力柔顺未确认伺服运动模式：{controller}')


def same_axis(left, right):
    return all(math.isclose(left[key], value, rel_tol=1e-6, abs_tol=1e-6) for key, value in right.items())


def apply_configuration(rc, target, current, checkpoint):
    if current['frame'] != target['frame']:
        checkpoint()
        checked(rc.set_ft_ctrl_frame(target['frame']), 'JAKA set force frame')
    for index, axis in enumerate(target['axes']):
        if not same_axis(current['axes'][index], axis):
            checkpoint()
            checked(rc.set_admit_ctrl_config(index, **axis), f'JAKA configure compliance axis {index}')
    checkpoint()
    actual = configuration(rc)
    if actual['frame'] != target['frame'] or not all(
            same_axis(left, right) for left, right in zip(actual['axes'], target['axes'])):
        raise SafetyError('JAKA 柔顺配置读回不一致')


def configure_trial(rc, previous, checkpoint):
    axes = [dict(settings, opt=0) for settings in previous['axes']]
    axes[Z_AXIS] = dict(opt=1, ft_user=50.0, ft_constant=0.0, normal_track=0, ft_rebound=1.0)
    apply_configuration(rc, dict(frame=TOOL_FRAME, axes=axes), previous, checkpoint)


def begin_enable_at_standstill(rc):
    """Initialize and enable as one operation while the worker monitors standstill."""
    result = Future()

    def select():
        try:
            # Match the pendant operation observed on the local 1.5.13 controller.
            checked(rc.set_compliant_type(1, CONSTANT_FORCE), 'JAKA initialize and enable native compliance')
            require_initialized(rc)
        except BaseException as error:
            result.set_exception(error)
        else:
            result.set_result(None)

    Thread(target=select, name='jaka-compliance-enable', daemon=True).start()
    return result


def disable_and_verify(rc, checkpoint):
    """Turn force control off after the caller has verified servo motion is off."""
    checkpoint()
    clear = rc.set_compliant_type(0, 0)
    checkpoint()
    disable = rc.disable_force_control()
    checked(clear, 'JAKA clear compliance type')
    checked(disable, 'JAKA disable force control')
    checkpoint()
    _, mode = read_mode(rc)
    if mode != 0:
        raise SafetyError(f'JAKA 恒力柔顺关闭未核验，当前模式 {mode}')


def disable_and_restore(rc, previous, checkpoint=lambda: None):
    disable_and_verify(rc, checkpoint)
    apply_configuration(rc, previous, configuration(rc), checkpoint)
