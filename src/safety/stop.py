
"""Separate SDK worker, progress watchdog, latched stop and bounded fallback stop."""
from contextlib import contextmanager
from dataclasses import asdict
import fcntl
import json
import multiprocessing as mp
import os
from pathlib import Path
import signal
import time
from src.common.safety import SafetyError
from src.drivers.hardware import JakaRobot, checked
from src.drivers.gripper import GripperConfig, make_gripper, bounded_gripper_stop
from src.control import jaka_compliance

CTX = mp.get_context('spawn')


def runtime_path():
    path = Path(os.environ.get('XDG_RUNTIME_DIR', '/tmp')) / f'gello-jaka-{os.getuid()}'
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    if path.is_symlink() or path.stat().st_uid != os.getuid():
        raise SafetyError(f'unsafe runtime directory: {path}')
    return path


@contextmanager
def exclusive(path):
    with open(path, 'a') as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise SafetyError(f'another session/action owns {path}') from error
        yield


def write_json(path, data):
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def identity(pid):
    try:
        # comm may contain spaces/parentheses. starttime is field 22.
        return Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()[19]
    except FileNotFoundError:
        return None


def kill_owned(pid, birth):
    if birth is not None and identity(pid) == birth:
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def latch(path, reason):
    (path / 'STOP').write_text(reason + '\n')


def operation(connection, cfg, action, robot_factory=JakaRobot):
    """A disposable process bounds even a native SDK call that hangs with the GIL held."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    device = None
    try:
        if action == 'gripper_probe':
            device=make_gripper(GripperConfig(**cfg.gripper).validate(cfg))
            result=device.read()
        else:
            device = robot_factory(cfg.robot_ip, interface=cfg.robot_interface)
            if action == 'probe':
                result = asdict(device.sample())
                result['collision_level'] = checked(device.rc.get_collision_level(), 'collision level', True)
                result['program_state'] = checked(device.rc.get_program_state(), 'program state', True)
                if hasattr(device.rc, 'get_sdk_version'):
                    result['sdk_version'] = checked(device.rc.get_sdk_version(), 'SDK version', True)
            elif action == 'abort':
                checked(device.rc.motion_abort(), 'fallback motion_abort')
                result = 'motion aborted'
            elif action == 'disable':
                checked(device.rc.disable_robot(), 'fallback disable_robot')
                result = 'drive disabled'
            elif action == 'servo_off':
                checked(device.rc.servo_move_enable(False), 'fallback servo_move_enable(False)')
                result = 'servo off'
            elif action == 'verify':
                device.verify_stopped()
                result = 'disabled and in-position'
            elif isinstance(action, tuple) and action[0] == 'restore_jaka_compliance':
                restore_path = Path(action[1])
                saved = json.loads(restore_path.read_text())
                if saved['robot_ip'] != cfg.robot_ip:
                    raise SafetyError('JAKA compliance restore belongs to a different controller')
                device.verify_stopped()
                jaka_compliance.disable_and_restore(device.rc, saved['configuration'])
                restore_path.unlink()
                result = 'controller compliance off and original configuration restored'
            else:
                raise ValueError(action)
        connection.send({'ok': True, 'result': result})
    except BaseException as error:
        connection.send({'ok': False, 'error': f'{type(error).__name__}: {error}'})
    finally:
        if device is not None:
            try:
                device.close()
            except BaseException:
                pass
        connection.close()


def bounded_operation(cfg, action, timeout, robot_factory=JakaRobot):
    receive, send = CTX.Pipe(duplex=False)
    process = CTX.Process(target=operation, args=(send, cfg, action, robot_factory))
    process.start()
    send.close()
    result = {'ok': False, 'error': f'{action} timed out after {timeout}s'}
    try:
        if receive.poll(timeout):
            try:
                result = receive.recv()
            except EOFError:
                result = {'ok': False, 'error': f'{action}: SDK process exited without a result'}
    finally:
        # Includes bounded cleanup; successful data is still valid if logout hangs.
        process.join(0.1)
        if process.is_alive():
            process.kill()
            process.join(0.5)
        receive.close()
    return result


def stop_saved_gripper(path):
    info_file=path/'session.json'
    if not info_file.exists():return None
    info=json.loads(info_file.read_text())
    if not info.get('gripper_pid') or info.get('preview'):return None
    config=info.get('config',{}).get('gripper')
    if not config:return None
    # The independent process observes STOP itself, even if the JAKA worker was
    # killed. If it cannot exit, release its serial port before a bounded stop.
    pid,birth=info['gripper_pid'],info.get('gripper_birth')
    deadline=time.monotonic()+.8
    while birth is not None and identity(pid)==birth and time.monotonic()<deadline:time.sleep(.01)
    kill_owned(pid,birth)
    result_file=path/'gripper-session.json'
    if result_file.exists():
        result=json.loads(result_file.read_text())
        if not result.get('started') or result.get('verified'):return result
    result=dict(started=True,**bounded_gripper_stop(GripperConfig(**config).validate()))
    write_json(result_file,result)
    return result


def fallback_stop(cfg, path, robot_factory=JakaRobot, *, include_gripper=True, include_feedback=False,
                  commands_acknowledged=False):
    """Independent bounded stop. ``commands_acknowledged`` means the worker's
    own abort/disable/servo-off all returned success; then a single fresh
    verification is tried first, and the full sequence runs only if it fails."""
    with exclusive(path / 'stop.lock'):
        if include_feedback:
            raise ValueError('no teleoperation feedback process in InsertHarness')
        results = {}
        if commands_acknowledged:
            results['verify'] = bounded_operation(cfg, 'verify', cfg.stop_call_timeout, robot_factory)
        if not results.get('verify', {}).get('ok'):
            results = {action: bounded_operation(cfg, action, cfg.stop_call_timeout, robot_factory)
                       for action in ('abort', 'disable', 'servo_off', 'verify')}
        result = {'verified': all(item['ok'] for item in results.values()), 'operations': results}
        result['robot_verified']=result['verified']
        restore_path = path / jaka_compliance.RESTORE_FILE
        if restore_path.exists():
            if result['robot_verified']:
                result['jaka_compliance'] = bounded_operation(
                    cfg, ('restore_jaka_compliance', str(restore_path)), cfg.stop_call_timeout, robot_factory)
            else:
                result['jaka_compliance'] = {'ok': False, 'error': 'robot stop not confirmed'}
            result['verified'] &= result['jaka_compliance']['ok']
        if include_gripper:
            grip=stop_saved_gripper(path)
            if grip is not None:
                result['gripper']=grip
                if grip.get('started') and not grip.get('verified'):result['verified']=False
        write_json(path / 'stop-result.json', result)
        return result
