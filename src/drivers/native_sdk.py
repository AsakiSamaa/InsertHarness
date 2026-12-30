"""Typed C bindings for JAKA SDK 2.1.1 / controller 1.5.13.

The old vendor Python extension targets Python 3.5 and cannot safely be loaded
into Python 3.10. These bindings use the simple vendor C ABI types. The unstable
RobotStatus structure is deliberately avoided in favor of TCP JSON telemetry.
There is intentionally no power_on or enable_robot binding.
"""
import ctypes as C
import codecs
from contextlib import contextmanager
import json
import math
from src.common.telemetry import TelemetryError
from src.paths import WORKSPACE_ROOT
import platform
import select
import socket
import struct
import time


class RobotState(C.Structure):
    _fields_ = [('estoped', C.c_int), ('powered', C.c_int), ('enabled', C.c_int)]


class JointValue(C.Structure):
    _fields_ = [('values', C.c_double * 6)]


class AdmitCtrlType(C.Structure):
    _fields_ = [('opt', C.c_int), ('ft_user', C.c_double), ('ft_rebound', C.c_double),
                ('ft_constant', C.c_double), ('normal_track', C.c_int)]


class RobotAdmitCtrl(C.Structure):
    _fields_ = [('axes', AdmitCtrlType * 6)]


def joints_from_status(status):
    """Joint angles in radians from one controller packet (reported in degrees)."""
    q = status.get('joint_actual_position')
    if (not isinstance(q, list) or len(q) != 6
            or any(type(v) not in (int, float) or not math.isfinite(v) for v in q)):
        raise RuntimeError(f'invalid controller joint_actual_position: {q!r}')
    return [math.radians(v) for v in q]


def observation_from_status(status, status_time):
    """Pure parser shared by the SDK owner and the status receiver thread."""
    def six(value, name):
        if (not isinstance(value, list) or len(value) != 6 or
                any(type(v) not in (int, float) or not math.isfinite(v) for v in value)):
            raise RuntimeError(f'invalid {name} telemetry')
        return list(value)
    tcp = six(status.get('actual_position'), 'TCP')
    sensor = status.get('torqsensor')
    force = None
    if sensor is not None:
        if not isinstance(sensor, list) or len(sensor) < 2 or len(sensor[1]) < 4:
            raise RuntimeError('invalid force sensor telemetry')
        values = sensor[1]
        if type(values[0]) is not int or values[0] not in (0, 1) or type(values[1]) is not int:
            raise RuntimeError('invalid force sensor status')
        force = dict(working=bool(values[0]), error=values[1],
                     contact=six(values[2], 'sensor contact wrench'),
                     raw=six(values[3], 'sensor raw wrench'), setup=sensor[0])
    return dict(tcp=[v/1000 for v in tcp[:3]] + [math.radians(v) for v in tcp[3:]],
                tcp_controller=tcp, force=force, telemetry_time=status_time,
                # Preserve controller wording and raw mode values for fault
                # diagnosis; do not infer readiness from undocumented modes.
                controller_status={key: status[key] for key in
                    ('errcode', 'errmsg', 'task_state', 'task_mode', 'interp_state',
                     'motion_mode', 'paused', 'protective_stop', 'rapidrate') if key in status},
                tool_id=status.get('current_tool_id'), user_id=status.get('current_user_id'))


class NativeRC:
    # SDK 2.1.1 / controller 1.5.13_22_X86: successful local servo sessions
    # report task_mode=1. This is a version-specific observed requirement, not
    # an interpretation of the task-mode enumeration in newer vendor manuals.
    expected_servo_task_mode = 1
    primary_10004 = False
    # Throttle libjakaAPI.so's unused background status poller (parse_state_msg).
    # Without a delay the SDK also polls data_request continuously. This is a
    # separate client from the primary Python reader (10000 or 10004).
    # The controller's network_timeout_ms watchdog (default 200 ms) monitors this
    # heartbeat and fires MOT_ABORT (0x10F0016) if the gap exceeds network_timeout_ms,
    # so keep the interval well below 200 ms: 80 ms (12.5 Hz) cuts SDK polling by
    # ~87% while leaving a 2.5x margin under 200 ms and bounding logout to <=80 ms.
    sdk_status_poll_interval_ms = 80.0

    def __init__(self, ip):
        if platform.system() != 'Linux' or platform.machine() != 'x86_64':
            raise RuntimeError('bundled JAKA SDK requires Linux x86_64')
        self.ip = ip
        path = WORKSPACE_ROOT / 'sdk' / 'jaka_2_1_1'
        # Explicit filenames keep .venv's incompatible SDK 2.2.2 out of this process.
        self.lib = C.CDLL(str(path / 'libjakaAPI.so'), mode=C.RTLD_LOCAL)
        self.handle = C.c_int(-1)
        self.telemetry = None
        self.buffer = ''
        self.status = None
        self.status_time = 0
        self._background_telemetry = True
        self._status_stream = None
        # Optional receiver-thread hook (see LatestTelemetry.derive); its
        # result for the packet last read is exposed as status_derived.
        self.status_hook = None
        self.status_derived = None
        ptr = C.POINTER(C.c_int)
        signatures = {
            'create_handler': [C.c_char_p, ptr], 'destory_handler': [ptr],
            'get_robot_state': [ptr, C.POINTER(RobotState)],
            'get_joint_position': [ptr, C.POINTER(JointValue)],
            'set_network_exception_handle': [ptr, C.c_float, C.c_int],
            'servo_move_enable': [ptr, C.c_int],
            'servo_j_extend': [ptr, C.POINTER(JointValue), C.c_int, C.c_uint],
            'motion_abort': [ptr], 'disable_robot': [ptr],
            'get_compliant_type': [ptr, ptr, ptr], 'set_compliant_type': [ptr, C.c_int, C.c_int],
            'disable_force_control': [ptr],
            'get_ft_ctrl_frame': [ptr, ptr], 'set_ft_ctrl_frame': [ptr, C.c_int],
            'get_admit_ctrl_config': [ptr, C.POINTER(RobotAdmitCtrl)],
            # The SDK 2.1.1 C export takes doubles, as confirmed by its binary
            # and the matching C++ header. The bundled C header declares ints.
            'set_admit_ctrl_config': [ptr, C.c_int, C.c_int, C.c_double, C.c_double,
                                      C.c_int, C.c_double],
            'get_sdk_version': [ptr, C.c_char_p],
            'set_status_data_update_time_interval': [ptr, C.c_float],
            'set_rapidrate': [ptr, C.c_double],
            'get_rapidrate': [ptr, C.POINTER(C.c_double)],
            'joint_move_extend': [ptr, C.POINTER(JointValue), C.c_int, C.c_int,
                                  C.c_double, C.c_double, C.c_double, C.c_void_p],
        }
        for name in ('is_in_pos', 'is_in_collision', 'is_in_drag_mode',
                     'get_program_state', 'get_collision_level'):
            signatures[name] = [ptr, ptr]
        for name, arguments in signatures.items():
            function = getattr(self.lib, name)
            function.argtypes = arguments
            function.restype = C.c_int

    def login(self):
        result = self.lib.create_handler(self.ip.encode('ascii'), C.byref(self.handle))
        if result == 0:
            code, version = self.get_sdk_version()
            if code != 0 or 'V2.1.1' not in version:
                self.lib.destory_handler(C.byref(self.handle))
                raise RuntimeError(f'unexpected SDK binary loaded: {code}, {version!r}')
            interval_code, = self.set_status_data_update_time_interval(self.sdk_status_poll_interval_ms)
            if interval_code != 0:
                self.lib.destory_handler(C.byref(self.handle))
                raise RuntimeError(f'failed to throttle SDK status polling: {interval_code}')
        return (result,)

    def logout(self):
        if getattr(self, '_status_stream', None) is not None:
            self._status_stream.close()
            self._status_stream = None
        capture_error = None
        if getattr(self, '_sync_capture', None) is not None:
            try:
                self.stop_sync_capture()
            except Exception as error:
                capture_error = error
        if self.telemetry is not None:
            self.telemetry.close()
            self.telemetry = None
        result = (self.lib.destory_handler(C.byref(self.handle)),)
        if capture_error is not None:
            raise capture_error
        return result

    def start_sync_capture(self, directory):
        """Opt-in audit of this receiver's raw packets; never opens a second socket."""
        if getattr(self, '_sync_capture', None) is not None:
            raise RuntimeError('sync capture already started')
        from src.drivers.telemetry_tap import TelemetryTap
        tap = TelemetryTap(directory)
        self._sync_capture = tap
        self.raw_packet_observer = tap.submit_batch
        stream = getattr(self, '_status_stream', None)
        if stream is not None:
            stream.set_raw_packet_observer(tap.submit_batch)
        return tap.snapshot()

    def check_sync_capture(self):
        tap = getattr(self, '_sync_capture', None)
        if tap is None:
            raise RuntimeError('sync capture not started')
        tap.check_health()
        return tap.health_snapshot()

    def stop_sync_capture(self):
        tap = getattr(self, '_sync_capture', None)
        if tap is None:
            return None
        self.raw_packet_observer = None
        stream = getattr(self, '_status_stream', None)
        if stream is not None:
            stream.set_raw_packet_observer(None)
        try:
            return tap.close()
        finally:
            self._sync_capture = None

    def get_sdk_version(self):
        buffer = C.create_string_buffer(256)
        result = self.lib.get_sdk_version(C.byref(self.handle), buffer)
        return result, buffer.value.decode('ascii')

    def _status_flag(self, key, *, refresh=True):
        if refresh:
            self.get_robot_status()
        value = self.status.get(key)
        if type(value) not in (bool, int) or value not in (0, 1):
            raise RuntimeError(f'invalid controller telemetry flag {key}: {value!r}')
        return int(value)

    def get_robot_state(self):
        # On this 1.5.13 controller, SDK 2.1.1 get_robot_state reports enabled=0
        # even while the controller's TCP status reports enabled=true. Use the
        # fresh controller status for readiness AND stop verification instead.
        self.get_robot_status()
        return 0, tuple(self._status_flag(key, refresh=False)
                        for key in ('emergency_stop', 'powered_on', 'enabled'))

    def get_joint_position(self):
        # On this controller the SDK getter takes ~51 ms. The receive-only
        # status stream already contains joint angles (DEGREES, unlike SDK rad).
        # Do not put that synchronous request in the teleoperation loop.
        self.get_robot_status()
        return 0, joints_from_status(self.status)

    def get_joint_position_sdk(self):
        """Slow read-only cross-check for diagnostics; never used in the servo loop."""
        q = JointValue()
        result = self.lib.get_joint_position(C.byref(self.handle), C.byref(q))
        return result, list(q.values)

    def observation(self):
        """One fresh controller packet; TCP SI units plus unmodified sensor channels."""
        self.get_robot_status()
        return observation_from_status(self.status, self.status_time)

    def get_robot_status(self):
        if getattr(self, '_snapshot_depth', 0):
            if getattr(self, '_status_stream', None) is not None:
                self._status_stream.check_health()
            # SDK getters below may take time. A pinned packet must still meet
            # the same freshness limit; reading it does not renew its timestamp.
            from src.drivers.status_stream import STREAM_MAX_AGE
            if time.monotonic() - self.status_time > STREAM_MAX_AGE:
                raise self._snapshot_error('JAKA pinned telemetry is stale')
            return self._status_result()
        if self.primary_10004 or getattr(self, '_background_telemetry', False):
            if self._status_stream is None:
                if self.primary_10004:
                    from src.drivers.status_10004 import Latest10004 as Receiver
                else:
                    from src.drivers.status_stream import LatestTelemetry as Receiver
                self._status_stream = Receiver(self.ip, derive=self._derive,
                    raw_packet_observer=getattr(self, 'raw_packet_observer', None))
            self.status, self.status_time, self.telemetry_metrics_snapshot = self._status_stream.read()
            self.status_derived = self._status_stream.last_read_derived
            return self._status_result()
        return self._poll_robot_status()

    def _derive(self, status, stamp):
        hook = getattr(self, 'status_hook', None)
        return hook(status, stamp) if hook is not None else None

    @contextmanager
    def status_snapshot(self):
        """Pin one received packet for q, readiness, TCP and wrench together."""
        self.get_robot_status()
        self._snapshot_depth = getattr(self, '_snapshot_depth', 0) + 1
        try:
            yield
        finally:
            self._snapshot_depth -= 1

    def _snapshot_error(self, message):
        if getattr(self, '_status_stream', None) is not None:
            detail = dict(self.telemetry_metrics_snapshot)
            detail['status_age_ms'] = (time.monotonic() - self.status_time) * 1000
            return TelemetryError(message, detail)
        now = time.monotonic()
        return self._telemetry_error(message, now, 0)

    def _status_result(self):
        error = self.status['errcode']
        return 0, [int(error, 0) if isinstance(error, str) else int(error)]

    def _poll_robot_status(self):
        # Vendor repository's RobotStatus header is incompatible with its binary.
        # Receive the controller's JSON status instead of touching that C struct.
        # TCP 10000 is receive-only; no command is sent on this socket.
        if self.telemetry is None:
            self.telemetry = socket.create_connection((self.ip, 10000), timeout=.2)
            self.telemetry.settimeout(.2)
        started = time.monotonic()
        if not hasattr(self, 'telemetry_metrics'):
            self.telemetry_metrics = dict(last_poll=started, last_receive=None,
                                          received_bytes=0, parsed_frames=0, parse_error=None,
                                          recent_receive_gaps_ms=[], quickack=False)
            self._utf8_decoder = codecs.getincrementaldecoder('utf-8')()
            self._json_decoder = json.JSONDecoder()
        metrics = self.telemetry_metrics
        poll_gap = started - metrics['last_poll']
        metrics['last_poll'] = started
        decoder = self._json_decoder
        for _ in range(32):
            if self.status is None:
                remaining = .2 - (time.monotonic() - started)
                if remaining <= 0 or not select.select([self.telemetry], [], [], remaining)[0]:
                    raise self._telemetry_error('JAKA initial telemetry timed out', started, poll_gap)
            elif not select.select([self.telemetry], [], [], 0)[0]:
                break
            observer = getattr(self, 'raw_packet_observer', None)
            data = self.telemetry.recv(16384)
            received_ns = time.monotonic_ns() if observer is not None else None
            if not data:
                raise self._telemetry_error('JAKA telemetry disconnected', started, poll_gap)
            received_at = time.monotonic()
            if metrics['last_receive'] is not None:
                gaps = metrics['recent_receive_gaps_ms']
                gaps.append((received_at - metrics['last_receive']) * 1000)
                del gaps[:-32]
            metrics['last_receive'] = received_at
            metrics['received_bytes'] += len(data)
            # This socket only receives status. Prompt ACKs may reduce peer
            # buffering; no system-wide TCP or network-interface change.
            # QUICKACK is transient and therefore re-armed after each recv.
            if getattr(self, 'quickack', False):
                try:
                    self.telemetry.setsockopt(socket.IPPROTO_TCP, socket.TCP_QUICKACK, 1)
                    metrics['quickack'] = True
                except (OSError, AttributeError) as error:
                    metrics['quickack'] = False
                    metrics['quickack_error'] = str(error)
            self.buffer += self._utf8_decoder.decode(data)
            if len(self.buffer) > 131072:
                raise RuntimeError('JAKA telemetry frame exceeds bound')
            captured_packets = [] if observer is not None else None
            while self.buffer.strip():
                self.buffer = self.buffer.lstrip()
                try:
                    status, end = decoder.raw_decode(self.buffer)
                except json.JSONDecodeError as error:
                    metrics['parse_error'] = dict(message=error.msg, position=error.pos)
                    break
                if not isinstance(status, dict) or 'errcode' not in status:
                    raise RuntimeError('invalid JAKA telemetry frame')
                if captured_packets is not None:
                    captured_packets.append((status, self.buffer[:end]))
                self.status = status
                self.status_time = received_at
                metrics['parsed_frames'] += 1
                metrics['parse_error'] = None
                self.buffer = self.buffer[end:]
            if captured_packets:
                # Only a bounded queue put runs in the receive thread. Every
                # decoded packet from this recv keeps the SAME receive time.
                observer(captured_packets, received_ns)
        from src.drivers.status_stream import STREAM_MAX_AGE
        if self.status is None or time.monotonic() - self.status_time > STREAM_MAX_AGE:
            raise self._telemetry_error('JAKA telemetry is stale', started, poll_gap)
        return self._status_result()

    def _telemetry_error(self, message, started, poll_gap):
        """Collect evidence only on failure; never refresh a stale sample or retry motion."""
        now = time.monotonic()
        metrics = self.telemetry_metrics
        diagnostic = dict(status_age_ms=(now-self.status_time)*1000 if self.status is not None else None,
                          last_receive_age_ms=(now-metrics['last_receive'])*1000
                              if metrics['last_receive'] is not None else None,
                          pending_json_bytes=len(self.buffer.encode('utf-8')),
                          buffer_prefix=self.buffer[:256], parse_error=metrics['parse_error'],
                          received_bytes=metrics['received_bytes'], parsed_frames=metrics['parsed_frames'],
                          poll_gap_ms=poll_gap*1000, read_call_ms=(now-started)*1000,
                          recent_receive_gaps_ms=list(metrics.get('recent_receive_gaps_ms', [])),
                          quickack=metrics.get('quickack', False))
        if metrics.get('quickack_error'):
            diagnostic['quickack_error'] = metrics['quickack_error']
        diagnostic.update(self._kernel_tcp_diagnostics())
        return TelemetryError(message, diagnostic)

    def telemetry_diagnostics(self):
        """Compare the last consumer snapshot with current kernel receive timing."""
        diagnostic = dict(getattr(self, 'telemetry_metrics_snapshot', {}))
        stream = getattr(self, '_status_stream', None)
        receiver = stream.parser if stream is not None else self
        diagnostic.update(receiver._kernel_tcp_diagnostics())
        return diagnostic

    def _kernel_tcp_diagnostics(self):
        try:
            # Linux tcp_info offsets from /usr/include/linux/tcp.h. These are
            # observations of this existing socket, not socket/network settings.
            info = self.telemetry.getsockopt(socket.IPPROTO_TCP, socket.TCP_INFO, 192)
            tcp = dict(state=info[0],
                last_data_receive_age_ms=struct.unpack_from('=I',info,52)[0],
                rtt_us=struct.unpack_from('=I',info,68)[0])
            if len(info) >= 136:
                tcp['bytes_received'] = struct.unpack_from('=Q', info, 128)[0]
            return {'kernel_tcp': tcp}
        except (OSError, AttributeError, struct.error, IndexError) as error:
            return {'kernel_tcp_unavailable': str(error)}

    def _get_int(self, name):
        value = C.c_int()
        result = getattr(self.lib, name)(C.byref(self.handle), C.byref(value))
        return result, value.value

    def is_in_pos(self):
        # Read directly from the pinned telemetry stream so standstill
        # checks never block on libjakaAPI.so's throttled background poller.
        return 0, self._status_flag('inpos')

    def is_in_collision(self):
        # Matches BIFClass::parse_single_msg (protective_stop -> is_in_collision)
        # while staying synchronized with the same pinned telemetry packet.
        return 0, self._status_flag('protective_stop')

    def is_in_drag_mode(self):
        # Matches BIFClass::parse_single_msg (drag_status -> is_in_drag_mode)
        # while staying synchronized with the same pinned telemetry packet.
        return 0, self._status_flag('drag_status')

    def get_program_state(self): return self._get_int('get_program_state')
    def get_collision_level(self): return self._get_int('get_collision_level')

    def set_status_data_update_time_interval(self, milliseconds):
        return (self.lib.set_status_data_update_time_interval(C.byref(self.handle), float(milliseconds)),)

    def set_network_exception_handle(self, milliseconds, action):
        # Keep the SDK's background heartbeat well below the controller's
        # network watchdog timeout so MOT_ABORT (0x10F0016) cannot false-trigger.
        if milliseconds > 0:
            safe_interval = min(self.sdk_status_poll_interval_ms, max(10.0, float(milliseconds) * 0.4))
            if safe_interval < self.sdk_status_poll_interval_ms:
                code, = self.set_status_data_update_time_interval(safe_interval)
                if code != 0:
                    return (code,)
        return (self.lib.set_network_exception_handle(C.byref(self.handle), milliseconds, action),)

    def servo_move_enable(self, enabled):
        return (self.lib.servo_move_enable(C.byref(self.handle), int(enabled)),)

    def get_compliant_type(self):
        compensation, mode = C.c_int(-1), C.c_int(-1)
        code = self.lib.get_compliant_type(C.byref(self.handle), C.byref(compensation), C.byref(mode))
        return code, (compensation.value, mode.value)

    def set_compliant_type(self, compensation, mode):
        return (self.lib.set_compliant_type(C.byref(self.handle), compensation, mode),)

    def disable_force_control(self):
        return (self.lib.disable_force_control(C.byref(self.handle)),)

    def get_ft_ctrl_frame(self):
        return self._get_int('get_ft_ctrl_frame')

    def set_ft_ctrl_frame(self, frame):
        return (self.lib.set_ft_ctrl_frame(C.byref(self.handle), frame),)

    def get_admit_ctrl_config(self):
        config = RobotAdmitCtrl()
        code = self.lib.get_admit_ctrl_config(C.byref(self.handle), C.byref(config))
        return code, [{name: getattr(axis, name) for name, _ in AdmitCtrlType._fields_}
                      for axis in config.axes]

    def set_admit_ctrl_config(self, axis, *, opt, ft_user, ft_constant, normal_track, ft_rebound):
        return (self.lib.set_admit_ctrl_config(C.byref(self.handle), axis, opt, ft_user,
                                              ft_constant, normal_track, ft_rebound),)

    def servo_j(self, q, move_mode, steps):
        if getattr(self, '_status_stream', None) is not None:
            self._status_stream.check_health()
        joints = JointValue((C.c_double * 6)(*q))
        return (self.lib.servo_j_extend(C.byref(self.handle), C.byref(joints), move_mode, steps),)

    def clear_error(self):
        return (self.lib.clear_error(C.byref(self.handle)),)

    def motion_abort(self):
        return (self.lib.motion_abort(C.byref(self.handle)),)

    def disable_robot(self):
        return (self.lib.disable_robot(C.byref(self.handle)),)

    def set_rapidrate(self, rate):
        return (self.lib.set_rapidrate(C.byref(self.handle), rate),)

    def get_rapidrate(self):
        value = C.c_double()
        result = self.lib.get_rapidrate(C.byref(self.handle), C.byref(value))
        return result, value.value

    def joint_move(self, q, speed, acceleration):
        joints = JointValue((C.c_double * 6)(*q))
        return (self.lib.joint_move_extend(C.byref(self.handle), C.byref(joints), 0, 0,
                                          speed, acceleration, 0.0, None),)
