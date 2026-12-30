"""DM-Tac G, manual v1.5 (20260601), appendix 3–4. No JAKA or tactile SDK.

The serial endpoint is selected by configuration. Only FC03 reads and the
four volatile FC06 commands below are supported. No flash, IO or A5 writes.
"""
import struct
import time

import serial

from src.drivers.hand_protocol import crc16
from src.common.safety import SafetyError

INIT, FORCE, POSITION, SPEED = 0x100, 0x101, 0x103, 0x104
FEEDBACK, DIRECTION, DEVICE_ID, IO_MODE = 0x200, 0x301, 0x302, 0x402
LIMITS = {INIT: (1, 1), FORCE: (20, 100), POSITION: (0, 1000), SPEED: (1, 1000)}
TOLERANCE = 5  # Feedback tolerance in opening permille, not millimetres.


class ReadFrameError(SafetyError):
    """An FC03 reply was missing or corrupt. Never a device alarm or FC06 failure."""


def opening(count):
    if type(count) is not int or not 0 <= count <= 255:
        raise ValueError('expected an integer closure count in [0,255]')
    return round((255 - count) * 1000 / 255)


def decode_status(init, grip, actual, target):
    if (init not in (0, 1, 2) or grip not in (0, 1, 2, 3)
            or not 0 <= actual <= 1000 or not 0 <= target <= 1000):
        raise SafetyError(f'invalid DM-Tac G feedback {init, grip, actual, target}')
    # The g* fields are compatibility signals, never native Robotiq bytes.
    # A dropped object is a fault, not a successful end-of-travel indication.
    return dict(driver='dm_tac_g', dm_init=init, dm_grasp=grip,
                opening_permille=actual, requested_opening_permille=target,
                position_raw=round((1000-actual)*255/1000),
                requested_position_raw=round((1000-target)*255/1000),
                motor_current_raw=None, ready=init == 1 and grip != 3,
                gACT=int(init != 0), gSTA=(0, 3, 1)[init],
                gGTO=int(grip in (0, 2)), gOBJ=(0, 3, 2 if target <= actual else 1, 0)[grip],
                gFLT=255 if grip == 3 else 0, fault='object dropped' if grip == 3 else None)


def settled(state):
    return (state['dm_init'] == 1 and state['dm_grasp'] == 1
            and abs(state['opening_permille'] - state['requested_opening_permille']) <= TOLERANCE)


def fully_open(state):
    return (state.get('driver') == 'dm_tac_g' and state.get('ready') and state.get('gFLT') == 0
            and state.get('requested_opening_permille') == 1000 and settled(state))


def holding(state, closed):
    """Only an obstruction in the closing direction at the configured close target."""
    return (state['ready'] and state['dm_init'] == 1 and state['gFLT'] == 0
            and state['dm_grasp'] == 2
            and state['requested_opening_permille'] == opening(closed)
            and state['opening_permille'] > state['requested_opening_permille'])


class ReleaseEcho:
    """The open target may echo before the previous grasp feedback changes."""
    def __init__(self, before, now):
        self.start = now
        self.width = before['opening_permille']
        self.grasp = before['dm_grasp']
        self.pending = self.grasp in (2, 3)

    def unchanged(self, state, now):
        # Reading a repeated sample must not extend the deadline. Once the jaws
        # move or the status changes, further contact is a new event.
        self.pending = (self.pending and 0 <= now - self.start <= .25
                        and state['dm_grasp'] == self.grasp
                        and state['opening_permille'] == self.width)
        return self.pending


class PegTargets:
    """One-way handoff from GELLO to alternating open and demonstrated close."""
    def __init__(self, state, target, sent, *, released_close=-1):
        if released_close != -1:
            if not (1 <= released_close <= 255 and target == sent == 0 and fully_open(state)):
                raise SafetyError('DM-Tac G 回抓须先确认手动全开和示教夹紧指令')
            self.closed = released_close
            return
        if not target or target != sent or not holding(state, target):
            raise SafetyError('DM-Tac G script takeover requires the last acknowledged closing grasp')
        self.closed = target

    def next_position(self, state, target, sent):
        if target == sent:
            return None  # No repeat, including while waiting for a feedback echo.
        if target == 0 and sent == self.closed and holding(state, self.closed):
            return 0
        if (target == self.closed and sent == 0 and settled(state)
                and state['requested_opening_permille'] == 1000):
            return target
        raise SafetyError('DM-Tac G invalid regrasp transition or previous target not confirmed')


class DMTacG:
    def __init__(self, cfg):
        if cfg.driver != 'dm_tac_g':
            raise ValueError('DM-Tac G requires its own profile')
        self.cfg = cfg.validate()
        self.port = serial.Serial(cfg.port, cfg.baudrate, bytesize=8, parity='N', stopbits=1,
                                  timeout=cfg.io_timeout, write_timeout=cfg.io_timeout, exclusive=True)
        self._last = 0.
        self._prepared = False
        self.last_feedback_frame = None
        self.transactions = 0

    def close(self):
        self.port.close()

    def _exchange(self, function, address, value, *, guard=None):
        if function == 6:
            if address not in LIMITS or type(value) is not int or not (
                    LIMITS[address][0] <= value <= LIMITS[address][1]):
                raise ValueError('forbidden DM-Tac G write')
        elif function != 3 or value not in (1, 3):
            raise ValueError('invalid DM-Tac G read')
        payload = struct.pack('>BBHH', self.cfg.slave_id, function, address, value)
        request = payload + crc16(payload)
        # Leave a silent gap even on a read immediately followed by a write.
        delay = self._last + max(.002, 40/self.cfg.baudrate) - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        response = bytearray()
        if guard:
            guard()
        start = time.monotonic()
        deadline = start + self.cfg.io_timeout

        def frame_error(message):
            # Do not classify an exception reply, wrong slave or write as a lost read.
            if function == 3 and bytes(response[:2]) == request[:min(2, len(response))]:
                return ReadFrameError(message)
            return SafetyError(message)

        def receive(total):
            while len(response) < total:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise frame_error('response timeout')
                self.port.timeout = remaining
                block = self.port.read(total - len(response))
                response.extend(block)
                if not block or time.monotonic() > deadline:
                    raise frame_error('response timeout')
        try:
            self.port.reset_input_buffer()
            if self.port.write(request) != len(request):
                raise SafetyError('short serial write')
            receive(3)
            if response[0] != self.cfg.slave_id or response[1] not in (function, function | 128):
                raise SafetyError('wrong station or function')
            exception = response[1] & 128
            if not exception and function == 3 and response[2] != 2*value:
                raise SafetyError('wrong register count')
            receive(5 if exception else 8 if function == 6 else 5 + 2*value)
            if crc16(response[:-2]) != response[-2:]:
                raise frame_error('CRC mismatch')
            if exception:
                raise SafetyError(f'Modbus exception {response[2]:02x}')
            if function == 6 and response != request:
                raise SafetyError('wrong write acknowledgement')
            self.transactions += 1
            if function == 3:
                if address == FEEDBACK and value == 3:
                    # The checked FC03 reply before conversion to DM or compatibility fields.
                    self.last_feedback_frame = bytes(response)
                return struct.unpack('>'+'H'*value, response[3:-2])
        except (OSError, SafetyError) as error:
            details = dict(request=request.hex(' '), response=response.hex(' '),
                           elapsed_ms=1000*(time.monotonic()-start))
            failure_type = ReadFrameError if isinstance(error, ReadFrameError) else SafetyError
            failure = failure_type(f'DM-Tac G FC{function:02d} 0x{address:04x}: {error}, {details}')
            failure.diagnostics = details
            raise failure from error
        finally:
            self._last = time.monotonic()

    def register(self, address):
        return self._exchange(3, address, 1)[0]

    def check_bus(self):
        if self.register(DEVICE_ID) != self.cfg.slave_id or self.register(IO_MODE) != 0:
            raise SafetyError('DM-Tac G ID mismatch or IO control active')

    def read(self):
        target = self.register(POSITION)
        return decode_status(*self._exchange(3, FEEDBACK, 3), target)

    def home_open(self, *, guard):
        """One-direction homing only. No position commands until it finishes."""
        self.check_bus()
        if self.register(DIRECTION) != 0:
            raise SafetyError('DM-Tac G homing direction is not OPEN')
        state = self.read()
        if state['dm_init'] != 0 or state['dm_grasp'] != 1:
            raise SafetyError(f'cannot start homing in this state: {state}')
        self._prepared = False
        self._exchange(6, INIT, 1, guard=guard)

    def prepare(self, *, guard):
        self._prepared = False
        self.check_bus()
        state = self.read()
        if not settled(state):
            raise SafetyError(f'DM-Tac G must be initialized and at rest: {state}')
        for addr, value in ((FORCE, self.cfg.force), (SPEED, self.cfg.speed)):
            if self.register(addr) != value:
                self._exchange(6, addr, value, guard=guard)
                if self.register(addr) != value:
                    raise SafetyError(f'DM-Tac G 0x{addr:04x} setting readback failed')
        self._prepared = True

    def adopt_hold(self, first, closed):
        """Validate an existing hold using FC03 only. Never retune a loaded gripper."""
        self._prepared = False
        last = self.verify_hold(first, closed)
        self._prepared = True
        return last

    def verify_hold(self, first, closed, *, baseline_opening=None):
        """Read back the profile and three samples without enabling commands."""
        if first['dm_grasp'] == 3:
            raise SafetyError('DM-Tac G object dropped (dm_grasp=3)')
        if not holding(first, closed):
            raise SafetyError(f'DM-Tac G no closing grasp to resume: {first}')
        widths = [first['opening_permille']]
        if baseline_opening is not None:
            widths.append(baseline_opening)
            if max(widths) - min(widths) > 1:
                raise SafetyError('DM-Tac G jaw opening changed since confirmed grasp')
        for addr, expected in ((FORCE, self.cfg.force), (SPEED, self.cfg.speed)):
            actual = self.register(addr)
            if actual != expected:
                raise SafetyError(f'DM-Tac G 0x{addr:04x} is {actual}, expected {expected}. '
                                  'Cannot change settings while holding a part')
        for _ in range(2):
            time.sleep(.02)
            state = self.read()
            if state['dm_grasp'] == 3:
                raise SafetyError('DM-Tac G object dropped')
            if not holding(state, closed):
                raise SafetyError(f'DM-Tac G grasp lost or target changed: {state}')
            widths.append(state['opening_permille'])
            if max(widths) - min(widths) > 1:
                raise SafetyError('DM-Tac G jaw opening changed during hold verification')
        return state

    def move(self, position, *, guard):
        if not self._prepared:
            raise SafetyError('DM-Tac G was not prepared')
        self._exchange(6, POSITION, opening(position), guard=guard)

    def open_after_drop(self, first, *, guard):
        """Supervised empty release only. Never enable move() or reset the device."""
        self._prepared = False
        width = first['opening_permille']
        if (first['dm_init'] != 1 or first['dm_grasp'] != 3
                or width != first['requested_opening_permille'] or width >= 1000):
            raise SafetyError('掉件后开度与目标不符或已全开，请现场检查')
        self.check_bus()
        if (self.cfg.force != 20 or self.cfg.speed > 30 or self.register(DIRECTION) != 0
                or self.register(FORCE) != self.cfg.force or self.register(SPEED) != self.cfg.speed):
            raise SafetyError('掉件后夹爪设置不符，不自动调整力度、速度或方向')
        for _ in range(4):
            time.sleep(.08)
            if self.read() != first:
                raise SafetyError('掉件后夹爪反馈发生变化，取消张开')
        self._exchange(6, POSITION, opening(0), guard=guard)

    def stop(self):
        """No dedicated stop register. Retarget once to measured position if moving.

        Never reset/re-home, reverse a grasp, or command during homing. Report
        an unverified stop on unavailable feedback or unresolved motion.
        """
        state = self.read()
        if state['dm_init'] != 1 or state['dm_grasp'] in (2, 3):
            raise SafetyError(f'DM-Tac G standstill not confirmed, no release requested: {state}')
        if not settled(state):
            self._exchange(6, POSITION, state['opening_permille'])
        deadline = time.monotonic() + .45
        previous = None
        while time.monotonic() < deadline:
            time.sleep(.035)
            state = self.read()
            if settled(state):
                if previous is not None and abs(state['opening_permille']-previous) <= 1:
                    return dict(verified=True, status=state, method='measured_standstill')
                previous = state['opening_permille']
            else:
                previous = None
        raise SafetyError(f'DM-Tac G still moving or target unconfirmed: {state}')
