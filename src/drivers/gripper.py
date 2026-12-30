
"""Gripper supervision and HAND-E RTU control, isolated from the JAKA SDK.

Protocol source: Robotiq Hand-E Instruction Manual, section 4 (Control).
FC04 reads status; FC16 writes exactly registers 0x03E8..0x03EA.
Activation can move the fingers. Only an executed teleoperation start requests it.
"""
from dataclasses import dataclass
import math
import multiprocessing as mp
from pathlib import Path
import time
from src.drivers.hand_protocol import crc16, decode_response, status_request
from src.common.safety import SafetyError

CTX = mp.get_context('spawn')


@dataclass(frozen=True)
class GripperConfig:
    port: str
    joint_id: int
    open_degrees: float
    closed_degrees: float
    baudrate: int = 115200
    slave_id: int = 9
    speed: int = 64
    force: int = 32
    period: float = .05
    # Measured 2026-11-09 (6652 FC04 reads): reply p50 2.8 ms, max 4.5 ms, but
    # ~1 in 6600 requests gets NO reply at all, even after 100 ms. Waiting
    # longer cannot recover a lost frame; re-sending can. io_timeout is the
    # total budget of one exchange including retries.
    io_timeout: float = .08
    io_attempt_timeout: float = .02
    io_retries: int = 2
    input_timeout: float = .20
    activation_timeout: float = 12
    max_counts_per_second: float = 80
    input_margin_degrees: float = 5
    deadband_counts: int = 4
    input_cutoff_hz: float = 1.0
    min_command_counts: int = 3
    contact_release_counts: int = 6
    driver: str = 'hande'
    peg_jaw_angle_deg: float | None = None

    def validate(self, arm=None):
        if self.driver not in ('hande', 'dm_tac_g'):
            raise ValueError('unknown gripper driver')
        if self.peg_jaw_angle_deg is not None and (
                type(self.peg_jaw_angle_deg) not in (float, int) or not -180 <= self.peg_jaw_angle_deg <= 180):
            raise ValueError('peg_jaw_angle_deg must be a finite angle in [-180, 180]')
        for name in ('open_degrees','closed_degrees','period','io_timeout','io_attempt_timeout','input_timeout',
                     'activation_timeout','max_counts_per_second','input_margin_degrees','input_cutoff_hz'):
            if type(getattr(self,name)) not in (int,float) or not math.isfinite(getattr(self,name)):
                raise ValueError(f'gripper {name} must be finite')
        if type(self.joint_id) is not int or not 0<=self.joint_id<=252:
            raise ValueError('invalid gripper GELLO motor ID')
        if not isinstance(self.port,str) or Path(self.port).parent != Path('/dev/serial/by-id'):
            raise ValueError('gripper requires a stable /dev/serial/by-id/ port')
        if 'FTBKDMGQ' in self.port or (arm and (self.joint_id in arm.joint_ids or
                Path(self.port).resolve()==Path(arm.gello_port).resolve())):
            raise ValueError('gripper must use its own serial port and a separate GELLO motor ID')
        dm = self.driver == 'dm_tac_g'
        for name,low,high in (('slave_id',1,247),('speed',1 if dm else 0,1000 if dm else 255),
                              ('force',20 if dm else 0,100 if dm else 255),('deadband_counts',1,10),
                              ('min_command_counts',1,10),('contact_release_counts',1,20)):
            value=getattr(self,name)
            if type(value) is not int or not low<=value<=high:raise ValueError(f'invalid gripper {name}')
        if self.baudrate not in (9600,19200,38400,57600,115200):raise ValueError('invalid HAND-E baudrate')
        if not 5<=abs(self.span_degrees)<=160:raise ValueError('invalid GELLO gripper endpoint span')
        if not (.02<=self.period<=.1 and .01<=self.io_timeout<=.1 and
                self.period<self.input_timeout<=.3 and 1<=self.activation_timeout<=15 and
                0<self.max_counts_per_second<=255 and 0<=self.input_margin_degrees<=10 and
                0<self.input_cutoff_hz<=10 and self.contact_release_counts>=self.deadband_counts):
            raise ValueError('invalid gripper timing, rate or input margin')
        if (type(self.io_retries) is not int or not 0<=self.io_retries<=3 or
                not .005<=self.io_attempt_timeout<=self.io_timeout or
                (self.io_retries+1)*(self.io_attempt_timeout+.005)>self.io_timeout+1e-9):
            raise ValueError('invalid HAND-E retry budget: (retries+1)*(attempt+5 ms) must fit io_timeout')
        return self

    @property
    def span_degrees(self):return (self.closed_degrees-self.open_degrees+180)%360-180

    def target(self, radians):
        if not math.isfinite(radians):raise SafetyError('GELLO gripper angle is not finite')
        delta=(math.degrees(radians)-self.open_degrees+180)%360-180
        fraction=delta/self.span_degrees
        margin=self.input_margin_degrees/abs(self.span_degrees)
        if not -margin<=fraction<=1+margin:
            raise SafetyError(f'GELLO gripper ID {self.joint_id}: angle {math.degrees(radians):.3f}° '
                              'outside calibrated open/closed range; check gripper endpoints')
        return max(0,min(255,round(fraction*255)))


def output_request(cfg, action, position=0):
    # No auto-release bit, broadcasts, or writes outside the six command bytes.
    if action not in (0,1,9) or type(position) is not int or not 0<=position<=255:
        raise ValueError('invalid HAND-E action/position')
    data=bytes((cfg.slave_id,0x10,0x03,0xE8,0,3,6,action,0,0,position,cfg.speed,cfg.force))
    return data+crc16(data)


class HandE:
    def __init__(self,cfg):
        import serial
        if cfg.driver != 'hande':
            raise ValueError('refusing HAND-E transport on another gripper profile')
        self.cfg=cfg
        self.retries=[]  # Diagnostics of recovered attempts; drained by the worker.
        self.port=serial.Serial(cfg.port,cfg.baudrate,bytesize=8,parity='N',stopbits=1,
                                timeout=.01,write_timeout=cfg.io_timeout,exclusive=True)

    def _exact(self,count,deadline,received=None):
        data=b''
        while len(data)<count:
            remaining=deadline-time.monotonic()
            if remaining<=0:raise SafetyError('HAND-E response timed out')
            self.port.timeout=min(.01,remaining)
            chunk=self.port.read(count-len(data))
            data+=chunk
            if received is not None:received.extend(chunk)
            if time.monotonic()>deadline:raise SafetyError('HAND-E response timed out')
        return data

    def _exchange(self,request,write=False):
        """Idempotent request (FC04 read / FC16 rewrite of the same command
        bytes), re-sent after a lost or corrupted reply. A Modbus exception is
        a real answer and is never retried."""
        attempts=self.cfg.io_retries+1
        for attempt in range(1,attempts+1):
            try:
                response=self._attempt(request,write)
            except SafetyError as error:
                details=getattr(error,'diagnostics',{})
                if details.get('stage')=='exception_response' or attempt==attempts:
                    if attempt>1:
                        error.args=(f'{error.args[0]}; failed all {attempts} attempts',)
                        details['attempts']=attempt
                    raise
                if not hasattr(self,'retries'):self.retries=[]
                self.retries.append(dict(details,attempt=attempt))
                continue
            return response

    def _attempt(self,request,write=False):
        # Robotiq Hand-E manual 4.7.1 specifies at least 5 ms between requests.
        # Waiting after the prior response also gives the RS485 bus a silent
        # interval. A 50 ms worker period alone does not space its read/write pair.
        finished=getattr(self,'_transaction_finished',None)
        if finished is not None:
            remaining=finished+.005-time.monotonic()
            if remaining>0:time.sleep(remaining)
        started=time.monotonic()
        received=bytearray()
        details=dict(function=f'FC{request[1]:02d}',stage='reset_input',
                     request_hex=request.hex(' '),timeout_ms=self.cfg.io_attempt_timeout*1000,
                     tx_bytes=0,expected_response_bytes=3)
        try:
            self.port.reset_input_buffer()
            deadline=time.monotonic()+self.cfg.io_attempt_timeout
            details['stage']='write_request'
            details['tx_bytes']=self.port.write(request)
            if details['tx_bytes']!=len(request):raise SafetyError('incomplete HAND-E request')
            details['stage']='response_header'
            head=self._exact(3,deadline,received)
            if head[1]&0x80:
                details.update(stage='exception_response',expected_response_bytes=5)
                response=head+self._exact(2,deadline,received)
                if response[-2:]!=crc16(response[:-2]):raise SafetyError('HAND-E exception CRC mismatch')
                raise SafetyError(f'HAND-E Modbus exception: {response.hex()}')
            if write:
                details.update(stage='write_acknowledgement',expected_response_bytes=8)
                response=head+self._exact(5,deadline,received)
                details['stage']='validate_write_acknowledgement'
                if response[:6]!=request[:6] or response[-2:]!=crc16(response[:-2]):
                    raise SafetyError('HAND-E write acknowledgement address/count/CRC mismatch')
                return response
            if head[:3]!=bytes((self.cfg.slave_id,4,6)):
                raise SafetyError('unexpected HAND-E status address/function/length')
            details.update(stage='status_payload',expected_response_bytes=11)
            response=head+self._exact(8,deadline,received)
            details['stage']='validate_status'
            if response[-2:]!=crc16(response[:-2]):raise SafetyError('HAND-E status CRC mismatch')
            return response
        except Exception as error:
            details.update(received_bytes=len(received),response_hex=received.hex(' '),
                           elapsed_ms=(time.monotonic()-started)*1000,
                           error_type=type(error).__name__,cause=str(error))
            failure=SafetyError(f'HAND-E {details["function"]} {details["stage"]}: {error}; '
                                f'received={len(received)}/{details["expected_response_bytes"]} bytes '
                                f'({details["response_hex"] or "none"}); '
                                f'elapsed_ms={details["elapsed_ms"]:.3f}')
            failure.diagnostics=details
            raise failure from error
        finally:
            self._transaction_finished=time.monotonic()

    def read(self):
        return decode_response(self._exchange(status_request(self.cfg.slave_id)),self.cfg.slave_id)

    def write(self,action,position=0):self._exchange(output_request(self.cfg,action,position),write=True)

    def stop(self):
        state=self.read()
        # rGTO=0 stops normal motion. During activation rACT must be cleared;
        # writing rACT=1 to an unactivated device would start calibration motion.
        self.write(1 if state['gACT'] and state['gSTA']==3 else 0,state['position_raw'])
        deadline=time.monotonic()+.5
        previous=None
        while time.monotonic()<deadline:
            state=self.read()
            if (state['gGTO']==0 and state['gSTA'] in (0,3) and state['gFLT'] in (0,7,9)
                    and previous is not None and abs(state['position_raw']-previous)<=1):
                return dict(verified=True,status=state)
            previous=state['position_raw']
            time.sleep(.02)
        raise SafetyError('HAND-E stop/standstill was not confirmed')

    def close(self):self.port.close()


def make_gripper(cfg):
    if cfg.driver == 'dm_tac_g':
        from src.drivers.dm_tac_g import DMTacG
        return DMTacG(cfg)
    return HandE(cfg)


def sample_stop_status(device,*,clock=time.monotonic,sleep=time.sleep):
    """Observe four real feedback samples without activating or moving fingers."""
    samples=[]
    for index in range(4):
        if index:sleep(.1)
        state=device.read()
        samples.append(dict(time=clock(),status=state))
    states=[sample['status'] for sample in samples]
    if states[0].get('driver') == 'dm_tac_g':
        from src.drivers.dm_tac_g import settled as dm_settled
        positions=[s['opening_permille'] for s in states]
        stable=max(positions)-min(positions)<=1
        return dict(mode='READ_ONLY',driver='dm_tac_g',position_stable=stable,
                    verified=stable and all(dm_settled(s) for s in states),
                    position_range_permille=[min(positions),max(positions)],
                    fault_present=any(s['dm_grasp']==3 for s in states),
                    observation_seconds=samples[-1]['time']-samples[0]['time'],
                    status=states[-1],samples=samples,motion_commands_sent=0)
    positions=[state['position_raw'] for state in states]
    stable=max(positions)-min(positions)<=1
    cleared=all(state['gGTO']==0 for state in states)
    settled=all(state['gSTA'] in (0,3) for state in states)
    faults=sorted({state['gFLT'] for state in states if state['gFLT']})
    # Same fault acceptance as stop(); unknown faults cannot certify shutdown.
    compatible=all(state['gFLT'] in (0,7,9) for state in states)
    return dict(mode='READ_ONLY',verified=stable and cleared and settled and compatible,
                position_stable=stable,go_to_cleared=cleared,activation_settled=settled,
                fault_codes=faults,fault_present=bool(states[-1]['gFLT']),fault_observed=bool(faults),
                observation_seconds=samples[-1]['time']-samples[0]['time'],
                position_range_raw=[min(positions),max(positions)],status=states[-1],samples=samples,
                motion_commands_sent=0)


def _stop_operation(pipe,cfg,factory,read_only=False):
    device=None
    try:
        device=factory(cfg);pipe.send(sample_stop_status(device) if read_only else device.stop())
    except BaseException as error:
        pipe.send(dict(verified=False,error=str(error),io=getattr(error,'diagnostics',None)))
    finally:
        if device:device.close()
        pipe.close()


def bounded_gripper_stop(cfg,factory=make_gripper):
    return _bounded_gripper_operation(cfg,factory,read_only=False)


def _bounded_gripper_operation(cfg,factory,*,read_only):
    receive,send=CTX.Pipe(duplex=False)
    process=CTX.Process(target=_stop_operation,args=(send,cfg,factory,read_only));process.start();send.close()
    result=dict(verified=False,error='gripper read-only status timed out' if read_only else 'gripper independent stop timed out')
    try:
        if receive.poll(1.5 if read_only else 1):
            try:result=receive.recv()
            except EOFError:pass
    finally:
        process.join(.05)
        if process.is_alive():process.kill();process.join(.2)
        receive.close()
    return result
