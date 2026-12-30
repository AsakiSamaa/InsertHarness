"""Configuration and conservative motion limits."""
from dataclasses import dataclass, fields
from pathlib import Path
import math
import numpy as np
import yaml
from src.common.safety import SafetyError, vector
from src.paths import TELEOP_ROOT

DEFAULT_XYZ_FINE_SCALE = .1  # Key f: 10 mm GELLO translation -> 1 mm TCP reference.

@dataclass(frozen=True)
class Config:
    robot_ip: str
    robot_interface: str
    gello_port: str
    baudrate: int
    joint_ids: list
    joint_signs: list
    scale: list
    joint_lower: list
    joint_upper: list
    limit_margin: float
    servo_steps: int
    max_speed: float
    max_acceleration: float
    max_excursion: float | None
    max_input_jump: float
    max_target_lag: float | None  # None: no limit on how far GELLO may lead the command
    max_tracking_error: float
    input_timeout: float
    watchdog_timeout: float
    network_timeout_ms: int
    startup_timeout: float
    stop_call_timeout: float
    calibration_hold_seconds: float = 0.5
    calibration_tolerance: float = 0.02
    input_deadband: float = math.radians(0.25)
    input_cutoff_hz: float = 1.0
    max_command_gap: float = 0.12
    max_send_duration: float = 0.06
    gello_calibration_tolerance: float = math.radians(10)
    return_rate: float = 0.10
    return_speed: float = 1.0
    return_acceleration: float = 0.5
    return_timeout: float = 120.0
    return_max_distance: float | None = None
    gripper: dict | None = None
    # Graded input freshness while following (and while waiting for servo
    # handoff): beyond hold age, hold the last command and zero GELLO current;
    # resume when fresh; stop beyond stop age. Other phases keep input_timeout.
    input_hold_age: float = 0.12
    input_stop_age: float = 0.4
    # FACTR closed loop (Stage 3): leader gravity model path; set => the
    # contact-feedback process renders gravity + joint-space feedback on J3/J4.
    factr_gravity_model: str | None = None
    factr_gain_ma_per_nm: float | None = None

    @property
    def gello_read_ids(self):
        return self.joint_ids + ([self.gripper['joint_id']] if self.gripper else [])

    @property
    def period(self):
        return 0.008 * self.servo_steps

    @property
    def observation_period(self):
        # Slower servo commands must not also slow feedback/recording/STOP checks.
        return min(self.period, .04)

    @property
    def gello_sample_period(self):
        return self.observation_period / 2

    def validate(self):
        import ipaddress
        ipaddress.IPv4Address(self.robot_ip)
        if not isinstance(self.robot_interface, str) or not self.robot_interface:
            raise ValueError('robot_interface is required')
        if not isinstance(self.gello_port, str) or not self.gello_port:
            raise ValueError("gello_port is required")
        if (len(self.joint_ids) != 6 or len(set(self.joint_ids)) != 6
                or any(type(x) is not int or not 0 <= x <= 252 for x in self.joint_ids)):
            raise ValueError("joint_ids must contain exactly six distinct Dynamixel IDs")
        if not np.isin(vector(self.joint_signs, 'joint_signs'), [-1, 1]).all():
            raise ValueError("joint_signs must be +/-1")
        if not ((vector(self.scale, 'scale') > 0) & (vector(self.scale, 'scale') <= 1)).all():
            raise ValueError("scale must be in (0, 1]")
        lower, upper = vector(self.joint_lower, 'joint_lower'), vector(self.joint_upper, 'joint_upper')
        if not (lower + self.limit_margin < upper - self.limit_margin).all():
            raise ValueError("invalid joint limits/margin")
        for f in fields(self):
            value = getattr(self, f.name)
            if isinstance(value, (int, float)) and (not math.isfinite(value) or value <= 0):
                raise ValueError(f"{f.name} must be finite and positive")
        if type(self.servo_steps) is not int or not 1 <= self.servo_steps <= 10:
            raise ValueError("servo_steps must be an integer in [1, 10]")
        if type(self.baudrate) is not int:
            raise ValueError("baudrate must be an integer")
        if not self.period < self.input_timeout <= self.watchdog_timeout <= 1:
            raise ValueError("require period < input_timeout <= watchdog_timeout <= 1s")
        if self.max_speed > 0.3 or self.max_acceleration > 1:
            raise ValueError("motion limits: speed <=0.3, acceleration <=1")
        for name in ('max_excursion','return_max_distance','max_target_lag'):
            value=getattr(self,name)
            if value is not None and (type(value) not in (int,float) or not math.isfinite(value) or value<=0):
                raise ValueError(f'{name} must be null (disabled) or finite and positive')
        if self.max_input_jump >= math.pi or self.network_timeout_ms > 1000:
            raise ValueError("input jump must be < pi and network timeout <=1000ms")
        if not .5 <= self.calibration_hold_seconds <= 5 or self.calibration_tolerance > .02:
            raise ValueError('calibration: hold must be 0.5..5s and tolerance <=0.02 rad')
        if self.input_deadband > .02 or self.input_cutoff_hz >= .5 / self.period:
            raise ValueError('input filter: deadband <=0.02 rad and cutoff below Nyquist required')
        if not self.period < self.max_command_gap < self.input_timeout:
            raise ValueError('require period < max_command_gap < input_timeout')
        if not (self.observation_period < self.input_hold_age < self.input_timeout
                <= self.input_stop_age <= min(.4, self.watchdog_timeout)):
            raise ValueError('require observation period < input_hold_age < input_timeout '
                             '<= input_stop_age <= min(0.4 s, watchdog_timeout)')
        if not self.max_send_duration < self.input_timeout:
            raise ValueError('require max_send_duration < input_timeout')
        if not self.calibration_tolerance <= self.gello_calibration_tolerance <= math.radians(10):
            raise ValueError('GELLO calibration tolerance must be between robot tolerance and 10 degrees')
        if self.return_rate != .1 or self.return_speed > 1 or self.return_acceleration > .5:
            raise ValueError('return requires 10% override, nominal speed <=1 rad/s, acceleration <=0.5 rad/s²')
        if self.return_timeout > 120:
            raise ValueError('return timeout <=120s required')
        if self.gripper is not None:
            from src.drivers.gripper import GripperConfig
            if not isinstance(self.gripper,dict):raise ValueError('gripper must be a mapping or null')
            GripperConfig(**self.gripper).validate(self)
        return self


def load_config(path=None, **overrides):
    path = Path(path) if path else TELEOP_ROOT / 'config.yaml'
    data = yaml.safe_load(path.read_text())
    if 'base' in data:
        # A gripper profile cannot override any arm settings or select arbitrary files.
        if (data['base'] != 'config.yaml' or set(data) != {'base', 'gripper'}
                or not isinstance(data['gripper'], dict)
                or not {'driver','port','slave_id','speed','force'} <= data['gripper'].keys()):
            raise ValueError('invalid gripper profile')
        base = yaml.safe_load((TELEOP_ROOT / 'config.yaml').read_text())
        data = {**base, 'gripper': {**base['gripper'], **data['gripper']}}
    data.update({key: value for key, value in overrides.items() if value is not None})
    return Config(**data).validate()

