
"""Contact-force reflection calculations. This module cannot actuate hardware.

The F/T path replaces LETS' sensing layer; it is not a trained LETS estimator.
All results are candidate torques until sensor and actuator commissioning is done.
"""
import math
import numpy as np
from src.common.safety import SafetyError, vector
from src.calibration.kinematics import validate_transform


class WrenchModel:
    """Explicit SI/frame/sign/payload conversion, with no automatic taring.

    bias is in reported SI coordinates. environment_sign converts the reported
    interaction to force applied TO the robot. Raw includes gravity; contact is
    accepted only when its controller compensation has been verified externally.
    """
    def __init__(self, *, flange_from_sensor, channel, unit_scale, environment_sign,
                 bias, payload_mass_kg=None, payload_com_sensor_m=None,
                 gravity_base_m_s2=(0., 0., -9.80665), force_gravity_gain_kg=None):
        self.transform = validate_transform(flange_from_sensor)
        if channel not in ('raw', 'contact'):
            raise SafetyError('wrench channel must be raw or contact')
        if type(environment_sign) is not int or environment_sign not in (-1, 1):
            raise SafetyError('wrench environment_sign must be explicitly -1 or +1')
        self.channel, self.sign = channel, environment_sign
        self.units, self.bias = vector(unit_scale, 'unit_scale').copy(), vector(bias, 'bias').copy()
        if np.any(self.units <= 0):
            raise SafetyError('unit_scale must be positive; direction belongs in environment_sign')
        self.gravity = np.array(gravity_base_m_s2, dtype=float, copy=True)
        if self.gravity.shape != (3,) or not np.isfinite(self.gravity).all():
            raise SafetyError('gravity_base_m_s2 must contain three finite values')
        # Direction-dependent gravity force the single mass misses. Never scales contact.
        self.force_gain = np.zeros((3, 3)) if force_gravity_gain_kg is None else \
            np.array(force_gravity_gain_kg, dtype=float, copy=True)
        if (self.force_gain.shape != (3, 3) or not np.isfinite(self.force_gain).all()
                or channel != 'raw' and self.force_gain.any()):
            raise SafetyError('force gravity gain must be a finite 3x3 matrix for the raw channel')
        self.mass, self.com = 0., np.zeros(3)
        if channel == 'raw':
            if (type(payload_mass_kg) not in (int, float) or
                    not math.isfinite(payload_mass_kg) or payload_mass_kg < 0):
                raise SafetyError('raw wrench requires an explicit calibrated payload mass')
            self.mass = payload_mass_kg
            self.com = np.array(payload_com_sensor_m, dtype=float, copy=True)
            if self.com.shape != (3,) or not np.isfinite(self.com).all():
                raise SafetyError('raw wrench requires payload CoM in sensor coordinates (meters)')

    def correct(self, force, base_from_sensor):
        if (not isinstance(force, dict) or force.get('working') is not True
                or type(force.get('error')) is not int or force['error'] != 0):
            raise SafetyError('force sensor not working or reports an error')
        # Explicitly reject overflow before it can become NaN and bypass a >limit
        # comparison. The sign conversion precedes physical payload subtraction.
        with np.errstate(over='raise', invalid='raise'):
            try:
                reported = vector(force.get(self.channel), 'sensor wrench') * self.units
                corrected = self.sign * (reported - self.bias)
                gravity_wrench = np.zeros(6)
                if self.channel == 'raw':
                    transform = validate_transform(base_from_sensor)
                    local = transform[:3, :3].T @ self.gravity
                    gravity_force = self.mass * local
                    gravity_wrench = np.r_[gravity_force, np.cross(self.com, gravity_force)]
                    gravity_wrench[:3] += self.force_gain @ local
                    corrected -= gravity_wrench
            except FloatingPointError as error:
                raise SafetyError('non-finite wrench unit/gravity correction') from error
        vector(corrected, 'corrected sensor wrench')
        return corrected, reported, gravity_wrench
