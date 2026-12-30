"""Offline six-axis kinematics and wrench projection; no hardware access.

All transforms are ``target_from_source`` homogeneous 4x4 matrices. Positions
are metres, joint angles/rpy are radians, and wrenches are [Fx,Fy,Fz,Mx,My,Mz]
in N and Nm. The caller must identify the URDF, joint order, sensor mounting,
and wrench sign/compensation; this module does not infer them from telemetry.
"""
from dataclasses import dataclass
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from src.common.safety import SafetyError


def _vector(value, count, name):
    try:
        result = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as error:
        raise SafetyError(f'{name}: expected {count} finite values') from error
    if result.shape != (count,) or not np.isfinite(result).all():
        raise SafetyError(f'{name}: expected {count} finite values')
    return result.copy()


def validate_transform(value, name='transform'):
    """Return a copy only if it is a finite, proper rigid transform (no scale)."""
    try:
        result = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as error:
        raise SafetyError(f'{name}: expected a rigid 4x4 transform') from error
    if result.shape != (4, 4) or not np.isfinite(result).all():
        raise SafetyError(f'{name}: expected a finite rigid 4x4 transform')
    rotation = result[:3, :3]
    if (not np.allclose(result[3], [0, 0, 0, 1], atol=1e-9, rtol=0)
            or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-8, rtol=0)
            or not np.isclose(np.linalg.det(rotation), 1, atol=1e-8, rtol=0)):
        raise SafetyError(f'{name}: invalid homogeneous row or non-proper rotation')
    return result.copy()


def _skew(v):
    x, y, z = v
    return np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])


def _rotation(axis, angle):
    cross = _skew(axis)
    return np.eye(3) + np.sin(angle) * cross + (1 - np.cos(angle)) * (cross @ cross)


def rigid_transform(xyz, rpy):
    """URDF fixed-axis roll/pitch/yaw: Rz(yaw) Ry(pitch) Rx(roll)."""
    xyz = _vector(xyz, 3, 'translation in metres')
    roll, pitch, yaw = _vector(rpy, 3, 'rpy in radians')
    result = np.eye(4)
    result[:3, :3] = (_rotation([0, 0, 1], yaw)
                       @ _rotation([0, 1, 0], pitch) @ _rotation([1, 0, 0], roll))
    result[:3, 3] = xyz
    return result


def transform_wrench(wrench, target_from_source):
    """Express a source-origin wrench about the target origin in target axes.

    Includes the moment shift ``M_target = R M_source + p cross (R F_source)``.
    Pair this result with a twist/Jacobian at the TARGET origin. In particular,
    applying a full base_from_sensor shift and then using a sensor-point
    Jacobian would count the moment arm twice.
    """
    wrench = _vector(wrench, 6, 'wrench')
    transform = validate_transform(target_from_source)
    force = transform[:3, :3] @ wrench[:3]
    moment = transform[:3, :3] @ wrench[3:] + np.cross(transform[:3, 3], force)
    return np.r_[force, moment]


def _rotate_wrench(wrench, rotation):
    return np.r_[rotation @ wrench[:3], rotation @ wrench[3:]]


def _attribute_vector(element, key, default, name):
    text = element.get(key) if element is not None else None
    if text is None:
        if default is None:
            raise SafetyError(f'{name}: explicit {key} is required')
        return np.array(default, dtype=float)
    try:
        return _vector([float(item) for item in text.split()], 3, name)
    except (TypeError, ValueError) as error:
        raise SafetyError(f'{name}: invalid {key}') from error


@dataclass(frozen=True)
class _Joint:
    name: str
    origin: np.ndarray
    axis: np.ndarray | None


class SerialChain:
    """An explicitly selected URDF path with exactly six independent rotary axes.

    Off-path branches (e.g. a gripper) do not enter the chain. Fixed joints on
    the path are retained. Missing axes, mimic joints and prismatic/floating
    joints on the path are refused instead of being guessed.
    """
    def __init__(self, joints, *, source, base_link, flange_link):
        self._joints = tuple(joints)
        self.source = str(source)
        self.base_link, self.flange_link = base_link, flange_link
        self.joint_names = tuple(joint.name for joint in joints if joint.axis is not None)
        if len(self.joint_names) != 6:
            raise SafetyError('haptic kinematics requires exactly six independent rotary joints')

    @classmethod
    def from_urdf(cls, path, *, base_link, flange_link, joint_names=None):
        """Load only a named base-to-flange chain; optional order must match URDF.

        URDF origin defaults (zero translation/rotation) are accepted; sensor
        mounting never has a default and must be passed to the sensor methods.
        """
        try:
            source = Path(path).resolve(strict=True)
            root = ET.parse(source).getroot()
        except (OSError, TypeError, ET.ParseError) as error:
            raise SafetyError(f'cannot read explicit kinematic URDF: {error}') from error
        if root.tag != 'robot':
            raise SafetyError('kinematic URDF root must be robot')
        links = [link.get('name') for link in root.findall('link')]
        if None in links or len(set(links)) != len(links):
            raise SafetyError('URDF has missing or duplicate link names')
        if base_link not in links or flange_link not in links or base_link == flange_link:
            raise SafetyError('explicit base/flange links must exist and differ')
        parents, names = {}, set()
        for joint in root.findall('joint'):
            name, parent, child = joint.get('name'), joint.find('parent'), joint.find('child')
            if not name or name in names or parent is None or child is None:
                raise SafetyError('URDF has missing/duplicate joint name or parent/child')
            names.add(name)
            parent_link, child_link = parent.get('link'), child.get('link')
            if parent_link not in links or child_link not in links or child_link in parents:
                raise SafetyError('URDF joint has unknown links or multiple parents')
            parents[child_link] = (parent_link, joint)
        path_joints, seen, link = [], set(), flange_link
        while link != base_link:
            if link in seen or link not in parents:
                raise SafetyError('flange is not connected to base by an acyclic serial chain')
            seen.add(link)
            link, joint = parents[link]
            path_joints.append(joint)
        joints = []
        for joint in reversed(path_joints):
            name, kind, origin = joint.get('name'), joint.get('type'), joint.find('origin')
            if joint.find('mimic') is not None or kind not in ('fixed', 'revolute', 'continuous'):
                raise SafetyError(f'{name}: only fixed or independent rotary joints are supported')
            xyz = _attribute_vector(origin, 'xyz', [0, 0, 0], f'{name} origin')
            rpy = _attribute_vector(origin, 'rpy', [0, 0, 0], f'{name} origin')
            transform, axis = rigid_transform(xyz, rpy), None
            transform.setflags(write=False)
            if kind != 'fixed':
                axis = _attribute_vector(joint.find('axis'), 'xyz', None, f'{name} axis')
                norm = np.linalg.norm(axis)
                if not np.isfinite(norm) or norm < 1e-12:
                    raise SafetyError(f'{name}: joint axis must be finite and nonzero')
                axis = axis / norm
                axis.setflags(write=False)
            joints.append(_Joint(name, transform, axis))
        chain = cls(joints, source=source, base_link=base_link, flange_link=flange_link)
        if joint_names is not None and tuple(joint_names) != chain.joint_names:
            raise SafetyError(f'joint order mismatch: URDF chain is {chain.joint_names}')
        return chain

    def _evaluate(self, q):
        q = _vector(q, 6, 'joint angles in radians')
        pose, axes, origins, index = np.eye(4), [], [], 0
        for joint in self._joints:
            pose = pose @ joint.origin
            if joint.axis is not None:
                axes.append(pose[:3, :3] @ joint.axis)
                origins.append(pose[:3, 3].copy())
                rotation = np.eye(4)
                rotation[:3, :3] = _rotation(joint.axis, q[index])
                pose = pose @ rotation
                index += 1
        return pose, np.asarray(axes), np.asarray(origins)

    @staticmethod
    def _point_jacobian(axes, origins, point):
        return np.vstack([np.cross(axes, point - origins).T, axes.T])

    def flange_pose(self, q):
        """base_from_flange; the URDF flange is not inferred to be the TCP."""
        return self._evaluate(q)[0]

    def flange_jacobian(self, q):
        """[linear; angular] velocity of flange origin, expressed in base axes."""
        pose, axes, origins = self._evaluate(q)
        return self._point_jacobian(axes, origins, pose[:3, 3])

    def sensor_pose(self, q, flange_from_sensor):
        return self.flange_pose(q) @ validate_transform(flange_from_sensor, 'flange_from_sensor')

    def sensor_jacobian(self, q, flange_from_sensor):
        """[linear; angular] velocity of sensor origin, expressed in base axes."""
        pose, axes, origins = self._evaluate(q)
        sensor = pose @ validate_transform(flange_from_sensor, 'flange_from_sensor')
        return self._point_jacobian(axes, origins, sensor[:3, 3])

    def flange_wrench_in_base(self, q, wrench_sensor, flange_from_sensor):
        """Sensor wrench shifted to FLANGE origin, then expressed in base axes."""
        flange_wrench = transform_wrench(wrench_sensor, flange_from_sensor)
        return _rotate_wrench(flange_wrench, self.flange_pose(q)[:3, :3])

    def sensor_joint_torques(self, q, wrench_sensor, flange_from_sensor):
        """Project an external sensor wrench to six joints as J_sensor.T @ W.

        This preserves the supplied wrench sign. It neither subtracts payload
        gravity/bias nor proves a controller's force-channel convention.
        """
        wrench = _vector(wrench_sensor, 6, 'sensor wrench')
        pose, axes, origins = self._evaluate(q)
        sensor = pose @ validate_transform(flange_from_sensor, 'flange_from_sensor')
        jacobian = self._point_jacobian(axes, origins, sensor[:3, 3])
        return jacobian.T @ _rotate_wrench(wrench, sensor[:3, :3])


@dataclass(frozen=True)
class StaticPayloadFit:
    """A candidate fit, never an authorization to zero or apply motor torque."""
    mass_kg: float
    com_sensor_m: tuple
    bias_sensor: tuple
    force_rms_n: float
    moment_rms_nm: float
    force_max_n: float
    moment_max_nm: float
    orientation_spread_degrees: float
    scaled_singular_ratio: float
    samples: int
    provisional: bool = True
    pose_diagnostics: dict | None = None
    per_pose_force_error_n: tuple = ()
    per_pose_moment_error_nm: tuple = ()
    residual_measured_minus_predicted_sensor: tuple = ()


def static_payload_wrench(gravity_sensor, mass_kg, com_sensor_m, bias_sensor):
    """Predict raw static sensor wrench: [m*g; CoM cross (m*g)] + bias.

    gravity_sensor is acceleration in m/s²; this assumes the raw channel sign
    describes the payload acting on the sensor. Opposite signs are not guessed.
    """
    gravity = _vector(gravity_sensor, 3, 'sensor gravity in m/s^2')
    com = _vector(com_sensor_m, 3, 'payload centre of mass in sensor metres')
    bias = _vector(bias_sensor, 6, 'sensor bias')
    if not np.isscalar(mass_kg) or not np.isfinite(mass_kg) or mass_kg <= 0:
        raise SafetyError('payload mass must be finite and positive')
    force = float(mass_kg) * gravity
    return np.r_[force, np.cross(com, force)] + bias


def _payload_design(gravities):
    """Static inertial parameters [m, m*cx, m*cy, m*cz, bias(6)].

    This independently implemented model is also used by KTH's public
    force_torque_tools/force_torque_sensor_calib (BSD-3-Clause). Its IMU sign
    convention is deliberately not imported: here g is physical gravity.
    https://github.com/kth-ros-pkg/force_torque_tools/blob/kinetic/force_torque_sensor_calib/src/ft_calib.cpp
    """
    design = np.zeros((len(gravities), 6, 10))
    for index, gravity in enumerate(gravities):
        design[index, :3, 0] = gravity
        design[index, 3:, 1:4] = -_skew(gravity)
        design[index, :, 4:] = np.eye(6)
    return design.reshape(-1, 10)


def payload_pose_diagnostics(chain, qs, flange_from_sensor, *, gravity_base,
                             duplicate_angle_degrees=5.,
                             min_orientation_spread_degrees=15.,
                             min_scaled_singular_ratio=1e-3):
    """Explain static-load observability before collecting any force data.

    Counts stopped poses, not high-rate packets. Translations or rotations
    about gravity may leave the local gravity direction unchanged. Near-
    repeats are reported rather than silently discarded; all poses still
    enter fitting. A full-rank design is necessary, not proof of correct data.
    The separated count is a greedy, capture-order-dependent count at 5 deg.
    """
    mount = validate_transform(flange_from_sensor, 'flange_from_sensor')
    gravity = _vector(gravity_base, 3, 'base gravity in m/s^2')
    magnitude = np.linalg.norm(gravity)
    if magnitude < 1e-3:
        raise SafetyError('nonzero gravity acceleration is required')
    for value, maximum in ((duplicate_angle_degrees, 180),
                           (min_orientation_spread_degrees, 180),
                           (min_scaled_singular_ratio, 1)):
        if not np.isscalar(value) or not np.isfinite(value) or not 0 < value <= maximum:
            raise SafetyError('payload coverage thresholds must be finite and positive')
    try:
        qs = np.asarray(qs, dtype=float)
    except (TypeError, ValueError) as error:
        raise SafetyError('payload coverage requires finite N x 6 joint samples') from error
    if qs.shape == (0,):
        qs = np.empty((0, 6))
    if qs.ndim != 2 or qs.shape[1] != 6 or not np.isfinite(qs).all():
        raise SafetyError('payload coverage requires finite N x 6 joint samples')
    gravities = np.array([chain.sensor_pose(q, mount)[:3, :3].T @ gravity
                         for q in qs]).reshape(-1, 3)
    directions = gravities / magnitude
    matrix = _payload_design(gravities)
    column_scale = np.linalg.norm(matrix, axis=0)
    normalized = matrix / np.where(column_scale > 1e-12, column_scale, 1.)
    singular = np.linalg.svd(normalized, compute_uv=False)
    rank = int(np.linalg.matrix_rank(normalized)) if len(qs) else 0
    ratio = float(singular[-1] / singular[0]) if rank == 10 else 0.
    angles = np.degrees(np.arccos(np.clip(directions @ directions.T, -1., 1.)))
    spread = float(np.max(angles)) if len(qs) else 0.
    representatives, duplicates, nearest_angles = [], [], []
    for index in range(len(qs)):
        if index:
            nearest = int(np.argmin(angles[index, :index]))
            nearest_angles.append(float(angles[index, nearest]))
            if angles[index, nearest] < duplicate_angle_degrees:
                duplicates.append(dict(pose_index=index + 1, nearest_pose_index=nearest + 1,
                                       separation_degrees=float(angles[index, nearest])))
        if not representatives or np.min(angles[index, representatives]) >= duplicate_angle_degrees:
            representatives.append(index)
    ready = bool(len(qs) >= 6 and rank == 10 and ratio >= min_scaled_singular_ratio
                 and spread >= min_orientation_spread_degrees)
    guidance = []
    if len(qs) < 6:
        guidance.append(f'Collect at least {6 - len(qs)} more stopped poses; aim for 12-20 varied poses.')
    if rank < 10 or ratio < min_scaled_singular_ratio or spread < min_orientation_spread_degrees:
        guidance.append('Tilt the tool in another direction: change gravity in sensor axes; '
                        'translation or rotation about gravity alone does not add excitation.')
    if duplicates and duplicates[-1]['pose_index'] == len(qs):
        guidance.append('The newest gravity direction nearly repeats an earlier pose; '
                        'the observation is retained, but a new tilt adds more information.')
    if ready:
        guidance.append('Geometry permits a fit; keep 3-5 different stopped poses in a separate validation session.')
    return dict(pose_count=len(qs), design_rank=rank, required_rank=10,
                scaled_condition_number=float(1 / ratio) if ratio > 0 else None,
                scaled_singular_ratio=ratio, scaled_singular_values=singular.tolist(),
                orientation_spread_degrees=spread,
                gravity_directions_sensor=directions.tolist(),
                separated_pose_count=len(representatives),
                separation_threshold_degrees=float(duplicate_angle_degrees),
                near_duplicate_poses=duplicates,
                newest_nearest_degrees=nearest_angles[-1] if nearest_angles else None,
                ready_for_fit=ready, guidance=guidance)


def fit_static_payload(chain, qs, raw_wrenches, flange_from_sensor, *, gravity_base,
                       sensor_mount_verified, static_contact_free_confirmed,
                       max_force_residual_n, max_moment_residual_nm,
                       enforce_residual_limits=True, fixed_mass_kg=None,
                       min_orientation_spread_degrees=15., min_scaled_singular_ratio=1e-3,
                       max_com_distance_m=1.):
    """Fit sensor-frame first moment, six biases and optionally mass from static poses.

    With fixed_mass_kg, remove the specified gravitational force before
    solving for the nine remaining parameters. Keep all poses and checks.

    Explicit input confirmations are necessary: the caller must verify sensor
    mounting and identify settled, contact-free observations. Existing contact
    recordings must not be silently used as a zeroing dataset. A constant
    external load can be indistinguishable from bias; even a low-residual fit
    remains provisional and needs independent free-space/known-load checks.

    Inputs: N x 6 absolute joint angles (rad), N x 6 RAW wrenches (N, Nm), and
    base-frame gravity acceleration (m/s²). No controller settings are changed.
    A one-pose tare cannot identify gravity compensation. Pose excitation and
    separate force/moment maximum residuals are checked before returning.
    Explicit provisional adoption may retain an over-limit fit for diagnostics;
    it must record the original limits and does not establish validation.
    """
    if sensor_mount_verified is not True:
        raise SafetyError('sensor mounting must be verified; orientation is not inferred by this fit')
    if static_contact_free_confirmed is not True:
        raise SafetyError('static contact-free samples must be explicitly confirmed; no automatic zeroing')
    if type(enforce_residual_limits) is not bool:
        raise SafetyError('enforce_residual_limits must be an explicit boolean')
    if fixed_mass_kg is not None and (type(fixed_mass_kg) not in (int, float)
                                     or not np.isfinite(fixed_mass_kg) or fixed_mass_kg <= 1e-6):
        raise SafetyError('fixed payload mass must be finite and greater than 1e-6 kg')
    mount = validate_transform(flange_from_sensor, 'flange_from_sensor')
    gravity = _vector(gravity_base, 3, 'base gravity in m/s^2')
    magnitude = np.linalg.norm(gravity)
    if magnitude < 1e-3:
        raise SafetyError('nonzero gravity acceleration is required')
    limits = (max_force_residual_n, max_moment_residual_nm, min_orientation_spread_degrees,
              min_scaled_singular_ratio, max_com_distance_m)
    if any(not np.isscalar(v) or not np.isfinite(v) or v <= 0 for v in limits):
        raise SafetyError('payload fit thresholds must be finite and positive')
    if min_orientation_spread_degrees > 180 or min_scaled_singular_ratio > 1:
        raise SafetyError('payload fit orientation/conditioning thresholds are invalid')
    try:
        qs, raw_wrenches = np.asarray(qs, dtype=float), np.asarray(raw_wrenches, dtype=float)
    except (TypeError, ValueError) as error:
        raise SafetyError('payload fit requires finite N x 6 samples') from error
    if (qs.ndim != 2 or qs.shape[1] != 6 or len(qs) < 6 or raw_wrenches.shape != qs.shape
            or not np.isfinite(qs).all() or not np.isfinite(raw_wrenches).all()):
        raise SafetyError('payload fit requires at least six finite N x 6 paired static samples')
    coverage = payload_pose_diagnostics(chain, qs, mount, gravity_base=gravity,
        min_orientation_spread_degrees=min_orientation_spread_degrees,
        min_scaled_singular_ratio=min_scaled_singular_ratio)
    gravities = np.array([chain.sensor_pose(q, mount)[:3, :3].T @ gravity for q in qs])
    spread = coverage['orientation_spread_degrees']
    if spread < min_orientation_spread_degrees:
        raise SafetyError(f'insufficient orientation excitation for payload fit: spread={spread:.3f} deg')
    matrix, target = _payload_design(gravities), raw_wrenches.reshape(-1)
    if fixed_mass_kg is not None:
        if not coverage['ready_for_fit']:
            raise SafetyError('payload fit is rank deficient or ill-conditioned')
        target = target - float(fixed_mass_kg) * matrix[:, 0]
        matrix = matrix[:, 1:]
    column_scale = np.linalg.norm(matrix, axis=0)
    if np.any(column_scale <= 1e-12):
        raise SafetyError('payload fit is rank deficient: missing orientation excitation')
    normalized = matrix / column_scale
    singular = np.linalg.svd(normalized, compute_uv=False)
    ratio = float(singular[-1] / singular[0])
    if np.linalg.matrix_rank(normalized) < matrix.shape[1] or ratio < min_scaled_singular_ratio:
        raise SafetyError(f'payload fit is rank deficient or ill-conditioned: singular ratio={ratio:.6g}')
    solution = np.linalg.lstsq(normalized, target, rcond=None)[0] / column_scale
    if fixed_mass_kg is None:
        mass, parameters = float(solution[0]), solution[1:]
    else:
        mass, parameters = float(fixed_mass_kg), solution
    if not np.isfinite(mass) or mass <= 1e-6:
        raise SafetyError('payload fit mass is non-positive; check wrench sign, mounting and free-space samples')
    com, bias = parameters[:3]/mass, parameters[3:]
    if not np.isfinite(solution).all() or np.linalg.norm(com) > max_com_distance_m:
        raise SafetyError('payload fit centre of mass is invalid or outside the configured radius')
    residuals = (target-matrix @ solution).reshape(-1, 6)
    force_errors, moment_errors = np.linalg.norm(residuals[:, :3], axis=1), np.linalg.norm(residuals[:, 3:], axis=1)
    force_max, moment_max = float(np.max(force_errors)), float(np.max(moment_errors))
    if enforce_residual_limits and (force_max > max_force_residual_n or moment_max > max_moment_residual_nm):
        raise SafetyError('payload fit residual too high: '
            f'pose {int(np.argmax(force_errors)) + 1} force={force_max:.6g} N '
            f'(limit {max_force_residual_n:.6g}); '
            f'pose {int(np.argmax(moment_errors)) + 1} moment={moment_max:.6g} Nm '
            f'(limit {max_moment_residual_nm:.6g}). '
            'Check those raw windows for contact, cable pull, settling, units or drift; no poses were dropped.')
    return StaticPayloadFit(mass_kg=mass, com_sensor_m=tuple(com), bias_sensor=tuple(bias),
                            force_rms_n=float(np.sqrt(np.mean(force_errors**2))),
                            moment_rms_nm=float(np.sqrt(np.mean(moment_errors**2))),
                            force_max_n=force_max, moment_max_nm=moment_max,
                            orientation_spread_degrees=spread, scaled_singular_ratio=ratio, samples=len(qs),
                            pose_diagnostics=coverage,
                            per_pose_force_error_n=tuple(float(v) for v in force_errors),
                            per_pose_moment_error_nm=tuple(float(v) for v in moment_errors),
                            residual_measured_minus_predicted_sensor=tuple(
                                tuple(float(v) for v in row) for row in residuals))
