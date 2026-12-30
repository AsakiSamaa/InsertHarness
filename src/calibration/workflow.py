
"""Read-only stationary-pose capture and provisional payload identification."""
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
import hashlib
import json
import math
from pathlib import Path
import numpy as np
import yaml
from src.common.safety import SafetyError, vector, fresh
from src.calibration.payload_quality import LINEAR, RIDGE, RIGID, fit_force_gain
from src.calibration.kinematics import SerialChain, fit_static_payload, payload_pose_diagnostics, validate_transform


def read_json(path):
    return json.loads(Path(path).read_text())


@dataclass(frozen=True)
class WindowRules:
    seconds: float = 1.5
    minimum_frames: int = 15
    maximum_age: float = .2
    joint_range_rad: float = math.radians(.2)
    joint_speed_rad_s: float = .02
    force_std_raw: float = .5
    moment_std_raw: float = .03

    def validate(self):
        for key, value in asdict(self).items():
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise SafetyError(f'{key} must be finite and positive')
        if type(self.minimum_frames) is not int or self.minimum_frames < 3:
            raise SafetyError('minimum_frames must be an integer >=3')
        if not .5 <= self.seconds <= 10 or self.maximum_age > .2:
            raise SafetyError('window must be 0.5..10s; freshness must be <=0.2s')
        return self


def _status_is_stationary(status):
    # Robot drive enable is not required for passive measurement. It is never
    # changed here. A controller alarm, moving/drag state or estop is rejected.
    err = status.get('errcode')
    try:
        if type(err) not in (int, str):
            raise ValueError()
        code = int(err, 0) if isinstance(err, str) else int(err)
    except (TypeError, ValueError, OverflowError):
        raise SafetyError('missing/invalid controller error code')
    if (code != 0 or status.get('emergency_stop') not in (0, False)
            or status.get('protective_stop') not in (0, False)
            or status.get('drag_status') not in (0, False)
            or status.get('inpos') not in (1, True)):
        raise SafetyError('robot must be stationary, not dragging, and free of controller alarms')


def _require_payload_signal(raw):
    # Only exact, continuous six-channel zero is rejected here. One zero frame,
    # a zero component or a quiet but nonzero sensor is not evidence of failure.
    if np.all(np.asarray(raw) == 0):
        raise SafetyError('原始六维力通道在整个窗口持续为 0，未取得可用于重力标定的力信号。'
                          '请检查传感器供电、连接及控制柜力数据输出；增加姿态或翻转符号不能修复全零数据。')


def summarize_window(frames, rules=None):
    rules = (rules or WindowRules()).validate()
    if len(frames) < rules.minimum_frames:
        raise SafetyError(f'only {len(frames)} independent frames; need {rules.minimum_frames}')
    times = np.array([frame['state_sample_time'] for frame in frames], dtype=float)
    if (not np.isfinite(times).all() or np.any(np.diff(times) <= 0)
            or np.max(np.diff(times)) > rules.maximum_age):
        raise SafetyError('stationary window has repeated/backward timestamps or a telemetry gap')
    if times[-1] - times[0] < rules.seconds:
        raise SafetyError('stationary window is shorter than requested')
    setup = frames[0]['observation']['force']['setup']
    qs, raw, contact = [], [], []
    for frame in frames:
        fresh(frame['state_sample_time'], frame['time'], rules.maximum_age)
        _status_is_stationary(frame['controller_status_raw'])
        force = frame['observation']['force']
        if not force['working'] or force['error'] != 0 or force['setup'] != setup:
            raise SafetyError('force sensor state/configuration changed during stationary window')
        qs.append(vector(frame['actual'], 'joint angles'))
        raw.append(vector(force['raw'], 'raw wrench'))
        contact.append(vector(force['contact'], 'contact wrench'))
    qs, raw, contact = np.asarray(qs), np.asarray(raw), np.asarray(contact)
    _require_payload_signal(raw)
    joint_range = np.ptp(qs, axis=0)
    peak_speed = np.max(abs(np.diff(qs, axis=0) / np.diff(times)[:, None]), axis=0)
    std = raw.std(axis=0, ddof=1)
    if np.max(joint_range) > rules.joint_range_rad or np.max(peak_speed) > rules.joint_speed_rad_s:
        raise SafetyError('pose is not stationary; release controls and wait for settling')
    if np.max(std[:3]) > rules.force_std_raw or np.max(std[3:]) > rules.moment_std_raw:
        raise SafetyError('force readings are not steady enough; contact/vibration/thermal drift must be checked')
    return dict(schema=1, kind='static_payload_pose', rules=asdict(rules),
                joint_mean_rad=qs.mean(axis=0).tolist(), raw_mean=raw.mean(axis=0).tolist(),
                contact_mean=contact.mean(axis=0).tolist(), raw_std=std.tolist(),
                joint_range_rad=joint_range.tolist(), peak_joint_speed_rad_s=peak_speed.tolist(),
                first_timestamp=float(times[0]), last_timestamp=float(times[-1]),
                independent_frames=len(frames), force_setup=deepcopy(setup), frames=deepcopy(frames))


def load_payload_capture(path, *, minimum_poses=6):
    if isinstance(path, str) and not path.strip():
        raise SafetyError('采集目录路径为空；请直接填写保存后的 payload_... 完整目录，read -p 后的文字只是提示。')
    path = Path(path)
    manifest = read_json(path / 'session.json')
    if (manifest.get('schema') != 1 or manifest.get('kind') != 'static_payload_capture'
            or manifest.get('state') != 'saved'
            or manifest.get('metadata', {}).get('contact_free_confirmed') is not True):
        raise SafetyError('need an explicitly saved, contact-free payload capture')
    count = manifest.get('pose_count')
    if type(count) is not int or not minimum_poses <= count <= 1000:
        raise SafetyError(f'payload dataset requires >={minimum_poses} complete poses')
    names = [f'pose_{i:03d}.json' for i in range(1, count + 1)]
    if set(manifest.get('files', {})) != set(names):
        raise SafetyError('payload pose files do not match the manifest')
    poses = []
    for name in names:
        content = (path / name).read_bytes()
        if hashlib.sha256(content).hexdigest() != manifest['files'][name]:
            raise SafetyError(f'payload capture checksum mismatch: {name}')
        pose = json.loads(content)
        rules = WindowRules(**pose['rules'])
        # Recompute summaries from retained raw samples, never trust edited means.
        try:
            poses.append(summarize_window(pose['frames'], rules))
        except SafetyError as error:
            raise SafetyError(f'{name}: {error}') from error
    return manifest, poses


def payload_model(profile):
    profile = Path(profile)
    data = yaml.safe_load(profile.read_text())
    robot = data['robot']
    source = Path(robot['urdf'])
    if not source.is_absolute():
        source = profile.parent / source
    chain = SerialChain.from_urdf(source, base_link=robot['base_link'],
                                  flange_link=robot['flange_link'], joint_names=robot['joint_names'])
    transform = validate_transform(data['wrench']['flange_from_sensor'])
    return data, chain, transform


def fit_payload_session(source, profile, *, unit_scale, environment_sign,
                        contact_free_confirmed, max_force_residual_n=.5,
                        max_moment_residual_nm=.03, origin_confirmed=False,
                        enforce_residual_limits=True, fixed_mass_kg=None,
                        gravity_model=RIGID, gain_ridge=RIDGE):
    if gravity_model not in (RIGID, LINEAR):
        raise SafetyError('gravity_model must be rigid or linear_force')
    if contact_free_confirmed is not True:
        raise SafetyError('explicit contact-free confirmation is required; stationary does not mean unloaded')
    if type(environment_sign) is not int or environment_sign not in (-1, 1):
        raise SafetyError('environment_sign must be -1 or +1')
    units = vector(unit_scale, 'unit scale to N/Nm')
    if np.any(units <= 0):
        raise SafetyError('unit scale must be positive')
    manifest, poses = load_payload_capture(source)
    data, chain, transform = payload_model(profile)
    if any(pose['force_setup'] != poses[0]['force_setup'] for pose in poses):
        raise SafetyError('sensor payload/settings changed between poses; use one consistent configuration')
    qs = np.asarray([pose['joint_mean_rad'] for pose in poses])
    raw_si = np.asarray([pose['raw_mean'] for pose in poses]) * units * environment_sign
    gravity = vector(list(data['wrench']['gravity_base_m_s2']) + [0, 0, 0], 'gravity')[:3]
    fit = fit_static_payload(chain, qs, raw_si, transform, gravity_base=gravity,
                             sensor_mount_verified=True, static_contact_free_confirmed=True,
                             max_force_residual_n=max_force_residual_n,
                             max_moment_residual_nm=max_moment_residual_nm,
                             enforce_residual_limits=enforce_residual_limits and gravity_model == RIGID,
                             fixed_mass_kg=fixed_mass_kg)
    gain = None
    if gravity_model == LINEAR:
        # Applied to gravity only. Mass, CoM and moments stay those of the rigid fit.
        local = np.array([chain.sensor_pose(q, transform)[:3, :3].T @ gravity for q in qs])
        residual = np.array(fit.residual_measured_minus_predicted_sensor)
        gain, offset = fit_force_gain(local, residual[:, :3], gain_ridge)
        residual[:, :3] -= local @ gain.T + offset
        force = np.linalg.norm(residual[:, :3], axis=1)
        fit = replace(fit, bias_sensor=tuple(np.asarray(fit.bias_sensor) + np.r_[offset, 0, 0, 0]),
                      force_rms_n=float(np.sqrt(np.mean(force ** 2))), force_max_n=float(force.max()),
                      per_pose_force_error_n=tuple(force.tolist()),
                      residual_measured_minus_predicted_sensor=tuple(map(tuple, residual.tolist())))
        if enforce_residual_limits and (fit.force_max_n > max_force_residual_n
                                        or fit.moment_max_nm > max_moment_residual_nm):
            raise SafetyError(f'payload fit residual too high: {fit.force_max_n:.6g} N, '
                              f'{fit.moment_max_nm:.6g} Nm; no poses were dropped')
    # The estimator sees sign-corrected SI; WrenchModel expects bias in the
    # reported SI convention before applying environment_sign.
    reported_bias = environment_sign * np.asarray(fit.bias_sensor)
    mass_reference = data.get('installation', {}).get('reported_tool_mass_kg')
    comparison = None
    if mass_reference is not None:
        if type(mass_reference) not in (int, float) or not np.isfinite(mass_reference) or mass_reference <= 0:
            raise SafetyError('reported_tool_mass_kg must be a finite positive comparison value')
        comparison = dict(reported_mass_kg=mass_reference, fitted_mass_kg=fit.mass_kg,
            difference_kg=fit.mass_kg - mass_reference,
            difference_percent=100 * (fit.mass_kg - mass_reference) / mass_reference,
            reported_scope=data['installation'].get('reported_tool_mass_scope'),
            includes_wrist_camera=data['installation'].get('reported_tool_mass_includes_wrist_camera'),
            used_as_fit_constraint=False,
            note='Comparison only: include all sensor-downstream parts before interpreting the mass difference.')
    extra = {} if gain is None else dict(force_gravity_gain_kg=gain.tolist())
    return dict(schema=1, kind='payload_fit', **extra, provisional=True, active_feedback_ready=False,
                residual_acceptance=dict(
                    passed=fit.force_max_n <= max_force_residual_n and fit.moment_max_nm <= max_moment_residual_nm,
                    limits_enforced=enforce_residual_limits,
                    max_force_residual_n=max_force_residual_n,
                    max_moment_residual_nm=max_moment_residual_nm,
                    force_max_n=fit.force_max_n, moment_max_nm=fit.moment_max_nm),
                source=str(Path(source).resolve()), source_manifest_sha256=hashlib.sha256(
                    (Path(source) / 'session.json').read_bytes()).hexdigest(),
                profile_sha256=hashlib.sha256(Path(profile).read_bytes()).hexdigest(),
                joint_names=list(chain.joint_names), units={'force':'N', 'moment':'Nm', 'com':'m'},
                raw_unit_scale=units.tolist(), environment_sign=environment_sign,
                fit=asdict(fit), mass_kg=fit.mass_kg, mass_reference_comparison=comparison,
                com_wrench_reference_m=list(fit.com_sensor_m), bias_reported_si=reported_bias.tolist(),
                wrench_reference='controller_raw_wrench_moment_origin',
                geometry_origin_verified=origin_confirmed is True,
                payload_com_sensor_m=list(fit.com_sensor_m) if origin_confirmed is True else None,
                flange_from_sensor_used_for_rotation=transform.tolist(), gravity_base_m_s2=gravity.tolist(),
                training_joint_means_rad=qs.tolist(), force_setup=poses[0]['force_setup'],
                design_rank=10 if fixed_mass_kg is None else 9, scaled_condition_number=1 / fit.scaled_singular_ratio,
                pose_diagnostics=fit.pose_diagnostics,
                pose_residuals=[dict(pose_file=f'pose_{index + 1:03d}.json',
                                    force_error_n=force, moment_error_nm=moment,
                                    compensated_wrench_si=list(residual))
                                for index, (force, moment, residual) in enumerate(zip(
                                    fit.per_pose_force_error_n, fit.per_pose_moment_error_nm,
                                    fit.residual_measured_minus_predicted_sensor))],
                estimator=dict(method=('ordinary_least_squares_static_mass_first_moment_and_6_bias'
                                       if fixed_mass_kg is None else 'fixed_mass_least_squares_first_moment_and_6_bias'),
                    fixed_mass_kg=fixed_mass_kg,
                    gravity_model=gravity_model, gain_ridge=gain_ridge if gain is not None else None,
                    observation_weighting='equal weight per stopped pose; packet counts are not pose counts',
                    dropped_pose_count=0,
                    reference_implementation='https://github.com/kth-ros-pkg/force_torque_tools/blob/kinetic/force_torque_sensor_calib/src/ft_calib.cpp',
                    reference_note='Independent implementation; physical gravity and explicit JAKA sign/units.'),
                validation={'independent_holdout_tested':False, 'known_load_tested':False},
                required_next_checks=['independent held-out free-space poses',
                                      'known external load and units/sign check',
                                      'raw wrench origin versus configured sensor origin'],
                note='No profile/controller settings changed. CoM is relative to the raw moment reference, '
                     'which is not inferred from sensor housing height.')


def validate_payload_session(fit_result, source, profile, *, contact_free_confirmed,
                             max_force_error_n=.75, max_moment_error_nm=.05):
    """Independent stationary poses check compensation; never marks actuation ready."""
    if contact_free_confirmed is not True:
        raise SafetyError('holdout validation requires confirmed contact-free samples')
    fit = read_json(fit_result)
    if fit.get('schema') != 1 or fit.get('kind') != 'payload_fit':
        raise SafetyError('unsupported payload fit result')
    if hashlib.sha256(Path(profile).read_bytes()).hexdigest() != fit['profile_sha256']:
        if fit.get('adopted_provisionally') is True:
            # Adoption changes compensation fields, so the pre-fit file hash
            # necessarily changes. Verify the selected result and model instead.
            from src.calibration.adoption import load_adopted_payload
            _, selected, _, _ = load_adopted_payload(profile)
            if (hashlib.sha256(Path(fit_result).read_bytes()).hexdigest()
                    != selected['payload_calibration']['source_result_sha256']):
                raise SafetyError('validation result differs from the currently adopted payload')
        else:
            raise SafetyError('profile differs from fitted profile; validate the same model and frame configuration')
    for value in (max_force_error_n, max_moment_error_nm):
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise SafetyError('holdout thresholds must be positive and finite')
    manifest, poses = load_payload_capture(source, minimum_poses=3)
    source_hash = hashlib.sha256((Path(source) / 'session.json').read_bytes()).hexdigest()
    if source_hash == fit['source_manifest_sha256']:
        raise SafetyError('holdout must not reuse the training session')
    _, chain, transform = payload_model(profile)
    gravity = np.asarray(fit['gravity_base_m_s2'])
    training_g = np.array([chain.sensor_pose(q, transform)[:3, :3].T @ gravity
                           for q in fit['training_joint_means_rad']])
    training_g /= np.linalg.norm(gravity)
    force_errors, moment_errors, deviations, residuals, pose_reports = [], [], [], [], []
    for index, pose in enumerate(poses):
        if pose['force_setup'] != fit['force_setup']:
            raise SafetyError('force configuration differs from training capture')
        local_g = chain.sensor_pose(pose['joint_mean_rad'], transform)[:3, :3].T @ gravity
        direction = local_g / np.linalg.norm(gravity)
        separation = float(np.degrees(np.arccos(np.clip(np.max(training_g @ direction), -1, 1))))
        if separation < 5:
            raise SafetyError(f'holdout pose {index + 1} orientation too close to training poses '
                              f'({separation:.3f} deg); use >5 degree gravity-direction separation')
        measured = fit['environment_sign'] * np.asarray(pose['raw_mean']) * fit['raw_unit_scale']
        gravitational_force = fit['mass_kg'] * local_g
        predicted = np.r_[gravitational_force, np.cross(fit['com_wrench_reference_m'], gravitational_force)]
        predicted[:3] += np.asarray(fit.get('force_gravity_gain_kg', np.zeros((3, 3)))) @ local_g
        predicted += fit['environment_sign'] * np.asarray(fit['bias_reported_si'])
        error = measured - predicted
        force_errors.append(float(np.linalg.norm(error[:3])))
        moment_errors.append(float(np.linalg.norm(error[3:])))
        deviations.append(separation)
        residuals.append(error)
        pose_reports.append(dict(pose_file=f'pose_{index + 1:03d}.json',
            compensated_wrench_si=error.tolist(), force_error_n=force_errors[-1],
            moment_error_nm=moment_errors[-1], training_separation_degrees=separation,
            passed=force_errors[-1] <= max_force_error_n and moment_errors[-1] <= max_moment_error_nm))
    passed = max(force_errors) <= max_force_error_n and max(moment_errors) <= max_moment_error_nm
    return dict(schema=1, kind='payload_holdout_validation', passed=passed,
                active_feedback_ready=False, source=str(Path(source).resolve()),
                source_manifest_sha256=source_hash,
                fit_result_sha256=hashlib.sha256(Path(fit_result).read_bytes()).hexdigest(),
                independent_poses=len(poses), force_errors_n=force_errors,
                moment_errors_nm=moment_errors, minimum_training_separation_degrees=min(deviations),
                pose_residuals=pose_reports,
                mean_compensated_wrench_si=np.mean(residuals, axis=0).tolist(),
                pose_diagnostics=payload_pose_diagnostics(chain,
                    [pose['joint_mean_rad'] for pose in poses], transform, gravity_base=gravity),
                limits=dict(force_n=max_force_error_n, moment_nm=max_moment_error_nm),
                note='Independent static validation only; dynamic inertia/contact direction and actuator stop remain unverified.')
