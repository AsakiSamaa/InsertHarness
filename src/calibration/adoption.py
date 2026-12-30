"""Explicit, traceable provisional payload adoption; no hardware access."""
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import yaml

from src.common.safety import SafetyError
from src.calibration.workflow import fit_payload_session, load_payload_capture, payload_model, read_json, save_result, validate_payload_session


def _sha(content):
    return hashlib.sha256(content).hexdigest()


def _model_fingerprint(profile, data):
    source = Path(data['robot']['urdf'])
    if not source.is_absolute():
        source = Path(profile).parent / source
    model = dict(robot=data['robot'], urdf_sha256=_sha(source.read_bytes()),
                 flange_from_sensor=data['wrench']['flange_from_sensor'],
                 gravity_base_m_s2=data['wrench']['gravity_base_m_s2'])
    return _sha(json.dumps(model, sort_keys=True, separators=(',', ':'), allow_nan=False).encode())


def _replace_profile(profile, previous, text):
    """One atomic replacement; an interrupted write cannot leave partial YAML."""
    profile = Path(profile)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=profile.parent,
                                         prefix='.' + profile.name + '.', delete=False) as file:
            temporary = Path(file.name)
            file.write(text)
            file.flush()
            os.fsync(file.fileno())
        os.chmod(temporary, profile.stat().st_mode & 0o777)
        if profile.read_bytes() != previous:
            raise SafetyError('profile changed during provisional adoption; no configuration replaced')
        os.replace(temporary, profile)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def adopt_payload_session(source, profile, output_root, *, unit_scale, environment_sign,
                          contact_free_confirmed, reason, origin_confirmed=False, fixed_mass_kg=None,
                          validation_session=None):
    """Select an existing fit despite engineering residual limits, by explicit request.

    The original limits, failed checks, complete fit and previous YAML are retained.
    This does not certify an independent validation or authorize active reflection.
    """
    if not isinstance(reason, str) or not reason.strip():
        raise SafetyError('provisional adoption requires the operator reason')
    profile = Path(profile).resolve()
    validation_source = str(Path(validation_session).resolve()) if validation_session is not None else None
    previous = profile.read_bytes()
    data, _, _ = payload_model(profile)
    current = data.get('payload_calibration', {})
    if (isinstance(current, dict) and current.get('adopted_provisionally') is True
            and current.get('source_session') == str(Path(source).resolve())
            and current.get('validation_session') == validation_source
            and current.get('operator_reason') == reason.strip()
            and current.get('fixed_mass_kg') == fixed_mass_kg
            and type(fixed_mass_kg) in (int, float, type(None))
            and current.get('geometry_origin_verified') is (origin_confirmed is True)
            and data['wrench'].get('unit_scale') == list(unit_scale)
            and data['wrench'].get('environment_sign') == environment_sign):
        existing, _, _, _ = load_adopted_payload(profile)
        if contact_free_confirmed is not True:
            raise SafetyError('explicit contact-free confirmation is required')
        # Re-read and validate all samples even when reusing the selected result.
        load_payload_capture(source)
        if _sha((Path(source) / 'session.json').read_bytes()) != existing['source_manifest_sha256']:
            raise SafetyError('capture manifest changed after payload adoption')
        if validation_source:
            load_payload_capture(validation_source, minimum_poses=3)
            if _sha((Path(validation_source) / 'session.json').read_bytes()) != existing['adoption']['validation_manifest_sha256']:
                raise SafetyError('validation manifest changed after payload adoption')
        path = Path(current['source_result'])
        return (path if path.is_absolute() else profile.parent / path).resolve(), existing
    result = fit_payload_session(source, profile, unit_scale=unit_scale,
        environment_sign=environment_sign, contact_free_confirmed=contact_free_confirmed,
        origin_confirmed=origin_confirmed, enforce_residual_limits=False, fixed_mass_kg=fixed_mass_kg)
    result.update(adopted_provisionally=True, accepted_calibration=False,
        note='Local static compensation only. CoM uses the controller raw moment reference. No controller writes.',
        model_fingerprint_sha256=_model_fingerprint(profile, data),
        adoption=dict(operator_reason=reason.strip(),
                      scope='provisional_static_compensation_no_motor_output_permission',
                      original_limits_passed=result['residual_acceptance']['passed'],
                      independent_validation_passed=False,
                      previous_profile_text=previous.decode('utf-8'),
                      previous_profile_sha256=_sha(previous)))
    if validation_source:
        # Keep the measurements in linked reports. Selection of a static
        # model and independent qualification of that model are separate.
        train_meta = read_json(Path(source) / 'session.json')['metadata']
        held_manifest = Path(validation_source) / 'session.json'
        held_meta = read_json(held_manifest)['metadata']
        if (held_meta.get('training_session', result['source']) != result['source']
                or any(train_meta.get(k) != held_meta.get(k) for k in ('tool_description', 'sensor_model', 'robot_ip'))):
            raise SafetyError('holdout does not match the selected payload session')
        result['adoption'].update(validation_session=validation_source,
                                  validation_manifest_sha256=_sha(held_manifest.read_bytes()))
        result.update(sensor_model=train_meta.get('sensor_model'), tool=train_meta.get('tool_description', ''))
        if result['sensor_model'] and result['sensor_model'] != data.get('sensor_model'):
            result['mass_reference_comparison'] = None
    path = save_result(output_root, 'payload_fit', result)
    # Use the persisted representation (plain Python numbers/lists) for YAML.
    result = json.loads(path.read_text())
    if validation_source:
        report = validate_payload_session(path, validation_source, profile,
                                          contact_free_confirmed=contact_free_confirmed)
        if report['source_manifest_sha256'] != result['adoption']['validation_manifest_sha256']:
            raise SafetyError('validation manifest changed during payload adoption')
        report_path = save_result(output_root, 'payload_validation', report)
    new = deepcopy(data)
    wrench = new['wrench']
    verification = new.setdefault('verified', {})
    if wrench.get('unit_scale') != result['raw_unit_scale']:
        verification['wrench_units'] = False
    if wrench.get('environment_sign') != result['environment_sign']:
        verification['wrench_sign'] = False
    verification['payload_compensation'] = False
    wrench.update(channel='raw', unit_scale=result['raw_unit_scale'],
                  environment_sign=result['environment_sign'], bias=result['bias_reported_si'],
                  payload_mass_kg=result['mass_kg'],
                  payload_com_sensor_m=result['payload_com_sensor_m'])
    new['payload_calibration'] = dict(
        adopted_provisionally=True, active_feedback_ready=False,
        source_result=os.path.relpath(path, profile.parent), source_result_sha256=_sha(path.read_bytes()),
        source_session=result['source'], source_manifest_sha256=result['source_manifest_sha256'],
        operator_reason=reason.strip(),
        com_wrench_reference_m=result['com_wrench_reference_m'],
        wrench_reference=result['wrench_reference'], geometry_origin_verified=result['geometry_origin_verified'],
        model_fingerprint_sha256=result['model_fingerprint_sha256'])
    if validation_source:
        if result['sensor_model'] and new.get('sensor_model') != result['sensor_model']:
            new['sensor_model'] = result['sensor_model']
            verification.update(sensor_transform=False, wrench_units=False, wrench_sign=False)
        new['payload_calibration'].update(
            mode='static_compensation', tool=result['tool'], validation_session=validation_source,
            source_validation=os.path.relpath(report_path, profile.parent),
            source_validation_sha256=_sha(report_path.read_bytes()))
    else:
        new['payload_calibration'].update(residual_acceptance=result['residual_acceptance'],
                                          independent_validation_passed=False)
    if fixed_mass_kg is not None:
        new['payload_calibration']['fixed_mass_kg'] = result['mass_kg']
    text = ('# Operator-selected static compensation. Measurement reports are linked below.\n'
            '# This profile grants no motor-output permission.\n'
            + yaml.safe_dump(new, allow_unicode=True, sort_keys=False))
    _replace_profile(profile, previous, text)
    return path, result


def load_adopted_payload(profile):
    """Load selected provisional parameters with provenance and model checks.

    Returns (fit result, profile mapping, robot chain, flange_from_sensor).
    The CoM is expressed about the controller raw moment origin; callers must
    not pretend that this certifies the physical sensor origin or reflection.
    """
    profile = Path(profile)
    data, chain, mount = payload_model(profile)
    adopted = data.get('payload_calibration')
    if not isinstance(adopted, dict) or adopted.get('adopted_provisionally') is not True:
        raise SafetyError('no operator-adopted provisional payload in this profile')
    try:
        path = Path(adopted['source_result'])
        if not path.is_absolute():
            path = profile.parent / path
        content = path.read_bytes()
        if _sha(content) != adopted['source_result_sha256']:
            raise SafetyError('adopted payload result checksum differs')
        result = json.loads(content)
        if (result.get('schema') != 1 or result.get('kind') != 'payload_fit'
                or result.get('adopted_provisionally') is not True
                or result.get('active_feedback_ready') is not False
                or result.get('provisional') is not True):
            raise SafetyError('invalid provisional payload result')
        if _model_fingerprint(profile, data) != result['model_fingerprint_sha256']:
            raise SafetyError('robot model or gravity geometry changed after payload adoption')
        for key, expected in [('source_session', result['source']),
                              ('fixed_mass_kg', result.get('estimator', {}).get('fixed_mass_kg')),
                              ('source_manifest_sha256', result['source_manifest_sha256']),
                              ('model_fingerprint_sha256', result['model_fingerprint_sha256']),
                              ('geometry_origin_verified', result['geometry_origin_verified']),
                              ('wrench_reference', result['wrench_reference']),
                              ('operator_reason', result['adoption']['operator_reason']),
                              ('active_feedback_ready', False)]:
            if adopted.get(key) != expected:
                raise SafetyError(f'adopted payload metadata differs from recorded {key}')
        wrench = data['wrench']
        if wrench.get('channel') != 'raw':
            raise SafetyError('provisional payload requires the raw wrench channel')
        for key, expected in [('unit_scale', result['raw_unit_scale']),
                              ('environment_sign', result['environment_sign']),
                              ('bias', result['bias_reported_si']),
                              ('payload_mass_kg', result['mass_kg'])]:
            actual = np.asarray(wrench.get(key), dtype=float)
            target = np.asarray(expected, dtype=float)
            if actual.shape != target.shape or not np.isfinite(actual).all() or not np.array_equal(actual, target):
                raise SafetyError(f'adopted payload profile differs from recorded {key}')
        com = np.asarray(adopted['com_wrench_reference_m'], dtype=float)
        if com.shape != (3,) or not np.array_equal(com, result['com_wrench_reference_m']):
            raise SafetyError('adopted payload raw-reference CoM differs from recorded result')
        if result['adoption'].get('validation_session'):
            if (adopted.get('mode') != 'static_compensation'
                    or adopted.get('validation_session') != result['adoption']['validation_session']
                    or adopted.get('tool') != result['tool']
                    or (result['sensor_model'] and data.get('sensor_model') != result['sensor_model'])
                    or 'independent_validation_passed' in adopted or 'residual_acceptance' in adopted
                    or result['adoption']['independent_validation_passed'] is not False
                    or result['accepted_calibration'] is not False
                    or result['adoption']['original_limits_passed'] != result['residual_acceptance']['passed']
                    or data['verified']['payload_compensation'] is not False):
                raise SafetyError('static compensation selection differs from its report')
            content = (profile.parent / adopted['source_validation']).read_bytes()
            report = json.loads(content)
            if (_sha(content) != adopted['source_validation_sha256']
                    or report['kind'] != 'payload_holdout_validation'
                    or report['fit_result_sha256'] != adopted['source_result_sha256']
                    or report['source'] != adopted['validation_session']
                    or report['source_manifest_sha256'] != result['adoption']['validation_manifest_sha256']
                    or report['active_feedback_ready'] is not False):
                raise SafetyError('static compensation validation report does not match')
        elif (adopted.get('independent_validation_passed') is not False
              or adopted.get('residual_acceptance') != result['residual_acceptance']):
            raise SafetyError('adopted payload residual acceptance record differs')
    except (KeyError, TypeError, ValueError, OSError) as error:
        raise SafetyError(f'invalid adopted payload provenance: {error}') from error
    return result, data, chain, mount
