"""Per-run static calibration and JAKA station checks for fresh round-peg episodes.

The teleoperation calibration library supplies the estimator, never a motor
permission. This module does no device I/O and writes only in the run directory.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

FORCE_N = 2.0
# The static fit and the empty-jaw check use different moment origins.
STATIC_MOMENT_NM = 0.10
START_TCP_MOMENT_NM = 1.0


def _capture(record, station, purpose, sessions, *, bundled=False):
    directory = Path(record["source"])
    # A relocated checkout keeps the original signed-off report and manifest bytes.
    # V7 uses its own matching, hash-checked copy. Legacy sessions still
    # prefer their installed source, falling back only after relocation.
    if ((bundled or not directory.exists()) and directory.is_absolute()
            and directory.parts[-4:-1] == ("teleop", "calibration", "sessions")
            and directory.name.startswith("payload_")):
        directory = (sessions / directory.name).resolve()
        if directory.parent != sessions.resolve():
            raise ValueError("载荷采集目录不在本工位标定目录内")
    content = (directory / "session.json").read_bytes()
    if hashlib.sha256(content).hexdigest() != record["source_manifest_sha256"]:
        raise ValueError("采集清单与原始报告不匹配")
    manifest = json.loads(content)
    meta = manifest["metadata"]
    if (
        meta["purpose"] != purpose
        or meta["contact_free_confirmed"] is not True
        or meta["axes_aligned_confirmed"] is not True
        or meta["robot_ip"] != station.robot_ip
        or meta["sensor_channel"] != "controller raw wrench"
        or meta["sensor_model"] != "JK-SE-VI-200"
        or "DM-Tac G" not in meta["tool_description"]
    ):
        raise ValueError("采集工位、传感器、夹爪、轴向或无接触确认不匹配")
    return directory, meta


def _write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def _reassess(calibration, directory):
    from src.calibration.workflow import fit_payload_session, validate_payload_session

    m = calibration.cfg["motion"]
    if not m.get("wrench_profile") or not m.get("wrench_validation"):
        raise ValueError("缺少匹配的拟合及独立验证采集来源")
    original = Path(m["wrench_profile"]).read_bytes()
    fit = json.loads(original)
    validation = json.loads(Path(m["wrench_validation"]["source"]).read_text())
    if (
        validation["kind"] != "payload_holdout_validation"
        or validation["fit_result_sha256"] != hashlib.sha256(original).hexdigest()
    ):
        raise ValueError("两份采集报告不配对")
    profile = calibration.cfg["teleop_root"] / "teleop/calibration/haptic.yaml"
    sessions = profile.parent / "sessions"
    train, train_meta = _capture(fit, calibration.station, "train", sessions, bundled=m.get("bundled_calibration", False))
    test, test_meta = _capture(validation, calibration.station, "holdout", sessions, bundled=m.get("bundled_calibration", False))
    if (
        train.resolve() == test.resolve()
        or Path(test_meta["training_session"]).resolve() != Path(fit["source"]).resolve()
        or test_meta["tool_description"] != train_meta["tool_description"]
    ):
        raise ValueError("拟合与验证采集重复或工件配置不匹配")
    # Fit only to the original training poses. Never tune on the holdout.
    current = fit_payload_session(
        train,
        profile,
        unit_scale=fit["raw_unit_scale"],
        environment_sign=fit["environment_sign"],
        contact_free_confirmed=train_meta["contact_free_confirmed"],
        max_force_residual_n=FORCE_N,
        max_moment_residual_nm=STATIC_MOMENT_NM,
        enforce_residual_limits=True,
        fixed_mass_kg=fit["estimator"]["fixed_mass_kg"],
        **({} if "force_gravity_gain_kg" not in fit else
           {k: fit["estimator"][k] for k in ("gravity_model", "gain_ridge")}),
    )
    for key in ("force_setup", "raw_unit_scale", "environment_sign", "units"):
        if current[key] != fit[key]:
            raise ValueError(f"复算与选定的工位参数不符 {key}")
    # The solver may be linked to a different BLAS than acquisition.
    for key in (
        "mass_kg",
        "com_wrench_reference_m",
        "bias_reported_si",
        "gravity_base_m_s2",
        "flange_from_sensor_used_for_rotation",
        *(["force_gravity_gain_kg"] if "force_gravity_gain_kg" in fit else []),
    ):
        if np.shape(current[key]) != np.shape(fit[key]) or not np.allclose(
            current[key], fit[key], rtol=1e-10, atol=1e-12
        ):
            raise ValueError(f"复算与选定的工位参数不符 {key}")
    current.update(sensor_model=train_meta["sensor_model"], tool=train_meta["tool_description"])
    fit_path = directory / "peg-static-fit.json"
    _write(fit_path, current)
    holdout = validate_payload_session(
        fit_path,
        test,
        profile,
        contact_free_confirmed=test_meta["contact_free_confirmed"],
        max_force_error_n=FORCE_N,
        max_moment_error_nm=STATIC_MOMENT_NM,
    )
    validation_path = directory / "peg-static-validation.json"
    _write(validation_path, holdout)
    if (
        len(current["pose_residuals"]) != len(fit["pose_residuals"])
        or holdout["independent_poses"] != validation["independent_poses"]
        or current["source_manifest_sha256"] != fit["source_manifest_sha256"]
        or holdout["source_manifest_sha256"] != validation["source_manifest_sha256"]
    ):
        raise ValueError("复算未覆盖原始采集")
    # Keep the historical decisions for audit. Only these new, independently
    # scored static files are loaded by this episode's compensation model.
    report = dict(
        scope="static_compensation",
        about="raw_moment_origin",
        force_limit_N=FORCE_N,
        moment_limit_Nm=STATIC_MOMENT_NM,
        fit_poses=len(current["pose_residuals"]),
        fit_passed=current["residual_acceptance"]["passed"],
        holdout_poses=holdout["independent_poses"],
        holdout_passed=holdout["passed"],
        max_holdout_force_N=max(holdout["force_errors_n"]),
        max_holdout_moment_Nm=max(holdout["moment_errors_nm"]),
        fit_sha256=holdout["fit_result_sha256"],
        validation_sha256=hashlib.sha256(validation_path.read_bytes()).hexdigest(),
        original=dict(
            profile=str(m["wrench_profile"]),
            validation=m["wrench_validation"],
            active_feedback_ready=fit.get("active_feedback_ready"),
        ),
    )
    m["wrench_profile"] = fit_path
    m["wrench_validation"] = dict(
        source=str(validation_path),
        passed=holdout["passed"],
        poses=holdout["independent_poses"],
        max_force_n=report["max_holdout_force_N"],
        max_moment_nm=report["max_holdout_moment_Nm"],
    )
    return report


def prepare_peg(calibration, directory):
    """Only the fresh peg launcher opts in. A failed audit cannot fall back to legacy flags."""
    from src.common.safety import SafetyError

    m = calibration.cfg["motion"]
    try:
        result = _reassess(calibration, Path(directory))
    except (OSError, KeyError, TypeError, ValueError, SafetyError) as exc:
        result = dict(scope="static_compensation", error=str(exc), fit_passed=False, holdout_passed=False)
    m["peg_static"] = result
    _write(Path(directory) / "peg-static.json", result)
    return result


def station_blockers(m, *, contact=True):
    """Authority for the JAKA peg task. Live state and manual review remain separate."""
    from src.safety.station import insertion_issues

    result = m.get("peg_static") or {}
    issues = []
    if result.get("fit_passed") is not True or result.get("holdout_passed") is not True:
        issues.append("圆销静态补偿复核未通过 " + result.get("error", "拟合或独立验证误差超限"))
    if m.get("tool_and_workpiece_verified") is not True:
        issues.append("工位尚未确认工具和工件")
    if m.get("timing_and_watchdog_tested") is not True:
        issues.append("工位尚未确认控制时序和看门狗")
    if m.get("gripper_driver") != "dm_tac_g" or m.get("grasp_mode") != "estimate":
        issues.append("圆销工位要求 DM-Tac G 和逐次实测尖端")
    if contact:
        issues.extend(insertion_issues(m))
    return issues


def peg_model_loaded(port):
    """Check the files actually consumed, including the independent validation."""
    m = port.m
    static = m.get("peg_static") or {}
    validation = m.get("wrench_validation") or {}
    if (
        not m.get("wrench_profile")
        or port.wrench is None
        or validation.get("passed") is not True
        or static.get("fit_passed") is not True
        or static.get("holdout_passed") is not True
    ):
        return False
    try:
        data = Path(m["wrench_profile"]).read_bytes()
        validation_data = Path(validation["source"]).read_bytes()
        if hashlib.sha256(validation_data).hexdigest() != static["validation_sha256"]:
            return False
        checked = json.loads(validation_data)
        return (
            hashlib.sha256(data).hexdigest() == static["fit_sha256"] == checked["fit_result_sha256"]
            and checked["passed"] is True
            and checked["kind"] == "payload_holdout_validation"
            and checked["independent_poses"] == static["holdout_poses"]
            and port.fit["residual_acceptance"]["passed"] is True
            and port.fit["residual_acceptance"]["limits_enforced"] is True
            and port.fit["units"] == {"force": "N", "moment": "Nm", "com": "m"}
            and port.fit["wrench_reference"] == "controller_raw_wrench_moment_origin"
            and port.fit["sensor_model"] == "JK-SE-VI-200"
            and np.array_equal(port.sensor[:3, 3], m["raw_moment_origin_flange_m"])
            and np.array_equal(port.tip, m["flange_T_hand"])
        )
    except (OSError, KeyError, TypeError, ValueError):
        return False


def start_wrench_report(state):
    """Evaluate the current compensated empty-jaw TCP, in base axes."""
    w = np.asarray(state["wrench_world"], dtype=float)
    report = dict(about="jaw_center", force_limit_N=FORCE_N, moment_limit_Nm=START_TCP_MOMENT_NM,
                  force_norm_N=None, moment_norm_Nm=None, within_limits=False)
    if w.shape != (6,) or not np.isfinite(w).all():
        return report
    force, moment = float(np.linalg.norm(w[:3])), float(np.linalg.norm(w[3:]))
    report.update(force_norm_N=force, moment_norm_Nm=moment,
                  within_limits=force <= FORCE_N and moment <= START_TCP_MOMENT_NM)
    return report


def check_start_wrench(state):
    report = start_wrench_report(state)
    if report["force_norm_N"] is None:
        raise ValueError("空夹 TCP 六维力无效")
    if not report["within_limits"]:
        raise ValueError(f"当前空夹 TCP 残差超限，合力 {report['force_norm_N']:.3f} N（上限 {FORCE_N:g} N），"
                         f"合力矩 {report['moment_norm_Nm']:.4f} N·m（上限 {START_TCP_MOMENT_NM:g} N·m）")
