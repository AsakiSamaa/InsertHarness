"""Load the installed station, hand-eye and payload files without copying calibration."""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

MAX_ROTATION_DEG_S = 1.5


@dataclass
class Calibration:
    cfg: dict
    station: object
    hand: object
    chain: object
    eyes: dict
    observation: object = None


def _wrench_limits(motion, options):
    """Apply local limits without changing the station defaults used by other clients."""
    limits = {}
    for name in ("force_stop_N", "moment_stop_Nm", "free_stop_N", "contact_stop_N"):
        # Older Fast-RUA profiles inherit both overall limits from the station.
        value = options[name] if name in options else motion[name]
        if type(value) not in (int, float) or not 0 < value <= 10:
            raise ValueError(f"invalid {name} (maximum 10)")
        limits[name] = float(value)
    for name in ("free_stop_N", "contact_stop_N"):
        limits[name] = min(limits[name], limits["force_stop_N"])
    return limits


def _insertion_limits(motion, settings):
    """Resolve insertion-only overrides after loading the ordinary station limits."""
    from src.control.primitives import contact_limits
    from src.control.unload import unload_limits
    from src.safety.station import MAX_INSERTION_STOP_N

    # Both insertion_motion.force_stop_N and insertion_motion.contact_stop_N
    # must explicitly allow a higher contact stop. Each omitted field inherits
    # the already capped top-level value. Free travel retains the lower limit.
    limits = {}
    for name in ("force_stop_N", "contact_stop_N"):
        value = settings.get(name, motion[name])
        if type(value) not in (int, float) or not 0 < value <= MAX_INSERTION_STOP_N:
            raise ValueError(f"invalid insertion_motion.{name} (maximum {MAX_INSERTION_STOP_N:g})")
        limits[name] = float(value)
    limits["free_stop_N"] = motion["free_stop_N"]
    limits["contact_limits"] = contact_limits(settings.get("contact_limits"))
    limits["unload_limits"] = unload_limits(settings.get("unload_limits"))
    # Older files specified one global hard cap and three local phase caps.
    # Keep restrictions from the station YAML and the local insertion profile.
    # The shared guard uses the strictest former phase for all contact actions.
    for source in (motion, settings):
        if "force_ceiling_N" not in source:
            continue
        ceilings = source["force_ceiling_N"]
        if (not isinstance(ceilings, dict) or set(ceilings) != {"global", "seek", "feed", "spiral"}
                or any(type(v) not in (int, float) or not 0 < v < np.inf for v in ceilings.values())):
            raise ValueError("invalid insertion_motion.force_ceiling_N")
        limits["force_stop_N"] = min(limits["force_stop_N"], ceilings["global"])
        local = limits["contact_limits"]
        local["force_N"] = min(local["force_N"], *ceilings.values())
    for name in ("free_stop_N", "contact_stop_N"):
        limits[name] = min(limits[name], limits["force_stop_N"])
    return limits


def apply_motion_profile(m, options, *, motion_profile):
    """Resolve the same station limits for physical and simulated actuators."""
    from src.planning.joint_motion import MAX_FREE_SPEED_MM_S

    if motion_profile not in ("legacy", "insertion"):
        raise ValueError("motion_profile must be legacy or insertion")
    m["motion_profile"] = motion_profile
    m.update(_wrench_limits(m, options))
    for key in ("seek_mm_s", "feed_mm_s"):
        if key in options:
            m[key] = float(options[key])
    rotation = options.get("rotation_speed_deg_s", MAX_ROTATION_DEG_S)
    if type(rotation) not in (int, float) or not 0 < rotation <= MAX_ROTATION_DEG_S:
        raise ValueError(f"invalid rotation_speed_deg_s (maximum {MAX_ROTATION_DEG_S})")
    m["rotation_speed_deg_s"] = float(rotation)
    if motion_profile == "insertion":
        # Absolute limits for the local Cartesian servo. They have no relation
        # to the speed override used by the separate teaching return program.
        settings = options.get("insertion_motion")
        if not isinstance(settings, dict):
            raise ValueError("insertion profile requires an insertion_motion configuration")
        m.update(_insertion_limits(m, settings))
        m.pop("force_ceiling_N", None)
        if "probe_rcm" in settings:
            params = settings["probe_rcm"]
            keys = {"probe_mm", "probe_mrad", "correction_mm", "correction_mrad", "settle_min_s", "settle_max_s"}
            if (not isinstance(params, dict) or set(params) != keys
                    or any(type(v) not in (int, float) or not np.isfinite(v) or v <= 0 for v in params.values())
                    or params["settle_min_s"] > params["settle_max_s"]):
                raise ValueError("invalid insertion_motion.probe_rcm")
            m["probe_rcm"] = params.copy()
        for name, default, cap in (("free_joint_rad_s", .30, .35),
                                   ("rotation_speed_deg_s", rotation, 10.0),
                                   ("tare_duration_s", 1., 3.)):
            value = settings.get(name, default)
            if type(value) not in (float, int) or not 0 < value <= cap:
                raise ValueError(f"invalid insertion_motion.{name}")
            m[name] = float(value)
    for name, cap in (("max_step_mm", 200), ("max_turn_deg", 10),
                      ("speed_mm_s", MAX_FREE_SPEED_MM_S)):
        if not 0 < float(options[name]) <= cap:
            raise ValueError(f"invalid {name} (maximum {cap})")
        m[name] = float(options[name])


def load_calibration(config, *, observation_model=None, use_config_observation=True, motion_profile="legacy"):
    path = Path(config).resolve()
    options = json.loads(path.read_text())
    station_file = (path.parent / options["station"]).resolve()

    from src.drivers.hand_adapter import hand_profile
    from src.calibration.inspect_grasp import kinematics
    from src.calibration.rig import HandEye, array, read_config, transform

    cfg = read_config(station_file)
    chain = kinematics(cfg["teleop_root"])
    from src.common.config import load_config

    profile = options.get("gripper_config")
    station = load_config((path.parent / profile).resolve() if profile else None)
    sources = cfg["calibration_sources"]
    observation = None
    if observation_model is None and use_config_observation and options.get("observation_model"):
        observation_model = path.parent / options["observation_model"]
    if observation_model is not None:
        from src.calibration.observation_model import ObservationModel

        observation = ObservationModel.read(observation_model, cfg["cameras"])
        eyes = observation.eyes
    else:
        selected = yaml.safe_load(sources.read_text())
        eyes = {role: HandEye.from_file((sources.parent / selected[role]).resolve(),
                                       role, serial, diagnostic=True)
                for role, serial in cfg["cameras"].items()}
    m = cfg["motion"]
    axes = options.get("workspace_axes", "xyz")
    if axes not in ("xy", "xyz"):
        raise ValueError("workspace_axes must be xy or xyz")
    m["workspace_axes"] = axes
    if axes == "xy":
        # Local projection only. Keep the station YAML and other clients' XYZ bounds intact.
        for key in ("workspace_mm", "view_workspace_mm"):
            if key == "workspace_mm" or m.get(key) is not None:
                m[key] = array(m[key], (2, 3))[:, :2].tolist()
    hand, m["hand_raw"] = hand_profile(station, m.get("hand_raw"))
    m["gripper_driver"] = hand.driver
    if options.get("flange_T_hand") is not None:
        m["flange_T_hand"] = transform(options["flange_T_hand"]).tolist()
    if hand.driver == "dm_tac_g" and options.get("flange_T_hand") is None:
        raise ValueError("DM-Tac G needs the installed flange_T_hand in metres")
    if "raw_moment_origin_flange_m" in options:
        # The point for the raw moments is independent of the mounting surface
        # and of the per-grasp tip. The measured sensor axes stay unchanged.
        origin = array(options["raw_moment_origin_flange_m"], (3,))
        if not np.isfinite(origin).all() or np.linalg.norm(origin) > 1.0:
            raise ValueError("invalid flange-to-moment-origin translation in metres")
        m["raw_moment_origin_flange_m"] = origin.tolist()
    if options.get("wrench_profile"):
        m["wrench_profile"] = (path.parent / options["wrench_profile"]).resolve()
        if options.get("wrench_validation"):
            report = path.parent / options["wrench_validation"]
            validation = json.loads(report.read_text()) if report.is_file() else {}
            # Only report results for the exact fit used in this session.
            if (validation.get("kind") == "payload_holdout_validation" and
                    validation.get("fit_result_sha256") == hashlib.sha256(m["wrench_profile"].read_bytes()).hexdigest()):
                m["wrench_validation"] = dict(source=str(report.resolve()), passed=validation["passed"],
                                               poses=validation["independent_poses"],
                                               max_force_n=max(validation["force_errors_n"]),
                                               max_moment_nm=max(validation["moment_errors_nm"]))
    elif hand.driver == "dm_tac_g":
        # A different effector changes mass and first moments. Bare sensor
        # readings are still useful while acquiring the new stationary poses.
        m["wrench_profile"] = None
        source = cfg["teleop_root"] / "teleop/calibration/haptic.yaml"
        sensor = yaml.safe_load(source.read_text())["wrench"]
        m["raw_sensor"] = dict(raw_unit_scale=sensor["unit_scale"],
                               flange_T_reference=sensor["flange_from_sensor"])
    elif not m.get("wrench_profile"):
        source = cfg["teleop_root"] / "teleop/calibration/haptic.yaml"
        payload = yaml.safe_load(source.read_text())["payload_calibration"]
        m["wrench_profile"] = (source.parent / payload["source_result"]).resolve()
    if m.get("joint_limits_rad") is None:
        m["joint_limits_rad"] = [np.asarray(station.joint_lower) + station.limit_margin,
                                 np.asarray(station.joint_upper) - station.limit_margin]
    # One switch selects feedback, interpolation and scheduling together.
    hz = os.environ.get("JAKA_SERVO_HZ")
    if hz is not None:
        if hz not in ("20", "125"):
            raise ValueError("JAKA_SERVO_HZ selects the 20 or 125 Hz station profile")
        m["period_s"] = 1. / int(hz)
    if m["period_s"] not in (.05, .008):
        raise ValueError("unsupported JAKA period")
    m["primary_10004"] = m["period_s"] == .008
    m["status_10004"] = not m["primary_10004"] and options.get("status_10004") is True
    apply_motion_profile(m, options, motion_profile=motion_profile)
    if motion_profile == "insertion":
        m["bundled_calibration"] = True
    stroke_limit = .100 if hand.driver == "dm_tac_g" else .050
    if not 0 < float(options["stroke_m"]) <= stroke_limit:
        raise ValueError(f"invalid stroke_m (maximum {stroke_limit})")
    m["stroke_m"] = float(options["stroke_m"])
    if axes == "xyz" and hand.driver == "dm_tac_g":
        # Fixed installation points in the jaw frame, independent of any live RGB-D.
        jaw_T_flange = np.linalg.inv(transform(m["flange_T_hand"]))
        half = m["stroke_m"] / 2
        points = {
            "flange": jaw_T_flange[:3, 3],
            "wrist": (jaw_T_flange @ eyes["wrist"].pose)[:3, 3],
            "finger_minus": [0., -half, 0.],
            "finger_plus": [0., half, 0.],
        }
        if "raw_moment_origin_flange_m" in m:
            points["moment_origin"] = (jaw_T_flange @ np.r_[m["raw_moment_origin_flange_m"], 1.])[:3]
        m["tool_anchors_mm"] = 1000 * np.asarray(list(points.values()))
        m["tool_anchor_names"] = tuple(points)
    # Keep the same nominal servo-time budget across the two command periods.
    cfg["step_limit"] = round(int(options["step_limit"]) * .05 / m["period_s"])
    return Calibration(cfg, station, hand, chain, eyes, observation)
