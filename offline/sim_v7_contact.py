"""Synthetic MuJoCo diagnostic only. Each phase starts afresh above a circular hole.

The fixed peg is driven by the bundled environment's simulated joint servos.
No robot interfaces or hooks. Geometry and substep peaks are for scoring only.
"""

import json

import mujoco
import numpy as np
from simulation.jaka.env import CONTROL_HZ, PegInHoleEnv
from src.control.primitives import Compliance, _Scan

from offline.replay_v7_contact import CEILING_N, CONTACT_COUNT, DETECT_N, SETPOINT_N, TARE_COUNT, TARE_S, _limit


def trial(phase, offset_mm, observation_s, *, speed_scale=1.0):
    """Observe one intervention for a finite number of physics samples."""
    target = SETPOINT_N[phase]
    dt = 1 / CONTROL_HZ
    ticks = round(CONTROL_HZ * observation_s)
    if ticks < 1 or not 0 < speed_scale <= 1:
        raise ValueError("empty simulation observation")
    with PegInHoleEnv(use_meshes=False) as env:
        obs = env.reset(hole_offset_mm=(offset_mm, 0), height_mm=2.0)
        baseline = [obs["wrench_world"]]
        while len(baseline) < TARE_COUNT or obs["time_s"] < TARE_S:
            obs = env.step()
            baseline.append(obs["wrench_world"])
        zero = np.mean(baseline, axis=0)
        p = Compliance(radius=1, pitch=0.08, scan_mm_s=0.2)
        scan = _Scan(p, "spiral")
        start = obs["target_m"][:2].copy()
        center = np.zeros(2)
        velocity = np.zeros(2)
        hits = limited = 0
        peak_force = peak_moment = peak_tick = peak_axial = 0.0
        peak_substep_axial = -np.inf
        peak_substep_delta = 0.
        first_violation = None
        same_tick_axial = peak_time = None
        status = "observation_end"
        for tick in range(1, ticks + 1):
            w = obs["wrench_world"] - zero
            if phase == "seek":
                advance = 0 if hits else 4.0 * speed_scale
            else:
                # V6 damping and stiffness, with the requested counterfactual caps.
                loaded = phase == "spiral" or w[2] >= 0.45 * target
                advance = np.clip((target - w[2]) / p.axial_damping, -0.4, speed_scale * (1.0 if loaded else 2.0))
                if phase == "spiral" and w[2] > 0.15 * target:
                    center = scan.next(dt)
                err = center - 1000 * (obs["target_m"][:2] - start)
                desired = (w[:2] + p.lateral_stiffness * err) / p.lateral_damping
                velocity += min(1, 40 * dt) * (desired - velocity)
                velocity /= max(1, np.linalg.norm(velocity))
            obs = env.step(np.r_[velocity, -advance] * dt)
            wrench = obs["wrench_world"]
            delta = wrench - zero
            limited += int(obs["limited"])
            peak_axial = max(peak_axial, float(delta[2]))
            peak_tick = max(peak_tick, float(np.linalg.norm(delta[:3])))
            peak_moment = max(peak_moment, float(np.linalg.norm(delta[3:])))
            peak_force = max(peak_force, env.metrics()["peak_force_N"])
            # Score the same tared axis at both rates. These substep samples
            # are not returned by observe() and never influence the action.
            k = int(np.argmax(env._loads[:, 2]))
            substep_delta = np.linalg.norm(env._loads[:, :3] - zero[:3], axis=1)
            peak_substep_delta = max(peak_substep_delta, float(substep_delta.max()))
            if first_violation is None and peak_substep_delta >= CEILING_N[phase]:
                j = int(np.argmax(substep_delta >= CEILING_N[phase]))
                first_violation = (tick - 1 + (j + 1) / len(env._loads)) * dt
            if env._loads[k, 2] - zero[2] > peak_substep_axial:
                peak_substep_axial = float(env._loads[k, 2] - zero[2])
                same_tick_axial = float(delta[2])
                peak_time = (tick - 1 + (k + 1) / len(env._loads)) * dt
            reason = _limit(wrench) or _limit(delta, phase)
            if reason:
                status = reason
                break
            if delta[2] >= DETECT_N:
                hits += 1
                if phase == "seek" and hits >= CONTACT_COUNT:
                    status = "contact_confirmed"
                    break
        score = env.metrics()
        return dict(
            phase=phase, hole_offset_x_mm=offset_mm, setpoint_N=target, detect_N=DETECT_N,
            profile="archived_v7", force_ceiling_N=CEILING_N[phase], automatic_unload=False,
            advance_speed_scale=speed_scale, peak_substep_delta_force_N=peak_substep_delta,
            phase_ceiling_reached_s=first_violation, below_phase_ceiling=first_violation is None,
            status=status, observation_s=observation_s, elapsed_s=tick * dt,
            contact_samples=hits, env_limited_ticks=limited,
            peak_substep_force_N=peak_force, peak_sample_force_N=peak_tick,
            substep_hz=CONTROL_HZ * len(env._loads), peak_substep_compression_N=peak_substep_axial,
            peak_substep_compression_s=peak_time, same_tick_compression_N=same_tick_axial,
            peak_sample_moment_Nm=peak_moment, peak_sample_compression_N=peak_axial,
            end_compression_N=float(delta[2]), end_depth_mm=score["depth_mm"],
            end_xy_error_mm=score["tip_error_mm"], end_bottom_contact=score["bottom_contact"],
            native_success=score["success"], scan_target_radius_mm=scan.radius,
        )


def experiment():
    return dict(
        synthetic=True, mujoco=mujoco.__version__, control_hz=CONTROL_HZ,
        fixture="fixed circular peg, 0.1 mm radial clearance, start 2 mm above mouth",
        wrench="world axes at simulated wrist, not the physical jaw",
        note="Independent trials. observation_end is inconclusive. Native scoring is independent.",
        trials=[trial(name, x, seconds) for name, seconds in
                (("seek", 7), ("feed", 13), ("spiral", 5)) for x in (0.0, 0.8)],
        # Matched offset tests, same controller and initial state. Change only
        # the positive feed speed and give it enough time to reach the rim.
        slower_offset_trials=[trial(name, 0.8, 13, speed_scale=.1) for name in ("seek", "feed")],
    )


if __name__ == "__main__":
    print(json.dumps(experiment(), indent=2, allow_nan=False))
