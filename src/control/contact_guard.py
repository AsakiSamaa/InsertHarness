"""Check compensated contact wrench immediately before a robot motion command.

These are software stop-trigger thresholds, not guarantees about the peak force
reached before the robot physically stops. The caller must end its motion session
on SafetyError; this stateless check neither stores nor reuses an accepted sample.
"""
import math

import numpy as np

from src.common.safety import SafetyError


# Raised 2026-11-09 at the user's request (peg insertion needs more than the
# former 8 N / 0.5 Nm). JK-SE-VI-200 rated range is 200 N / 8 Nm, overload
# 300% F.S. (JAKA force-control manual V3.1.0); the manual recommends 80% of
# range as a safety value. The moment limit is the full rated 8 Nm as requested.
# Force raised again 50 -> 150 N at the user's request (2026-11-09); still
# below the manual's 80 % recommendation (160 N) for the 200 N range.
FORCE_STOP_N = 150.0
MOMENT_STOP_NM = 8.0
MAX_WRENCH_AGE_S = 0.2


def _reject(message, diagnostics):
    error = SafetyError(f"robot contact guard: {message}; stopping further commanded pressing")
    error.wrench_diagnostics = diagnostics
    raise error


def check_contact_wrench(wrench, stamp, now, max_age=MAX_WRENCH_AGE_S, *,
                         force_stop_n=FORCE_STOP_N, moment_stop_nm=MOMENT_STOP_NM):
    """Return diagnostics for a fresh six-axis SI wrench, or raise SafetyError.

    ``wrench`` is [Fx, Fy, Fz, Mx, My, Mz] after bias/gravity compensation,
    in N and Nm. ``stamp`` is the original measurement's monotonic timestamp,
    not the time a cached value was published. ``now`` uses the same clock.
    Call this for every prospective motion command, including the first one.
    """
    diagnostics = {
        "stage": "robot_contact_guard",
        "limits": {
            "force_norm_n": force_stop_n,
            "moment_norm_nm": moment_stop_nm,
            "sample_age_s": max_age,
        },
        "force_n": None,
        "moment_nm": None,
        "force_norm_n": None,
        "moment_norm_nm": None,
        "sample_time": None,
        "checked_at": None,
        "sample_age_s": None,
    }
    try:
        values = np.asarray(wrench, dtype=float)
    except (TypeError, ValueError, OverflowError):
        _reject("compensated wrench must contain six finite numbers in N/Nm", diagnostics)
    if values.shape != (6,) or not np.isfinite(values).all():
        _reject("compensated wrench must contain six finite numbers in N/Nm", diagnostics)
    force = values[:3].tolist()
    moment = values[3:].tolist()
    # hypot avoids unnecessary overflow for large but finite components.
    force_norm = math.hypot(*force)
    moment_norm = math.hypot(*moment)
    diagnostics.update(force_n=force, moment_nm=moment,
                       force_norm_n=force_norm, moment_norm_nm=moment_norm)

    try:
        if isinstance(stamp, (bool, np.bool_)) or isinstance(now, (bool, np.bool_)):
            raise ValueError("boolean timestamp")
        stamp = float(stamp)
        now = float(now)
    except (TypeError, ValueError, OverflowError):
        _reject("wrench timestamps must be finite monotonic seconds", diagnostics)
    if not math.isfinite(stamp) or not math.isfinite(now):
        _reject("wrench timestamps must be finite monotonic seconds", diagnostics)
    age = now - stamp
    diagnostics.update(sample_time=stamp, checked_at=now,
                       sample_age_s=age if math.isfinite(age) else None)
    if not math.isfinite(age) or not 0 <= age <= max_age:
        _reject(f"stale/invalid compensated wrench: age={age:.6f}s, "
                f"limit={max_age:.3f}s", diagnostics)

    exceeded = []
    if force_norm > force_stop_n:
        exceeded.append("force_norm_n")
    if moment_norm > moment_stop_nm:
        exceeded.append("moment_norm_nm")
    diagnostics["exceeded"] = exceeded
    if exceeded:
        ftext = ", ".join(f"{v:+.4f}" for v in force)
        mtext = ", ".join(f"{v:+.4f}" for v in moment)
        _reject(f"contact stop threshold exceeded ({', '.join(exceeded)}): "
                f"F=[{ftext}] N, |F|={force_norm:.4f} N (limit={force_stop_n:g} N); "
                f"M=[{mtext}] Nm, |M|={moment_norm:.4f} Nm "
                f"(limit={moment_stop_nm:g} Nm)", diagnostics)
    return diagnostics
