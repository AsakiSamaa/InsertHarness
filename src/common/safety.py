"""Finite-value, timestamp and joint-bound validation."""
import math
import numpy as np

class SafetyError(RuntimeError):
    pass


def vector(value, name):
    result = np.asarray(value, dtype=float)
    if result.shape != (6,) or not np.isfinite(result).all():
        raise SafetyError(f"{name}: expected six finite joint values")
    return result


def fresh(sample_time, now, timeout):
    age = now - sample_time
    if not math.isfinite(age) or not 0 <= age <= timeout:
        raise SafetyError(f"stale/invalid input: age={age:.3f}s, limit={timeout:.3f}s")


def joint_delta(raw, reference):
    """Continuous local encoder difference across the single-turn wrap."""
    return (vector(raw, 'GELLO') - vector(reference, 'GELLO reference') + np.pi) % (2 * np.pi) - np.pi


def check_joint_bound(values, limit, reason):
    """Keep the offending axis/value in the error even if no command was sent."""
    axis = int(np.argmax(np.abs(values)))
    value = float(values[axis])
    if abs(value) > limit:
        raise SafetyError(f'{reason}: J{axis + 1}={math.degrees(value):+.3f} deg, '
                          f'limit=+/-{math.degrees(limit):.3f} deg ({limit:g} rad)')

