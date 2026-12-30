"""Why a static payload fit misses its limits, and what it may add to the rigid model.

Offline arithmetic only. Three separate questions are answered from the poses:
the reading step of the signal, whether the same arm pose reads the same twice,
and whether a direction-dependent force term predicts poses it has not seen.
"""
import numpy as np

from src.common.safety import SafetyError

RIGID, LINEAR = 'rigid', 'linear_force'
RIDGE = .3
# A more flexible model must predict unseen poses clearly better, not marginally.
MIN_IMPROVEMENT = .85


def _rms(rows):
    return float(np.sqrt(np.mean(np.sum(np.asarray(rows) ** 2, axis=1))))


def design(gravity):
    """Rows of the rigid model: mass, first moment, six biases."""
    gravity = np.asarray(gravity, dtype=float)
    matrix = np.zeros((len(gravity), 6, 10))
    matrix[:, :3, 0] = gravity
    x, y, z = gravity.T
    matrix[:, 3, 2], matrix[:, 3, 3] = z, -y
    matrix[:, 4, 1], matrix[:, 4, 3] = -z, x
    matrix[:, 5, 1], matrix[:, 5, 2] = y, -x
    matrix[:, range(6), range(4, 10)] = 1
    return matrix


def fit_rigid(gravity, wrench):
    matrix = design(gravity).reshape(-1, 10)
    scale = np.linalg.norm(matrix, axis=0)
    return np.linalg.lstsq(matrix / scale, np.reshape(wrench, -1), rcond=None)[0] / scale


def fit_force_gain(gravity, residual, ridge=RIDGE):
    """Force residual as offset + gain * gravity (gain in kg), gain shrunk to zero.

    Describes what one mass cannot: unequal axis gains, cross-talk and the
    direction-dependent part of a cable load. It corrects gravity only. The
    scale of contact forces is NOT calibrated by free-space poses.
    """
    gravity, residual = np.asarray(gravity, dtype=float), np.asarray(residual, dtype=float)
    size = np.linalg.norm(gravity[0])
    x = np.c_[np.ones(len(gravity)), gravity / size]
    if np.linalg.matrix_rank(x) < 4:
        raise SafetyError('linear force term needs gravity directions that are not in one plane')
    beta = np.linalg.solve(x.T @ x + ridge * np.diag([0, 1, 1, 1]), x.T @ residual)
    return beta[1:].T / size, beta[0]


def predict(gravity, wrench, model, ridge=RIDGE):
    parameters = fit_rigid(gravity, wrench)
    gain, offset = np.zeros((3, 3)), np.zeros(3)
    if model == LINEAR:
        left = wrench - design(gravity) @ parameters
        gain, offset = fit_force_gain(gravity, left[:, :3], ridge)

    def evaluate(other):
        out = design(other) @ parameters
        out[:, :3] += np.asarray(other) @ gain.T + offset
        return out
    return evaluate


def select_model(gravity, wrench, ridge=RIDGE):
    """Leave-one-pose-out on the training poses. The holdout is never an input."""
    gravity, wrench = np.asarray(gravity, dtype=float), np.asarray(wrench, dtype=float)
    report = {}
    for model in (RIGID, LINEAR):
        errors = []
        for i in range(len(gravity)):
            keep = np.arange(len(gravity)) != i
            errors.append(wrench[i] - predict(gravity[keep], wrench[keep], model, ridge)(gravity[i:i + 1])[0])
        errors = np.array(errors)
        report[model] = dict(force_rms_n=_rms(errors[:, :3]), moment_rms_nm=_rms(errors[:, 3:]),
                             force_max_n=float(np.linalg.norm(errors[:, :3], axis=1).max()),
                             moment_max_nm=float(np.linalg.norm(errors[:, 3:], axis=1).max()))
    better = report[LINEAR]['force_rms_n'] <= MIN_IMPROVEMENT * report[RIGID]['force_rms_n']
    return dict(selected=LINEAR if better and len(gravity) >= 12 else RIGID,
                method='leave_one_pose_out_on_training_poses', scores=report)


def reading_step(raw):
    """Per-channel reading step, or zero when values do not sit on a decimal grid."""
    steps = []
    for column in np.asarray(raw, dtype=float).T:
        found = 0.
        for step in (1., .1, .01, .001):
            if np.any(column) and np.allclose(column / step, np.round(column / step), atol=1e-6, rtol=0):
                found = step
                break
        steps.append(found)
    return steps


def rounding_floor(gravity, wrench, step, limits, trials=200):
    """Residual left by rounding alone if the rigid model were exactly true."""
    step = np.asarray(step, dtype=float)
    if not np.any(step):
        return None
    matrix = design(gravity)
    truth = fit_rigid(gravity, wrench)
    solver = np.linalg.pinv(matrix.reshape(-1, 10))
    rng, worst = np.random.default_rng(0), []
    grid = np.where(step > 0, step, 1.)
    for _ in range(trials):
        clean = matrix @ truth + rng.uniform(-.5, .5, 6) * step
        seen = np.where(step > 0, np.round(clean / grid) * grid, clean)
        left = seen - matrix @ (solver @ seen.reshape(-1))
        worst.append([np.linalg.norm(left[:, :3], axis=1).max(), np.linalg.norm(left[:, 3:], axis=1).max()])
    worst = np.array(worst)
    return dict(force_max_n=float(np.median(worst[:, 0])), moment_max_nm=float(np.median(worst[:, 1])),
                force_limit_reachable=bool(np.mean(worst[:, 0] <= limits[0]) >= .5),
                moment_limit_reachable=bool(np.mean(worst[:, 1] <= limits[1]) >= .5))


def beyond_rounding(residual, step):
    """Part of a residual that rounding cannot explain. A diagnostic, not acceptance."""
    residual = np.asarray(residual, dtype=float)
    return np.sign(residual) * np.maximum(abs(residual) - np.asarray(step) / 2, 0)


def repeat_pairs(poses, mass_kg, max_joint_deg=1.):
    """Same joint angles, separate stops: the change no pose-only model can remove.

    Each pose has time, q (rad), gravity (sensor axes) and wrench. The small
    rigid-body change caused by the joint difference is subtracted.
    """
    pairs = []
    for j, second in enumerate(poses):
        for i, first in enumerate(poses[:j]):
            if np.max(np.abs(np.degrees(second['q'] - first['q']))) > max_joint_deg:
                continue
            change = second['wrench'] - first['wrench']
            force = change[:3] - mass_kg * (second['gravity'] - first['gravity'])
            pairs.append(dict(first=first['name'], second=second['name'],
                              seconds=float(abs(second['time'] - first['time'])),
                              force_change_n=float(np.linalg.norm(force)),
                              moment_change_nm=float(np.linalg.norm(change[3:]))))
    return pairs
