
"""One reproducible insertion block. Lengths in the plan are mm, FK poses are SI."""
import numpy as np
from src.common.safety import SafetyError, vector
from src.planning.rotation import MIN_SINGULAR_VALUE, rotation_vector


def solve_ik(chain, mount, q, goal, check_limits):
    """Local pose IK. Caller also limits the change per dispatch."""
    for _ in range(5):
        actual = chain.sensor_pose(q, mount)
        error = np.r_[goal[:3, 3] - actual[:3, 3], rotation_vector(goal[:3, :3] @ actual[:3, :3].T)]
        jac = chain.sensor_jacobian(q, mount)
        if np.linalg.svd(jac, compute_uv=False)[-1] < MIN_SINGULAR_VALUE:
            raise SafetyError('peg insertion: near singularity')
        if np.max(np.abs(error)) < 1e-8:
            return q
        q = vector(q + np.linalg.solve(jac, error), 'peg IK')
        check_limits(q)
    raise SafetyError('peg insertion: IK failed to converge')
