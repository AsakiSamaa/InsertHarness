"""SO(3) error for the trajectory IK solver."""
import math
import numpy as np
from scipy.spatial.transform import Rotation

MIN_SINGULAR_VALUE = .05              # TCP Jacobian (m, rad); .21 at the saved reference


def rotation_vector(rotation):
    """Rotation vector including half-turns between manual wrist poses."""
    skew = np.array([rotation[2, 1] - rotation[1, 2], rotation[0, 2] - rotation[2, 0],
                     rotation[1, 0] - rotation[0, 1]]) / 2
    sine = float(np.linalg.norm(skew))
    if sine < 1e-12:
        # At a half-turn the skew part also vanishes. A free J6 can reach
        # this case between entry and seating or before script takeover.
        if np.trace(rotation) < 0.:
            return Rotation.from_matrix(rotation).as_rotvec()
        return skew
    return skew * (math.atan2(sine, (np.trace(rotation) - 1) / 2) / sine)
