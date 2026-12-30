
"""Read-only Gemini / JAKA dataset adapter. No SDK or device initialisation."""
import numpy as np
from src.calibration.rig import array, transform


def base_wrench(wrench, base_T_reference, point_m=None):
    """Rotate environment-on-tool wrench and, only if known, shift its moment origin."""
    t = transform(base_T_reference)
    f, tau = array(wrench, (6,)).reshape(2, 3) @ t[:3, :3].T
    if point_m is not None:
        tau += np.cross(t[:3, 3] - array(point_m, (3,)), f)
    return np.r_[f, tau]
