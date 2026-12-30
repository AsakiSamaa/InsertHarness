"""Robot-base limits for the hand and geometry for a separately measured peg."""

from dataclasses import dataclass

import numpy as np

from src.control.primitives import MotionStop
from src.calibration.rig import array


def workspace_bounds(motion, key="workspace_mm"):
    """Use a planar box only for callers explicitly providing XY bounds."""
    axes = motion.get("workspace_axes", "xyz")
    if axes not in ("xy", "xyz"):
        raise ValueError("workspace_axes must be xy or xyz")
    return array(motion[key], (2, len(axes)))


@dataclass(frozen=True)
class TipRegion:
    """Measured aperture and support, expressed in base millimetres."""

    mouth: np.ndarray
    radius: float
    support_z: float | None
    tolerance: float

    @classmethod
    def measured(cls, hole, support_z, tolerance):
        if hole is None or support_z is None:
            raise MotionStop("missing mouth or support measurement for held peg")
        mouth = array(hole.center_mm, (3,)).copy()
        radius, table, margin = array([hole.radius_mm, support_z, tolerance], (3,))
        if radius <= 0 or margin <= 0 or table + margin >= mouth[2]:
            raise MotionStop("inconsistent measured aperture or support")
        return cls(mouth, float(radius), float(table), float(margin))

    def contains(self, tip, *, contact=False):
        tip = array(tip, (3,))
        if self.support_z is not None and tip[2] < self.support_z + self.tolerance:
            return False
        if tip[2] >= self.mouth[2] + self.tolerance:
            return True
        # Lateral free-space travel cannot descend along the side of the fixture.
        return bool(contact and np.linalg.norm(tip[:2] - self.mouth[:2]) <= self.radius)


def tip_allowed(motion, point, region, *, contact=False):
    """Legacy workspaces cover both points. Jaw-only Z needs measured geometry."""
    lower, upper = workspace_bounds(motion)
    tip = array(point, (3,))
    bounded = tip[:lower.size]
    if motion.get("workspace_reference", "jaw_and_tip") == "jaw_and_tip":
        return bool(np.all(lower <= bounded) and np.all(bounded <= upper))
    if motion["workspace_reference"] != "jaw_center" or not isinstance(region, TipRegion):
        return False
    return bool(
        np.all(lower[:2] <= tip[:2])
        and np.all(bounded <= upper)
        and region.contains(tip, contact=contact)
    )
