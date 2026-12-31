"""Guard both the installed jaw reference and the virtual peg tip, in base mm."""
import numpy as np

from src.vision.bbox import Target
from src.control.primitives import MotionStop
from src.calibration.rig import array
from src.planning.workspace import TipRegion, tip_allowed, workspace_bounds


def region_for(hole, peg, tolerance):
    if not hole or not hole.get("radius_mm") or hole.get("center_mm") is None:
        return None
    if not peg or peg.get("support_z_mm") is None:
        return TipRegion(array(hole["center_mm"], (3,)).copy(), float(hole["radius_mm"]), None, tolerance)
    return TipRegion.measured(Target(hole["center_mm"], hole["radius_mm"]),
                              peg["support_z_mm"], tolerance)

def fallback_region(tip_mm, radius_mm, travel_mm, tolerance, *, max_depth_mm=25.0):
    tip = array(tip_mm, (3,))
    r = max(10.0, float(radius_mm) + 4.0)
    support_z = float(tip[2] - max(5.0, min(max_depth_mm, float(travel_mm))) - tolerance - 2.0)
    return TipRegion.measured(Target(tip, r), support_z, tolerance)

def guard_pose(m, hand, offset, region, *, contact=False, lifting=False):
    lo, hi = workspace_bounds(m)
    jaw = array(hand[:3, 3] * 1000, (3,))
    bounded = jaw[:lo.size]
    if not np.all((lo <= bounded) & (bounded <= hi)):
        raise MotionStop("jaw outside JAKA workspace")
    if "tool_anchors_mm" in m:
        anchors = jaw + m["tool_anchors_mm"] @ hand[:3, :3].T
        inside = np.all((lo <= anchors) & (anchors <= hi), axis=1)
        if not inside.all():
            index = np.argmin(inside)
            name = m["tool_anchor_names"][index]
            raise MotionStop(f"{name} outside JAKA workspace at {anchors[index].tolist()} mm")
    if offset is None:
        return
    point = array(jaw + hand[:3, :3] @ array(offset, (3,)), (3,))
    bounded = point[:lo.size]
    if (lifting and region is not None and m.get("workspace_reference") == "jaw_center"
            and np.all(lo[:2] <= point[:2]) and np.all(bounded <= hi)
            and (region.support_z is None or point[2] >= region.support_z + region.tolerance)):
        return
    if region is None and not contact:
        # The station floor is defined for the jaw and rigid anchors. An inserted
        # peg can already be lower when free-space control takes over at P0.
        lower = 2 if m.get("workspace_reference") == "jaw_center" else lo.size
        if np.all(lo[:lower] <= bounded[:lower]) and np.all(bounded <= hi):
            return
    elif tip_allowed(m, point, region, contact=contact):
        return
    raise MotionStop("tip outside workspace or measured aperture")


def guard_wrench(m, wrench, reference, contact, *, conservative=False):
    w = array(wrench, (6,))
    limit = m["contact_stop_N" if contact else "free_stop_N"]
    if conservative:
        # A bottom inspection or gripper operation never inherits the higher insertion stop.
        limit = min(limit, m["free_stop_N"])
    for value in (w, w - reference) if reference is not None else (w,):
        if (np.linalg.norm(value[:3]) >= limit
                or np.linalg.norm(value[3:]) >= m["moment_stop_Nm"]):
            raise MotionStop(f"wrench hard stop ({limit:g} N, {m['moment_stop_Nm']:g} Nm)")
