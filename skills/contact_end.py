"""Passive ends, diagnostic preload cancellation and explicit force relief."""
from enum import Enum

from src.control.primitives import MotionStop
from src.control.unload import UnloadStop, unload
from src.safety.table_guard import guard_wrench


class EndPolicy(Enum):
    POSITION = "position"       # Observe only, regardless of the endpoint's load class.
    PRELOAD = "preload"         # Remove the diagnostic offset after a successful touch.
    EXPLICIT = "explicit"       # A bounded stroke along the measured reaction.


def finish_contact(port, primitive, point, axis, policy, mode, limits, result, *, conservative=False):
    limits = limits.copy()
    for field in ("force_N", "moment_Nm"):
        for level in ("free", "residual"):
            key = f"{level}_{field}"
            limits[key] = min(limits[key], primitive.limits[field])

    def validate(state):
        if "contact_stop_N" in port.m:
            guard_wrench(port.m, state["wrench_world"], primitive.load, True, conservative=conservative)
        primitive._measure(state)
        if port.offset is not None and not state.get("holding"):
            raise MotionStop("lost grasp while unloading")

    def inside(tip):
        return port.region.contains(tip, contact=True)

    if policy is EndPolicy.EXPLICIT:
        trigger, mode = "explicit", mode or "combined"
    elif policy is EndPolicy.PRELOAD and not result.get("abort") and primitive.touch is not None:
        trigger, mode = "diagnostic_preload", "axial"
    else:
        trigger, mode = "none", None

    try:
        _, report = unload(point, primitive.load, axis, port.dt, inside=inside, mode=mode, limits=limits,
                           validate=validate, excess=primitive.excesses, trigger=trigger,
                           protection_axis=primitive.protection_axis, prior_abort=result.get("abort"))
    except UnloadStop as exc:
        exc.unload["contact_limits"] = primitive.limits.copy()
        raise
    report["contact_limits"] = primitive.limits.copy()
    if report["abort"]:
        result["abort"] = report["abort"]
    return report
