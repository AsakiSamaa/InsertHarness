
"""Commissioned station boundary. The process owning safety and servo timing stays local."""
from __future__ import annotations
from src.planning.joint_motion import joint_first
from src.control.primitives import MAX_AXIAL_N, MIN_AXIAL_N, SLOW_PERIOD_S, search_limits

SERVO_PERIODS = (0.008, 0.016, 0.024)

CONTACT_PERIODS = (*SERVO_PERIODS, SLOW_PERIOD_S)
MAX_INSERTION_STOP_N = 80.0


def insertion_issues(m):
    """Report which requirements prevent contact control, independently of pickup."""
    issues = []
    if m.get("joint_only_limits"):
        issues.append("joint travel limits do not authorize contact control")
    if joint_first(m) and m.get("period_s") not in CONTACT_PERIODS:
        issues.append("missing or invalid commissioned contact servo period_s")
    if m.get("contact_sign_verified") is not True:
        issues.append("motion.contact_sign_verified not confirmed")
    down, stop, drop = m.get("max_down_N"), m.get("force_stop_N"), m.get("entry_drop_mm")
    insertion = m.get("motion_profile") == "insertion"
    if not (
        type(down) in (int, float)
        and type(stop) in (int, float)
        and MIN_AXIAL_N <= down <= MAX_AXIAL_N
        and down < stop <= (MAX_INSERTION_STOP_N if insertion else 10.)
    ):
        issues.append("missing or invalid max_down_N relative to force_stop_N")
    if insertion:
        # The actual guards use the mode-specific limits. The larger contact
        # allowance must never reach free travel, including the free-space tare.
        for key, cap in (("free_stop_N", 10.), ("contact_stop_N", MAX_INSERTION_STOP_N)):
            value = m.get(key)
            if (type(value) not in (int, float) or type(stop) not in (int, float)
                    or not 0 < value <= min(stop, cap)):
                issues.append(f"missing or invalid {key}")
    if type(drop) not in (int, float) or not 0.04 <= drop <= 0.5:
        issues.append("missing or invalid entry_drop_mm")
    try:
        search_limits(m)
    except ValueError as exc:
        issues.append(str(exc))
    return issues
