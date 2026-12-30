"""Passive quiet-stop detector for one insertion attempt.

It only recognises "advanced after entry, then stopped under steady axial load".
An axial jam, a step or debris can look the same, so a candidate is a request to
run verify_bottom. It never establishes seating or authorises release. No
actuator, force limit or travel limit is implemented here.
"""

from math import isfinite
from numbers import Real

from src.control.primitives import MAX_AXIAL_N, MAX_FEEDBACK_GAP_S, MIN_AXIAL_N, SLOW_PERIOD_S

STOP_FRACTION = 0.70  # Below this share of the setpoint the part still slides, friction included.
HELD_FRACTION = 0.85
MIN_ADVANCE_MM, MIN_DEPTH_MM = 0.50, 1.0
HOLD_S, HOLD_SAMPLES, CREEP_MM = 0.18, 6, 0.05


class BottomContact:
    def __init__(self, *, period_s=None):
        self._max_gap = 2.5 * SLOW_PERIOD_S if period_s == SLOW_PERIOD_S else MAX_FEEDBACK_GAP_S
        self._last_time = self._last_depth = self._setpoint = None
        self._samples = 0
        self._candidate = None
        self._restart("waiting_for_entry")

    def _restart(self, reason):
        self._start = None
        self._advance = self._slide_peak = 0.0
        return self._hold_off(reason)

    def _hold_off(self, reason):
        """Drop the stop window but keep the insertion progress already earned."""
        self._reason = reason
        self._stall = None
        self._hold = 0.0
        self._steady_samples = 0
        return False

    @property
    def pending(self):
        return self._candidate is None and self._stall is not None

    def update(self, *, time_s, depth_mm, entered, searching, axial_N, lateral_N, moment_Nm,
               setpoint_N, turning=False) -> bool:
        """Accept one timestamped sample. True is a one-time candidate pulse."""
        if self._candidate is not None:
            return False
        self._samples += 1
        values = (time_s, depth_mm, axial_N, lateral_N, moment_Nm, setpoint_N)
        if not all(isinstance(x, Real) and not isinstance(x, bool) and isfinite(x) for x in values):
            return self._restart("invalid_sample")
        now, depth, force, side, moment, target = map(float, values)
        last, prior, previous_target = self._last_time, self._last_depth, self._setpoint
        self._last_time, self._last_depth, self._setpoint = now, depth, target
        if last is not None and now <= last:
            return self._restart("discontinuous_time")
        if not entered or searching or depth <= 0:
            return self._restart("waiting_for_entry")
        if not MIN_AXIAL_N <= target <= MAX_AXIAL_N or (self._start is not None and previous_target != target):
            return self._restart("invalid_or_changed_setpoint")
        if self._start is None:
            self._start = depth
        elif depth - prior > 0.25:
            return self._restart("depth_discontinuity")
        elif depth < prior - 0.10:
            return self._restart("retraction")
        self._advance = max(self._advance, depth - self._start)
        # A late packet cannot show what happened between samples. Only the window restarts.
        if last is not None and now - last > self._max_gap + 1e-9:
            return self._hold_off("late_feedback")
        ratio = force / target
        if ratio < STOP_FRACTION:
            self._slide_peak = max(self._slide_peak, force)
            return self._hold_off("advancing")
        if self._advance < MIN_ADVANCE_MM or depth < MIN_DEPTH_MM:
            return self._hold_off("insufficient_advance")
        if turning:
            return self._hold_off("aligning")
        if side > max(0.30, 0.6 * force) or moment > 0.15:
            return self._hold_off("off_axis")
        if ratio > 1.6:
            return self._hold_off("overshoot")
        if self._stall is None or abs(depth - self._stall[1]) > CREEP_MM:
            self._stall = now, depth
            self._steady_samples = 0
        self._hold = now - self._stall[0]
        self._steady_samples += 1
        self._reason = "checking_stop"
        if self._hold < HOLD_S or self._steady_samples < HOLD_SAMPLES or ratio < HELD_FRACTION:
            return False
        self._candidate = depth
        self._reason = "bottom_candidate"
        return True

    def summary(self) -> dict:
        return {
            "candidate": self._candidate is not None,
            "candidate_depth_mm": self._candidate,
            "reason": self._reason,
            "samples": self._samples,
            "free_advance_mm": self._advance,
            "sliding_peak_N": self._slide_peak,
            "stable_s": self._hold,
            "stable_samples": self._steady_samples,
        }
