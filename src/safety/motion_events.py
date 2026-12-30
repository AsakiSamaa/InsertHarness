"""Nonblocking requests to end a free-space leg through its normal hold.

No RPC, model, image processing, sleep or camera wait in the servo callback.
The station's independent fault, pose, force and deadline checks remain in force.
"""

from __future__ import annotations

import numpy as np

PAUSE_LEG = object()


class MotionWatch:
    def __init__(self, host, deadline):
        p = host.port
        initial = host.sync()
        self.initial_hold = initial["holding"]
        wrench = np.asarray(initial["wrench_world"], float)
        if wrench.shape != (6,) or not np.isfinite(wrench).all():
            raise ValueError("Missing initial wrench")
        self.deadline = deadline
        self.clock = p.now
        self.event = None
        self.samples = 0

    def _trip(self, cause):
        self.event = dict(cause=cause, sample=self.samples)
        return PAUSE_LEG

    def __call__(self, row):
        self.samples += 1
        now = self.clock()
        if now >= self.deadline:
            return self._trip("task_deadline")
        if row["holding"] != self.initial_hold:
            return self._trip("grasp_changed")
        # JakaController.read has already enforced the armed force and tracking limits.
        for key, size in (("wrench_world", 6), ("tcp_pos_m", 3), ("target_m", 3)):
            value = np.asarray(row.get(key), float)
            if value.shape != (size,) or not np.isfinite(value).all():
                return self._trip("invalid_feedback")
        return None
