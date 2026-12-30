"""Relative lift evidence. No part mass, force threshold or actuator decisions."""

import numpy as np


class LiftSignal:
    """Collect the same time-aligned wrench at four phases. Reduce only at standstill."""

    def __init__(self, channel="wrench_world"):
        if channel not in ("wrench_world", "contact_delta_home_native"):
            raise ValueError("unknown lift sensor channel")
        self.channel = channel
        self.samples = {k: [] for k in ("open", "closed", "rising", "settled")}

    def record(self, phase, state):
        self.samples[phase].append(
            (state["time_s"], state["tcp_pos_m"][2] * 1000, state[self.channel].copy())
        )

    def summary(self):
        """Keep controller channels distinct from calibrated Cartesian forces."""
        if any(not rows for rows in self.samples.values()):
            return {"available": False, "reason": "incomplete lift trace"}
        rows = [sample for data in self.samples.values() for sample in data]
        t, z, w = (np.asarray(col) for col in zip(*rows))
        if (
            w.shape != (len(t), 6)
            or not np.all(np.diff(t) > 0)
            or not all(np.isfinite(a).all() for a in (t, z, w))
        ):
            return {"available": False, "reason": "invalid lift samples"}
        medians, scatter, stamps, heights = {}, {}, {}, {}
        for key in ("open", "closed", "settled"):
            # Use the settled half of each hold. The moving samples are kept separate.
            window = self.samples[key]
            window = window[len(window) // 2 :]
            if len(window) < 3:
                return {"available": False, "reason": "insufficient stationary samples"}
            series = np.stack([data[2] for data in window])
            heights[key] = float(np.median([data[1] for data in window]))
            medians[key] = np.median(series, axis=0)
            scatter[key] = np.median(abs(series - medians[key]), axis=0)
            stamps[key] = [float(window[0][0]), float(window[-1][0])]
        moving = self.samples["rising"]
        change = np.stack([r[2] for r in moving]) - medians["closed"]
        peak = int(np.argmax(np.linalg.norm(change[:, :3], axis=1)))
        delta = medians["settled"] - medians["closed"]
        native = self.channel == "contact_delta_home_native"
        return {
            "available": True,
            "channel": self.channel,
            "frame": "controller_native" if native else "base_axes_at_jaw_center",
            "units": "controller_native" if native else "N,N,N,Nm,Nm,Nm",
            "stationary_windows_s": stamps,
            "noise_mad": {k: v.tolist() for k, v in scatter.items()},
            "closing_delta": (medians["closed"] - medians["open"]).tolist(),
            "settled_minus_closed": delta.tolist(),
            "settled_minus_open": (medians["settled"] - medians["open"]).tolist(),
            "rising_peak_delta": change[peak].tolist(),
            "peak_after_rise_s": float(moving[peak][0] - moving[0][0]),
            "hand_rise_mm": heights["settled"] - heights["closed"],
        }
