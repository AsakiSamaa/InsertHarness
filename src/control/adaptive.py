
"""Per-pick estimates and decision gates. Only camera and robot measurements enter here."""
import numpy as np
from src.vision.inhand import base_point, rotation
from src.control.primitives import MotionStop


def rotation_increment(vector_deg):
    x, y, z = np.deg2rad(vector_deg)
    S = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    theta = np.linalg.norm([x, y, z])
    return np.eye(3) + np.sinc(theta / np.pi) * S + 0.5 * np.sinc(theta / (2 * np.pi)) ** 2 * S @ S


class HeldPoint:
    """Convert hand feedback to an estimated tip and rotate commands about that point."""

    def __init__(self, controller):
        self.read = controller.observe
        self.send = controller.command
        self.offset = None
        self.command_offset = None
        controller.observe = self.observe
        controller.command = self.command

    def attach(self, offset):
        self.offset = offset.copy()
        s = self.read()
        self.command_offset = s.get("target_rotation", rotation(s["tcp_quat_wxyz"])) @ offset

    def corrected(self, s):
        if self.offset is None:
            return s
        # A pending rotation changes command_offset before the station validates
        # the previous sample. Use that sample's own orientation where available.
        target_offset = (
            s["target_rotation"] @ self.offset if "target_rotation" in s else self.command_offset
        )
        tip = base_point(s, self.offset) * 0.001
        return {
            **s,
            "tcp_pos_m": tip,
            # The wrench keeps its jaw origin. Bending at the tip needs this shift.
            "tip_lever_m": tip - s["tcp_pos_m"],
            "target_m": s["target_m"] + target_offset * 0.001,
        }

    def observe(self):
        return self.corrected(self.read())

    def command(self, dx, dr=(0.0, 0.0, 0.0), *, gap_mm=None):
        if self.offset is not None:
            rotated = rotation_increment(dr) @ self.command_offset
            dx = np.asarray(dx) + (self.command_offset - rotated)
            self.command_offset = rotated
        return self.corrected(self.send(dx, dr, gap_mm=gap_mm))


def free_gaps_ok(gap_s, pair_s, *, max_gap_s):
    """Bound one interval and the span of two consecutive intervals at rest."""
    if not 0 < max_gap_s <= 0.080:
        raise ValueError("free reference gap must be in (0, 0.080] seconds")
    if max_gap_s <= 0.060:
        return gap_s <= max_gap_s
    # The 20 Hz feed can alternate short and long intervals. Keep the original
    # 60 ms budget per interval over every pair. Allow for timestamp rounding.
    return gap_s <= max_gap_s + 1e-9 and pair_s <= 0.120 + 1e-9


def check_free(samples, previous, axis_limit=0.22, *, max_gap_s=0.060):
    """Reject motion, noisy signals, steps and unexpected load. Default gap is 60 ms."""
    if len(samples) < 10:
        raise MotionStop("insufficient free samples")
    ts = np.array([s["time_s"] for s in samples])
    xyz = np.array([s["tcp_pos_m"] for s in samples])
    values = np.array([s["wrench_world"] for s in samples])
    if (
        not np.isfinite(ts).all()
        or not np.isfinite(xyz).all()
        or not np.isfinite(values).all()
        or np.min(np.diff(ts)) <= 0
        or not free_gaps_ok(np.max(np.diff(ts)), np.max(ts[2:] - ts[:-2]), max_gap_s=max_gap_s)
        or np.ptp(ts) < 0.25
        or np.max(np.ptp(xyz, axis=0)) > 0.0001
        or any(s["limited"] for s in samples)
    ):
        raise MotionStop("no stable free-space window")
    if "tcp_quat_wxyz" in samples[0]:
        axes = np.stack([rotation(s["tcp_quat_wxyz"]) for s in samples])
        if not np.isfinite(axes).all() or np.max(abs(axes - axes[0])) > 0.001:
            raise MotionStop("orientation changed during free reference")
    mean = values.mean(axis=0)
    sigma = np.std(values, axis=0)
    if (
        max(sigma[:3]) > 0.065
        or max(sigma[3:]) > 0.008
        or np.max(np.linalg.norm(values[:, :3] - previous[:3], axis=1)) > 0.35
        or abs(mean[2] - previous[2]) > axis_limit
        or np.linalg.norm(mean[3:] - previous[3:]) > 0.04
    ):
        raise MotionStop("possible contact, slip or bias jump; refusing to re-zero")
    return mean, sigma
