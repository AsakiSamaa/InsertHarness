"""Numerical bore for contact control tests: compliance, friction, walls, noise, sensor lag, late packets."""
import json
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from skills.tcp import Contact

DOWN = np.array([0.0, 0.0, -1.0])
_rows = Path(__file__).with_name("data") / "shadow/wrench.jsonl"
_t = np.array([json.loads(line)["time_s"] for line in _rows.read_text().splitlines()])
GAPS_S = np.diff(_t)[np.diff(_t) > 0]  # Recorded station packet intervals.


class Bore:
    """A straight peg over a hole. Depth and x are commanded, the reaction is computed.

    grip_N is wall friction of a wedged peg after it stops, in both directions.
    """

    def __init__(self, *, floor=12.0, k=30.0, friction=0.0, side=0.0, phantom=0.0, wedge=None, noise=0.02, dt=0.008,
                 late=False, lag_s=0.03, step_mm=None, seed=0, start=-0.5):
        self.r = np.random.default_rng(seed)
        self.floor, self.k, self.friction, self.side, self.phantom = floor, k, friction, side, phantom
        self.wedge, self.noise, self.dt, self.late, self.lag, self.step_mm = wedge, noise, dt, late, lag_s, step_mm
        self.z, self.x, self.y, self.t, self.drag = start, 0.0, 0.0, 0.0, 0.0
        self.tilt = np.eye(3)
        self.stuck = None
        self.w = np.zeros(6)
        self.fault = None
        self.offset = np.zeros(3)
        self.reference = np.zeros(6)
        self.region = SimpleNamespace(mouth=np.zeros(3), contains=lambda tip, contact=False: abs(tip[0]) < 6)
        self.m = dict(motion_profile="insertion", entry_drop_mm=0.25, contact_limits=None, force_ceiling_N=None, status_10004=False)

    def _load(self):
        f = np.zeros(3)
        floor = self.floor
        if self.step_mm is not None and max(abs(self.x), abs(self.y)) < 0.05 and self.stuck is None:
            floor = self.step_mm  # A ledge that a small sideways shift clears.
        if self.z > 0:
            f[2] += max(0.0, self.z - floor) * self.k + self.drag
            wall = self.side - 10.0 * self.x if self.side else 0.0
            f[0] += max(0.0, wall)
        if self.wedge is not None and self.z > self.wedge:
            self.stuck = self.wedge if self.stuck is None else self.stuck
        if self.stuck is not None:
            f[2] = np.clip((self.z - self.stuck) * self.k, -9, 9)
        f[0] += self.phantom
        return f

    def read(self):
        load = self.w + np.r_[self.r.normal(0, self.noise, 3), self.r.normal(0, self.noise * 0.03, 3)]
        tip = min(self.z, self.floor + 0.001) if self.stuck is None else self.stuck
        return dict(time_s=self.t, wrench_world=load, tcp_pos_m=np.array([self.x, self.y, -tip]) / 1000,
                    target_m=np.array([self.x, self.y, -self.z]) / 1000, tcp_quat_wxyz=np.array([1.0, 0, 0, 0]),
                    target_rotation=np.eye(3), limited=False, holding=True)

    def increment(self, dx, dr=(0, 0, 0), *, gap_mm=None):
        d = float(np.asarray(dx) @ DOWN)
        self.z += d
        self.x += float(dx[0])
        self.y += float(dx[1])
        self.drag = float(np.clip(self.drag + d * self.friction / 0.05, -self.friction, self.friction))
        gap = self.dt
        if self.late:  # Same rate, with the recorded relative jitter and an occasional long gap.
            gap = self.dt * float(self.r.choice(GAPS_S)) / 0.05
            gap = 0.05 if self.r.random() < 0.004 else gap
        self.t += gap
        blend = 1.0 if self.lag <= 0 else 1 - np.exp(-gap / self.lag)
        self.w[:3] += blend * (self._load() - self.w[:3])
        return self.read()

    @contextmanager
    def action(self, **kwargs):
        try:
            yield
        except BaseException as exc:
            self.fault = str(exc)  # The station ends the session here.
            raise


class BoreHost(Contact):
    def __init__(self, port):
        self.port, self.geometry, self.holding = port, {}, True

    def sync(self):
        return self.port.read()
