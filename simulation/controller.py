"""MuJoCo executor of InsertHarness Cartesian waypoints and contact increments."""
from contextlib import contextmanager
from pathlib import Path
import json

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from harness.core.results import Move
from src.calibration.calibration import apply_motion_profile
from src.planning.tcp_path import active_pose, interpolation
from src.control.primitives import MotionStop
from src.safety.table_guard import guard_wrench

from .port import PICK_ENGINES

CONFIG = Path(__file__).resolve().parents[1] / "config"


class Controller:
    def __init__(self, port):
        self.device = port
        self.dt = port.period_s
        profile = json.loads((CONFIG / "jaka.peg.local.json").read_text())
        self.cfg = yaml.safe_load((CONFIG / profile["station"]).read_text())
        self.m = self.cfg["motion"]
        apply_motion_profile(self.m, profile, motion_profile="insertion")
        self.m["flange_T_hand"] = profile["flange_T_hand"]
        self.m["status_10004"] = False
        self.offset = np.zeros(3) if port.engine == "jaka" else None
        self.holding = port.engine not in PICK_ENGINES
        self.reference = self.tare_info = self.region = self.fault = None
        self.stopped = False
        self.contact = False
        self.bottom = False
        self.fit = {}
        self.step = 0
        self.turn = 0
        self.samples = []

    def set_offset(self, offset):
        new = np.asarray(offset, dtype=float).copy() if offset is not None else None
        if not np.array_equal(self.offset, new):
            self.offset = new
            self.reference = self.tare_info = self.region = None

    @property
    def pose(self):
        return self.device.tcp()

    def tcp(self):
        return active_pose(self.pose, self.offset)

    def read(self):
        return dict(self.device.read(), holding=self.holding)

    def require_motion(self):
        if self.stopped or self.fault:
            raise MotionStop(self.over_reason())

    def over_reason(self):
        return self.fault or "simulation stopped"

    def _guard(self, row):
        """Latch a hard stop before the contact primitive evaluates its local limits."""
        try:
            if row["limited"]:
                raise MotionStop("simulation tracking limit")
            guard_wrench(self.m, row["wrench_world"], self.reference, self.contact, conservative=self.bottom)
        except (ValueError, MotionStop) as exc:
            self.fault = str(exc)
            raise MotionStop(self.fault) from exc

    @contextmanager
    def action(self, *, contact=False, bottom=False, **kwargs):
        self.require_motion()
        previous = self.contact, self.bottom
        self.contact, self.bottom = contact, bottom
        try:
            self._guard(self.device.read())
            yield
        finally:
            self.contact, self.bottom = previous

    def increment(self, dx, dr=(0., 0., 0.), *, gap_mm=None):
        self.require_motion()
        row = self.device.increment(dx, dr, gap_mm=gap_mm)
        self.step += 1
        self.samples.append([self.turn, row["time_s"], *row["tcp_pos_m"], *row["tcp_quat_wxyz"], *row["wrench_world"]])
        self._guard(row)
        return dict(row, holding=self.holding)

    def follow(self, goals, *, action="move_path"):
        self.require_motion()
        before = self.step
        goal = self.tcp()
        plan = []
        for next_goal in goals:
            plan.append(interpolation(self, goal, next_goal, action=action))
            goal = next_goal
        if not plan:
            raise ValueError("expected at least one Cartesian goal")
        # Check both force signals before a free-space command invalidates the tare.
        self._guard(self.device.read())
        self.reference = self.tare_info = None
        for count, pose_at in plan:
            for i in range(1, count + 1):
                jaw = pose_at(i / count)
                obs = self.read()
                delta = (jaw[:3, 3] - obs["target_m"]) * 1000.
                turn = Rotation.from_matrix(jaw[:3, :3] @ obs["target_rotation"].T)
                # P0 is measured, but MuJoCo's incremental servo starts from the
                # previous command. Subdivide any residual at a plan boundary.
                degrees = turn.as_rotvec(degrees=True)
                ticks = max(1, int(np.ceil(max(
                    np.linalg.norm(delta) / (self.m["speed_mm_s"] * self.dt),
                    np.linalg.norm(degrees) / (self.m["rotation_speed_deg_s"] * self.dt)
                ) - 1e-9)))
                for _ in range(ticks):
                    self.increment(delta / ticks, degrees / ticks)
        return Move.from_poses(goal, self.tcp(), steps=self.step - before)

    def grip(self, opening):
        self.require_motion()
        if self.device.engine not in PICK_ENGINES:
            raise ValueError("The simulation fixture fixes the grasp")
        self._guard(self.device.read())
        gap = {"close": 6.0, "open": 28.0}[opening]
        start = float(np.clip(self.device.jaw_gap_mm(), 6.0, 28.0))
        # Ease into and out of the existing half-second move. Each command
        # still runs through the normal protected simulation step.
        ticks = max(1, round(.5 / self.dt))
        for i in range(1, ticks + 1):
            t = i / ticks
            alpha = t * t * (3.0 - 2.0 * t)
            self.increment(np.zeros(3), gap_mm=(1 - alpha) * start + alpha * gap)
        actual = self.device.jaw_gap_mm()
        obstructed = opening == "close" and round(actual, 1) > gap
        self.holding = obstructed
        self.set_offset(None)
        self.reference = self.tare_info = None
        # The slide encoders can show resistance to closing, but cannot by
        # themselves distinguish a lifted part from contact with the fixture.
        return dict(holding=obstructed, closure_obstructed=obstructed, lift_confirmed=None,
                    gap_mm=actual, requested_gap_mm=gap, gap_error_mm=actual - gap, source="jaw_position")
