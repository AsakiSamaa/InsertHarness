"""Single-arm call forwarding for the optional legacy worker."""
from __future__ import annotations

from typing import Any, Callable

from harness.core import robot_results as _perception  # noqa: F401  (loaded before the sandbox closes)
from harness.core.robot_proxy import NotExecuted, RobotError  # noqa: F401  (the names cells catch)
from harness.core import results as _results  # noqa: F401


class Robot:
    def __init__(self, call: Callable[[str, tuple, dict], Any]):
        self._call = call

    # -- motion (uses the step budget) -----------------------------------------------------------
    def goto(self, xyz=None, *, by=None, pitch=None, yaw=None, roll=None, grip=None, speed=None, dry_run=False):
        return self._call("goto", (xyz,), dict(by=by, pitch=pitch, yaw=yaw, roll=roll, grip=grip,
                                               speed=speed, dry_run=dry_run))

    def arc(self, center, angle, *, axis=(0, 0, 1), grip=None, speed=None, dry_run=False):
        return self._call("arc", (center, angle), dict(axis=axis, grip=grip, speed=speed, dry_run=dry_run))

    def gripper(self, opening):
        return self._call("gripper", (opening,), {})

    def home(self):
        return self._call("home", (), {})

    def wait(self, n):
        return self._call("wait", (n,), {})

    # -- perception (free: no steps) -------------------------------------------------------------


    def to_world(self, cam, xy, *, z=None, pair=None):
        return self._call("to_world", (cam, xy), dict(z=z, pair=pair))

    def to_pixel(self, xyz, cam):
        return self._call("to_pixel", (xyz, cam), {})

    # -- reading ---------------------------------------------------------------------------------
    @property
    def task(self):
        return self._call("task", (), {})

    def state(self):
        return self._call("state", (), {})

    def image(self, cam):
        return self._call("image", (cam,), {})

    def depth(self, cam):
        return self._call("depth", (cam,), {})

    def look(self, cams="all", *, grid=False, marks=None, masks=None, crop=None, zoom=None, tile=False,
             note=None):
        return self._call("look", (cams,), dict(grid=grid, marks=marks, masks=masks, crop=crop, zoom=zoom,
                                                tile=tile, note=note))

    def camera(self, cam):
        return self._call("camera", (cam,), {})

    @property
    def things(self):
        return self._call("things", (), {})

    def __repr__(self) -> str:
        return ("robot: goto, arc, gripper, home, wait | find, measure, to_world, to_pixel | "
                "task, state, image, depth, look, camera, things")
