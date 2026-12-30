"""Common single-arm dispatcher, state and RGB-D queries. The device host implements motion."""
from __future__ import annotations

import math
from typing import Any, Callable

import numpy as np

from harness.errors import Refused
from harness.kernel.host import CallFailed, Stop
from harness.core import robot_results as RR
from tools.vision import overlay
from tools.vision.rgbd import DepthView, spot
from harness.core import results as R
from harness.core.pose import shown_angles, shown_near, turn_deg


ARM_CALLS = ("goto", "arc", "gripper", "home", "wait", "find", "measure", "to_world", "to_pixel", "task", "state",
             "image", "depth", "look", "camera", "things")
GRIP_WORDS = {"open": 1.0, "close": 0.0, "closed": 0.0}


def camera_checker(cams, aliases=None) -> Callable[[Any], str]:
    """``check_cam(cam)``: the camera's own name (an alias allowed), or :class:`Refused`."""
    cams, aliases = tuple(cams), dict(aliases or {})

    def check_cam(cam) -> str:
        name = aliases.get(cam, cam) if isinstance(cam, str) else cam
        if name not in cams:
            raise Refused(f"camera must be one of {', '.join(cams)}, not {cam!r}")
        return name

    return check_cam



class ArmHost:
    public: tuple[str, ...] = ARM_CALLS
    cams: tuple[str, ...] = ()
    aliases: dict[str, str] = {}

    def __init__(self, session, opened: dict, *, scene=None, log=None, attach=None):
        self.session = session
        self.log = log or (lambda event: None)
        self.attach = attach or (lambda kind, image, caption: None)
        self.check_cam = camera_checker(self.cams, self.aliases)
        self.facts = dict(opened.get("facts") or {})
        self.proprio = opened["start"]
        self.start_tcp = np.asarray(self.proprio["tcp"], float)
        self.scene = scene
        if scene is not None:
            scene.bind(self.views, hand=self._tcp)

    def dispatch(self, name: str, args: tuple, kwargs: dict) -> Any:
        if self.session.over:
            raise Stop(self.session.over_reason())
        if name not in self.public:
            raise CallFailed("RobotError", f"robot has no '{name}'")
        method = getattr(self, "_" + name)
        try:
            out = method(*args, **kwargs)
        except RR.NotFound as exc:
            raise CallFailed("NotFound", str(exc)) from None
        except Refused as exc:
            raise CallFailed("ValueError", str(exc)) from None
        except TypeError as exc:
            if "argument" in str(exc):
                raise CallFailed("TypeError", f"robot.{name}: {exc}") from None
            raise
        if self.session.over:
            raise Stop(self.session.over_reason())
        return out

    def _left(self) -> int | None:
        step, limit = self.session.step, self.session.step_limit
        return None if step is None or limit is None else max(0, int(limit) - int(step))

    def _tcp(self) -> np.ndarray:
        return np.asarray(self.proprio["tcp"], float)

    def _width(self) -> float:
        return float(self.proprio["width"])

    def pictures(self) -> dict[str, np.ndarray]:
        return {cam: v.image for cam, v in self.views().items()}

    def _need_scene(self):
        if self.scene is None:
            raise Refused("find and measure are not available in this run (no SAM3 service); to_world and the "
                          "pictures work")
        return self.scene

    def _find(self, cam, text=None, *, at=None, points=None, labels=None, box=None):
        return self._need_scene().find(self.check_cam(cam), text, at=at, points=points, labels=labels, box=box)

    def _measure(self, target, *, cams="auto"):
        return self._need_scene().measure(target, cams=cams)

    def _to_world(self, cam, xy, *, z=None, pair=None):
        return spot(self.views(), self.check_cam(cam), xy, z=z, pair=pair, check_cam=self.check_cam)

    def _to_pixel(self, xyz, cam):
        px = self.views()[self.check_cam(cam)].camera.pixel(point_of(xyz))
        return None if px is None else (round(px[0], 1), round(px[1], 1))

    def _things(self):
        return RR.ThingList(self.scene.things() if self.scene is not None else [])

    def _image(self, cam):
        return self.views()[self.check_cam(cam)].image.copy()

    def _depth(self, cam):
        return self.views()[self.check_cam(cam)].depth.copy()

    def _camera(self, cam):
        return self.views()[self.check_cam(cam)].camera.info()

    def _look(self, cams="all", *, grid=False, marks=None, masks=None, crop=None, zoom=None, tile=False, note=None):
        names = list(self.cams) if cams in ("all", None) else [cams] if isinstance(cams, str) else list(cams)
        names = [self.check_cam(c) for c in names]
        if not names:
            raise Refused("look: name at least one camera")
        if crop is not None and len(names) > 1:
            raise Refused("look: crop applies to one camera at a time")
        views = self.views()
        rendered, notes = [], []
        for cam in names:
            view = views.get(cam)
            if view is None:
                notes.append(f"no {cam} picture")
                continue
            camera = view.camera
            img, more = overlay.render(view.image, cam=cam, grid=bool(grid), marks=marks,
                                       outlines=self._outlines(masks, cam), crop=crop, zoom=zoom,
                                       project=lambda p, c=camera: c.pixel(point_of(p)))
            rendered.append((cam, img))
            notes += more
        if not rendered:
            raise Refused("look: none of those pictures is available")
        extras = [w for w, on in (("grid", grid), ("marks", marks), ("outlines", masks), ("crop", crop)) if on]
        what = ", ".join(c for c, _ in rendered) + (f" ({', '.join(extras)})" if extras else "")
        caption = f"look: {what}" + (f" — {note}" if note else "")
        if tile and len(rendered) > 1:
            self.attach("look", overlay.side_by_side([im for _, im in rendered]), caption + " (side by side)")
        else:
            for cam, img in rendered:
                self.attach("look", img, f"look: {cam}" + (f" ({', '.join(extras)})" if extras else "")
                            + (f" — {note}" if note else ""))
        return RR.Picture(cams=[c for c, _ in rendered],
                          what=what + (", side by side" if tile and len(rendered) > 1 else ""), notes=notes)

    def _outlines(self, masks, cam: str) -> list[tuple[np.ndarray, str]]:
        if masks is None:
            return []
        items = RR.mask_items(masks)
        out = []
        for item in items:
            if isinstance(item, RR.Mask):
                if item.cam == cam:
                    out.append((item.pixels, f"#{item.id} {item.label}"))
            elif isinstance(item, RR.Thing):
                m = item.masks.get(cam)
                if m is not None:
                    out.append((m.pixels, f"T{item.id} {item.label}"))
            else:
                raise Refused("look(masks=...): give Masks (from find), Things (from measure) or a Thing's .masks")
        return out

    # -- reading -----------------------------------------------------------------------------------
    def _task(self):
        return R.TaskInfo(instruction=str(self.facts.get("instruction") or ""), step=self.session.step,
                          step_limit=self.session.step_limit,
                          start_at=tuple(round(float(v), 3) for v in self.start_tcp[:3, 3]),
                          start_angles=shown_angles(self.start_tcp[:3, :3]), task_name=self.facts.get("task"))

    def home_pose(self) -> np.ndarray:
        """The tool pose ``home`` returns to: the start pose (a subclass may move it with its base)."""
        return self.start_tcp

    def home_offset(self) -> tuple[float, float]:
        """(mm, degrees) of the hand from the home pose."""
        goal = self.home_pose()
        tcp = self._tcp()
        return (round(1000.0 * float(np.linalg.norm(tcp[:3, 3] - goal[:3, 3])), 1),
                round(turn_deg(tcp[:3, :3], goal[:3, :3]), 1))

    def status_extra(self) -> dict:
        """More fields of :class:`~harness.core.results.Status` (the base, if any)."""
        return {}

    def _state(self):
        tcp = self._tcp()
        width = self._width()
        home_mm, home_deg = self.home_offset()
        return R.Status(step=self.session.step, step_limit=self.session.step_limit,
                        at=tuple(round(float(v), 4) for v in tcp[:3, 3]), angles=shown_near(tcp[:3, :3], self.asked),
                        gripper=round(min(1.0, max(0.0, width / self.finger_stroke_m)), 2), width_m=round(width, 4),
                        goal=self.grip_goal, holding=self.holding, home_mm=home_mm, home_deg=home_deg,
                        grasp_m=None if self.grasp_width is None else round(self.grasp_width, 4),
                        **self.status_extra())



def point_of(value) -> np.ndarray:
    """A point (episode frame) from a tuple, an array, a Spot, a Thing (its centre) or a Move / Status (the hand)."""
    if isinstance(value, RR.Thing):
        value = value.center
    elif isinstance(value, RR.Spot):
        if value.xyz is None:
            raise RR.NotFound(f"the Spot has no world point: {value.warning}")
        value = value.xyz
    elif isinstance(value, (R.Move, R.Status)):
        value = value.at
    try:
        p = np.asarray(value, float).reshape(-1)
    except (TypeError, ValueError):
        raise Refused("a point is three numbers (x, y, z) in metres") from None
    if p.size != 3 or not np.all(np.isfinite(p)):
        raise Refused("a point is three numbers (x, y, z) in metres")
    return p


def vector_of(value, name: str) -> np.ndarray:
    try:
        v = np.asarray(value, float).reshape(-1)
    except (TypeError, ValueError):
        raise Refused(f"{name} is three numbers (dx, dy, dz) in metres") from None
    if v.size != 3 or not np.all(np.isfinite(v)):
        raise Refused(f"{name} is three numbers (dx, dy, dz) in metres")
    return v


def axis_of(value) -> np.ndarray:
    if isinstance(value, str):
        named = {"x": (1.0, 0.0, 0.0), "y": (0.0, 1.0, 0.0), "z": (0.0, 0.0, 1.0)}
        if value.lower().lstrip("+-") not in named:
            raise Refused("arc(axis=...): 'x', 'y', 'z' or a direction (ax, ay, az)")
        v = np.array(named[value.lower().lstrip("+-")])
        return -v if value.startswith("-") else v
    v = vector_of(value, "axis")
    n = float(np.linalg.norm(v))
    if n < 1e-6:
        raise Refused("arc(axis=...): the direction must not be zero")
    return v / n


def opening_of(value) -> float:
    if isinstance(value, str):
        if value.lower() not in GRIP_WORDS:
            raise Refused("an opening is 'open', 'close' or a number 0..1")
        return GRIP_WORDS[value.lower()]
    try:
        g = float(value)
    except (TypeError, ValueError):
        raise Refused("an opening is 'open', 'close' or a number 0..1") from None
    if not (0.0 <= g <= 1.0):
        raise Refused("an opening is 'open', 'close' or a number 0..1")
    return g



def number(v, name: str):
    """``v`` as a finite float (None stays None), or :class:`Refused` naming the argument."""
    if v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        raise Refused(f"{name} is a number") from None
    if not math.isfinite(f):
        raise Refused(f"{name} is a number")
    return f
