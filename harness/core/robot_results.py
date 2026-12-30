"""Perception results shared by the host and the optional call proxy."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


def _xyz(v) -> str:
    return "(" + ", ".join(f"{float(a):.3f}" for a in v) + ")"


def _deg(v) -> str:
    v = float(v)
    return f"{v:.0f}" if v != v or v in (float("inf"), float("-inf")) else str(round(v))  # no "-0"


class NotFound(Exception):
    """Raised when a missing measurement's position is used."""


@dataclass
class Mask:
    """One object outline in one camera picture."""

    id: int
    cam: str
    label: str
    score: float
    pixels: np.ndarray  # bool (H, W)
    box: tuple[int, int, int, int]  # x0, y0, x1, y1 (inclusive)
    centroid: tuple[float, float]  # (x, y)
    area: int
    seq: int = 0  # observation the picture belongs to
    robot_share: float = 0.0  # share of the outline on the robot's own pixels
    prompt: dict[str, Any] = field(default_factory=dict)
    frame_id: str = ""  # the picture's own name, from a robot that names its frames (the real one)

    def __repr__(self) -> str:
        x0, y0, x1, y1 = self.box
        cx, cy = self.centroid
        warn = f"  ⚠ {100 * self.robot_share:.0f}% on the robot" if self.robot_share > 0.2 else ""
        return (f"Mask#{self.id} {self.cam} '{self.label}' score {self.score:.2f}  centroid ({cx:.0f}, {cy:.0f})  "
                f"box ({x0}, {y0})-({x1}, {y1})  {self.area} px{warn}")

    __str__ = __repr__


class MaskList(list):
    """A list of masks that prints one per line."""

    def __repr__(self) -> str:
        if not self:
            return "[] (nothing found: name how it looks - colour, shape - or point at it with at=(x, y))"
        return "\n".join(repr(m) for m in self)

    __str__ = __repr__


def mask_items(masks) -> list:
    """What ``look(masks=...)`` was given, as a flat list: one Mask or Thing, or a list, tuple or dict
    of them (a Thing's ``.masks``), nested in any way."""
    if masks is None:
        return []
    if isinstance(masks, dict):
        masks = list(masks.values())
    elif not isinstance(masks, (list, tuple)):
        return [masks]
    out = []
    for item in masks:
        out.extend(mask_items(item) if isinstance(item, (list, tuple, dict)) else [item])
    return out


class Views(dict):
    """A Thing's outlines by camera (cam -> Mask).  Adding two of them, or one and a list, gives a list
    of Masks: ``look(masks=a.masks + b.masks)`` draws both."""

    def __add__(self, other):
        return list(self.values()) + mask_items(other)

    def __radd__(self, other):
        return mask_items(other) + list(self.values())


@dataclass
class Thing:
    """An object measured in 3-D."""

    id: int
    label: str
    found: bool
    center_xyz: tuple[float, float, float] | None = None
    top: float | None = None
    size: tuple[float, float, float] | None = None  # length (long side), width, height (m)
    grip_yaw: float | None = None  # yaw for a top-down grasp closing across the short side (None: round)
    on: str = "table"  # what it rests on: "table", "Thing#2", "held by left", "z 0.812"
    on_z: float | None = None
    views: list[str] = field(default_factory=list)
    err_mm: float | None = None
    warning: str | None = None
    why_missing: str | None = None
    candidates: list[str] = field(default_factory=list)
    masks: dict[str, Mask] = field(default_factory=Views)
    seq: int = 0
    round: bool = False
    notes: list[str] = field(default_factory=list)
    step: int | None = None  # episode step of the pictures it was measured in
    frame_ids: dict[str, str] = field(default_factory=dict)  # camera -> Mask.frame_id of its outlines

    def __post_init__(self):
        if not isinstance(self.masks, Views):
            self.masks = Views(self.masks or {})

    @property
    def center(self) -> tuple[float, float, float]:
        if not self.found or self.center_xyz is None:
            name = f"Thing#{self.id} '{self.label}'" if self.id else f"'{self.label}'"
            raise NotFound(f"{name} was not found: {self.why_missing or 'no outline'}")
        return self.center_xyz

    @property
    def xyz(self) -> tuple[float, float, float]:
        return self.center

    def __repr__(self) -> str:
        name = f"Thing#{self.id} '{self.label}'" if self.id else f"Thing '{self.label}'"
        if not self.found:
            lines = [f"{name}  NOT FOUND: {self.why_missing or 'no outline'}"]
            lines += [f"  candidate: {c}" for c in self.candidates]
            lines += [f"  note: {n}" for n in self.notes]
            return "\n".join(lines)
        head = name
        if self.warning:
            head += f"  ⚠ {self.warning}"
        size = "×".join(f"{v:.3f}" for v in self.size) if self.size else "?"
        on = self.on if self.on_z is None or self.on == "table" or self.on.startswith(("something", "z ")) \
            else f"{self.on} (z {self.on_z:.3f})"
        shape = " round" if self.round else ""
        yaw = "any" if self.grip_yaw is None else f"{self.grip_yaw:.0f}°"
        err = f" ±{self.err_mm:.0f}mm" if self.err_mm is not None else ""
        lines = [f"{head}  center {_xyz(self.center_xyz)}  top {self.top:.3f}  size {size}{shape}  "
                 f"grip_yaw {yaw}  on {on}  {len(self.views)} view{'s' if len(self.views) != 1 else ''}"
                 f" ({', '.join(self.views)}){err}"]
        lines += [f"  note: {n}" for n in self.notes]
        return "\n".join(lines)

    __str__ = __repr__


@dataclass
class Spot:
    """A world point recovered from a picture point."""

    xyz: tuple[float, float, float] | None
    cam: str
    px: tuple[float, float]
    source: str
    gap_mm: float | None = None
    angle_deg: float | None = None
    warning: str | None = None
    others: list[str] = field(default_factory=list)
    mm_per_px: float | None = None  # how far one pixel of picking error moves the point

    def __iter__(self):
        if self.xyz is None:
            raise NotFound(f"no world point for {self.cam} {self.px}: {self.warning}")
        return iter(self.xyz)

    def __getitem__(self, i):
        if self.xyz is None:
            raise NotFound(f"no world point for {self.cam} {self.px}: {self.warning}")
        return self.xyz[i]

    def __len__(self):
        return 3

    def __repr__(self) -> str:
        if self.xyz is None:
            return f"Spot {self.cam} ({self.px[0]:.0f}, {self.px[1]:.0f}): NONE — {self.warning}"
        warn = f"  ⚠ {self.warning}" if self.warning else ""
        extra = ""
        if self.gap_mm is not None:
            extra = f"  rays {self.gap_mm:.1f} mm apart, {self.angle_deg:.0f}° between them"
        if self.mm_per_px is not None:
            extra += f"  (~{self.mm_per_px:.1f} mm per pixel)"
        lines = [f"Spot {_xyz(self.xyz)} from {self.cam} ({self.px[0]:.0f}, {self.px[1]:.0f}) on {self.source}{extra}{warn}"]
        lines += [f"  also: {o}" for o in self.others]
        return "\n".join(lines)

    __str__ = __repr__


@dataclass
class CameraInfo:
    name: str
    width: int
    height: int
    focal_px: float
    center_px: tuple[float, float]
    position: tuple[float, float, float]
    rotation: list[list[float]]  # camera-to-world; the camera looks along its -z, image up is +y
    #: a camera with its full intrinsics (the real robot's): the vertical focal length and the matrix
    fy_px: float | None = None
    k: list[list[float]] | None = None

    def __repr__(self) -> str:
        return (f"Camera {self.name}: {self.width}x{self.height}, focal {self.focal_px:.1f} px, "
                f"at {_xyz(self.position)}, looking {_xyz([-v[2] for v in self.rotation])}")

    __str__ = __repr__


@dataclass
class Picture:
    """What ``look`` attached to the cell's result."""

    cams: list[str]
    what: str
    notes: list[str] = field(default_factory=list)

    def __repr__(self) -> str:
        lines = [f"[picture attached: {self.what}]"]
        lines += [f"  note: {n}" for n in self.notes]
        return "\n".join(lines)

    __str__ = __repr__


class ThingList(list):
    """Things that print one per line."""

    def __repr__(self) -> str:
        if not self:
            return "[] (nothing measured yet)"
        return "\n".join(repr(t) for t in self)

    __str__ = __repr__
