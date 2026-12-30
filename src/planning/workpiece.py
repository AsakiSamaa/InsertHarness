"""Declared facts about one peg and hole. Unknown fields stay None and enable nothing.

The section says which rotations about the hole axis are equivalent. Every other value
only narrows a station limit or supplies a target the agent did not state.
"""

import json
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np

FIELDS = {"name", "section", "diametral_clearance_mm", "hole_depth_mm", "chamfer_mm", "max_force_N",
          "max_target_force_N", "contact_limits", "support_compliance_mm_N"}
SHAPES = {"circle": {"diameter_mm"}, "polygon": {"sides", "across_flats_mm"}, "rectangle": {"size_mm"},
          "outline": {"points_mm", "symmetry"}}


def _positive(value, name, cap):
    if type(value) not in (int, float) or not np.isfinite(value) or not 0 < value <= cap:
        raise ValueError(f"workpiece {name} must be in (0, {cap:g}]")
    return float(value)


@dataclass(frozen=True)
class Workpiece:
    name: str
    shape: str
    outline_mm: np.ndarray | None  # Peg section, counter-clockwise about its centre. None for a circle.
    symmetry: int  # Equivalent yaw positions per turn. 0 means any yaw.
    outer_radius_mm: float
    clearance_mm: float | None = None
    hole_depth_mm: float | None = None
    chamfer_mm: float | None = None
    max_target_force_N: float | None = None
    support_compliance_mm_N: float | None = None
    contact_limits: dict[str, float] | None = None

    @classmethod
    def load(cls, path):
        return cls.parse(json.loads(Path(path).read_text()))

    @classmethod
    def parse(cls, data):
        if not isinstance(data, dict) or not {"name", "section"} <= data.keys() <= FIELDS:
            raise ValueError(f"workpiece needs name and section, optionally {sorted(FIELDS - {'name', 'section'})}")
        section = dict(data["section"])
        shape = section.pop("shape", None)
        if shape not in SHAPES or section.keys() != SHAPES[shape]:
            raise ValueError(f"unknown section, expected one of {({k: sorted(v) for k, v in SHAPES.items()})}")
        points, symmetry = None, 0
        if shape == "circle":
            radius = _positive(section["diameter_mm"], "diameter_mm", 100) / 2
        elif shape == "polygon":
            n = section["sides"]
            if type(n) is not int or not 3 <= n <= 12:
                raise ValueError("polygon sides must be 3 to 12")
            # Twice the inradius. For odd n no two flats are parallel, but the value stays well defined.
            radius = _positive(section["across_flats_mm"], "across_flats_mm", 100) / 2 / np.cos(np.pi / n)
            a = np.pi / n + 2 * np.pi * np.arange(n) / n
            points, symmetry = radius * np.column_stack((np.cos(a), np.sin(a))), n
        elif shape == "rectangle":
            if not isinstance(section["size_mm"], list) or len(section["size_mm"]) != 2:
                raise ValueError("rectangle size_mm must be [length, width]")
            x, y = (_positive(v, "size_mm", 100) / 2 for v in section["size_mm"])
            points, symmetry = np.array([[x, y], [-x, y], [-x, -y], [x, -y]]), 4 if x == y else 2
        else:
            points = np.asarray(section["points_mm"], dtype=float)
            symmetry = section["symmetry"]
            if (points.ndim != 2 or points.shape[1:] != (2,) or not 3 <= len(points) <= 64
                    or not np.isfinite(points).all() or type(symmetry) is not int or not 1 <= symmetry <= 12):
                raise ValueError("outline needs 3 to 64 finite points and a symmetry of 1 to 12")
            nxt = np.roll(points, -1, axis=0)
            if np.sum(points[:, 0] * nxt[:, 1] - points[:, 1] * nxt[:, 0]) <= 0:
                raise ValueError("outline points must run counter-clockwise")
        if points is not None:
            radius = float(np.linalg.norm(points, axis=1).max())
        if "max_force_N" in data:
            if "max_target_force_N" in data:
                raise ValueError("declare only max_target_force_N, remove legacy max_force_N")
            warnings.warn("workpiece max_force_N is deprecated. Rename it to max_target_force_N. "
                          "Declare measured wrench limits separately in contact_limits.",
                          DeprecationWarning, stacklevel=2)
            data = dict(data, max_target_force_N=data["max_force_N"])
        limits = data.get("contact_limits")
        if limits is not None:
            from src.control.primitives import contact_limits

            # Validate a partial declaration without storing station defaults in the part.
            contact_limits(workpiece=limits)
            limits = {name: float(value) for name, value in limits.items()}
        caps = dict(diametral_clearance_mm=5, hole_depth_mm=200, chamfer_mm=10, max_target_force_N=50,
                    support_compliance_mm_N=5)
        values = {k: None if data.get(k) is None else _positive(data[k], k, cap) for k, cap in caps.items()}
        return cls(str(data["name"]), shape, points, symmetry, float(radius),
                   values["diametral_clearance_mm"], values["hole_depth_mm"], values["chamfer_mm"],
                   values["max_target_force_N"], values["support_compliance_mm_N"], limits)

    @property
    def yaw_period_deg(self):
        return None if self.symmetry == 0 else 360.0 / self.symmetry

    def yaw_error_deg(self, peg_deg, hole_deg):
        """Smallest signed rotation about base +Z that takes the peg section onto the hole."""
        if self.symmetry == 0:
            return 0.0
        period = self.yaw_period_deg
        return float((hole_deg - peg_deg + period / 2) % period - period / 2)

    @property
    def max_force_N(self):
        """Deprecated spelling for the requested force cap."""
        return self.max_target_force_N

    def limit_target_force(self, value):
        return value if self.max_target_force_N is None else min(value, self.max_target_force_N)

    limit_force = limit_target_force  # Backwards-compatible target-only helper.

    def summary(self):
        return dict(name=self.name, shape=self.shape, yaw_period_deg=self.yaw_period_deg,
                    outer_radius_mm=round(self.outer_radius_mm, 4), diametral_clearance_mm=self.clearance_mm,
                    hole_depth_mm=self.hole_depth_mm, chamfer_mm=self.chamfer_mm,
                    max_target_force_N=self.max_target_force_N,
                    contact_limits=None if self.contact_limits is None else self.contact_limits.copy(),
                    source="operator_declared")
