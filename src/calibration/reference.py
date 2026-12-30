
"""Stationary references for JAKA observation.force.contact. Does not arm any device."""
from __future__ import annotations
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
import numpy as np


def six(v):
    a = np.asarray(v, dtype=float)
    if a.shape != (6,) or not np.isfinite(a).all():
        raise ValueError("expected six finite measurements")
    return a


def identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


@dataclass(frozen=True)
class Reference:
    mean: np.ndarray
    std: np.ndarray
    samples: int
    span_s: float
    q: np.ndarray
    setup_id: str
    start_s: float
    end_s: float

    def delta(self, row):
        _, _, w, setup = reading(row)
        if setup != self.setup_id:
            raise ValueError("force sensor configuration changed")
        return w - self.mean


def reading(row):
    stamp = float(row["state_sample_time"])
    f = row["observation"]["force"]
    if (
        not np.isfinite(stamp)
        or f.get("working") is not True
        or f.get("error") != 0
        or not f.get("setup")
        or not np.any(six(f["raw"]))
    ):
        raise ValueError("invalid force telemetry")
    return stamp, six(row["actual"]), six(f["contact"]), identity(f["setup"])


def fixed_reference(
    rows, home, *, window_s=1.0, min_samples=12, open_raw=0, home_tolerance_rad=0.002
):
    """Take one contiguous, initial open-hand window. Never re-zero after departure."""
    home = six(home)
    if not np.isfinite(home_tolerance_rad) or home_tolerance_rad <= 0:
        raise ValueError("invalid saved reference tolerance")
    values = []
    for row in rows:
        stamp, q, w, setup = reading(row)
        g = row["gripper"]
        if values and stamp == values[-1][0]:
            if (
                not np.array_equal(values[-1][2], w)
                or not np.array_equal(values[-1][1], q)
                or setup != values[0][3]
            ):
                raise ValueError("conflicting duplicate telemetry")
            continue
        if values and (not 0 < stamp - values[-1][0] <= 0.15 or setup != values[0][3]):
            raise ValueError("noncontiguous home samples or changed sensor setup")
        stopped = g.get("gGTO") == 0 or (
            g.get("gGTO") == 1
            and g.get("gOBJ") == 3
            and g.get("requested_position_raw") == open_raw
        )
        if not (
            g.get("ready") == 1
            and g.get("gACT") == 1
            and g.get("gFLT") == 0
            and stopped
            and 0 <= g["position_raw"] <= 255
            and abs(g["position_raw"] - open_raw) <= 5
            and abs(stamp - g["status_time"]) <= 0.15
        ):
            raise ValueError("initial gripper is not settled and open")
        if np.max(abs(q - home)) > home_tolerance_rad or (
            values and np.max(abs(q - values[0][1])) > 0.0005
        ):
            raise ValueError("not stationary at saved JAKA home")
        values.append((stamp, q, w, setup))
        if stamp - values[0][0] >= window_s - 1e-8 and len(values) >= min_samples:
            samples = np.stack([v[2] for v in values])
            sd = np.std(samples, axis=0, ddof=1)
            if max(sd[:3]) > 0.12 or max(sd[3:]) > 0.015:
                raise ValueError("unstable home wrench")
            return Reference(
                samples.mean(axis=0),
                sd,
                len(samples),
                stamp - values[0][0],
                np.mean([v[1] for v in values], axis=0),
                setup,
                values[0][0],
                stamp,
            )
    raise ValueError("insufficient initial stationary data")


def home_angles(root):
    return six(
        json.loads((Path(root) / "teleop/calibration/reference.json").read_text())["reference"][
            "jaka"
        ]
    )
