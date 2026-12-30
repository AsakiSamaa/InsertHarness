"""Resolve discrete HAND-E requests using GelloJaka's configured gripper mapper."""

import math
from enum import Enum


class HandAction(Enum):
    OPEN = "open"
    CLOSE = "close"


def valid_hand_raw(positions):
    """Both endpoints are command bytes, independent of the measured jaw positions."""
    return (
        isinstance(positions, (list, tuple))
        and len(positions) == 2
        and all(type(code) is int for code in positions)
        and 0 <= positions[0] < positions[1] <= 255
    )


def hand_profile(station, positions=None):
    """Return the upstream serial settings and validated open/close raw commands.

    Mapping the calibrated GELLO endpoints only needs its installed configuration.
    Neither the leader nor a serial device is opened here.
    """
    from src.drivers.gripper import GripperConfig

    cfg = GripperConfig(**station.gripper).validate(station)
    if positions is None:
        positions = [
            cfg.target(math.radians(angle)) for angle in (cfg.open_degrees, cfg.closed_degrees)
        ]
    if not valid_hand_raw(positions):
        raise ValueError("invalid HAND-E raw command endpoints")
    return cfg, list(positions)


def resolve_hand_raw(station, positions=None):
    return hand_profile(station, positions)[1]


def raw_target(action, motion):
    """Select one configured endpoint. No interpolation or conversion from part size."""
    positions = motion.get("hand_raw")
    if not valid_hand_raw(positions):
        raise ValueError("invalid HAND-E raw command endpoints")
    if action is HandAction.OPEN:
        return positions[0]
    if action is HandAction.CLOSE:
        return positions[1]
    # Legacy callers pass one of two explicitly calibrated millimetre widths.
    widths = motion.get("open_mm"), motion.get("close_mm")
    if (
        all(type(x) in (int, float) and math.isfinite(x) for x in (*widths, action))
        and widths[0] > widths[1] >= 0
        and action in widths
    ):
        return positions[widths.index(action)]
    raise ValueError("expected an open or close action for HAND-E")
