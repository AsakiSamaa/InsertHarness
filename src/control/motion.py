"""Runtime opt-in for the pick/insert station. Never use it to inhibit a stop."""

import os
from functools import wraps

from src.control.primitives import MotionStop


def opted_in(value):
    """Only an exact string matches. YAML booleans and CLI options cannot authorize."""
    return value == "1"


def allowed():
    return opted_in(os.environ.get("ALLOW_MOTION"))


def preview(tool, args=()):
    return {
        "tool": tool,
        "args": list(args),
        "dry_run": True,
        "dispatched": False,
        "moved": False,
        "command_receipts": {"arm": 0, "hand": 0},
    }


def require_motion():
    """An internal transaction must stop, never treat a preview as new feedback."""
    if not allowed():
        raise MotionStop("ALLOW_MOTION absent or disabled, no dispatch")


def actuator(function):
    """Return a non-executing receipt before touching an actuator or its state."""

    @wraps(function)
    def checked(*args, **kwargs):
        if not allowed():
            return preview(function.__name__)
        return function(*args, **kwargs)

    return checked
