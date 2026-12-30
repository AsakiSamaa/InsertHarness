"""Resolve read-only resources from this workspace regardless of the working directory."""

from pathlib import Path

ASSETS_PATH = Path(__file__).resolve().parents[3] / "assets" / "finest"
MUJOCO_ASSETS_PATH = ASSETS_PATH / "mujoco"
