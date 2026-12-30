"""Station assets and writable data, relative to this workspace."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TELEOP_ROOT = ROOT / "config/teleop"
WORKSPACE_ROOT = ROOT / "assets"
CALIBRATION_ROOT = TELEOP_ROOT / "calibration"
RESULTS_ROOT = ROOT / "results"
