"""Camera roles are configured per station. The external camera comes first."""
import os
from pathlib import Path
import yaml

_config = Path(os.environ.get("INSERT_CAMERA_STATION", Path(__file__).resolve().parents[3] / "config/jaka.yaml"))
_cameras = yaml.safe_load(_config.read_text(encoding="utf-8"))["cameras"]
COLLECTION_CAMERA_SERIALS = tuple(str(_cameras[role]) for role in ("external", "wrist"))
