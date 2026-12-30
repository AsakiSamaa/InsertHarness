"""Check the isolated CUDA worker on one stored wrist frame without opening a camera."""
from contextlib import closing
import json
from pathlib import Path
import numpy as np
from src.vision.station_vision import StationVision

ROOT = Path(__file__).resolve().parents[1]


def main():
    folder = ROOT / "reports/depth"
    folder.mkdir(parents=True, exist_ok=True)
    frame = ROOT / "tests/data/shadow/frames/current_wrist.npz"
    with np.load(frame, allow_pickle=False) as f, closing(StationVision(folder, lambda: None)) as worker:
        depth = worker.predict(f["rgb"], f["depth_m"], f["K"])
        report = dict(source=frame.name, shape=list(depth.shape),
                      finite_pixels=int(np.isfinite(depth).sum()), positive_pixels=int((depth > 0).sum()))
        if not np.isfinite(depth).all() or not (depth > 0).any():
            raise RuntimeError(report)
        print(json.dumps(report))


if __name__ == "__main__":
    main()
