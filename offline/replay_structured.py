"""Replay local RGB-D only. Optional feature fits. No commands or API client."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
import time
from contextlib import ExitStack, closing
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from src.calibration.calibration import load_calibration
from tools.vision.scene_depth import SceneDepth
from tools.vision.vision_evidence import coarse_detect, measure_feature
from harness.runtime.records import _plain

from offline.reference import _frame

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "tests/data/shadow"
LOGS = ROOT / "results"


def log_only(folder):
    """Keep previous events separate from this offline recomputation."""
    keys = ("pair", "label", "center_mm", "xy_difference_mm", "difference_mm", "issues")
    with (folder / "events.jsonl").open() as log:
        attempts = [{k: row.get(k) for k in keys} for row in map(json.loads, log) if row["kind"] == "localize"]
    return dict(source="log_only", episode=folder.name, attempts=attempts)


def replay(folder=RAW, *, lingbot=False, measure=False):
    if os.environ.get("ALLOW_MOTION", "0") != "0":
        raise ValueError("Offline only. Set ALLOW_MOTION=0")
    folder = Path(folder)
    cal = load_calibration(ROOT / "config/jaka.peg.local.json")
    with ExitStack() as stack:
        worker = None
        if lingbot:
            from src.vision.station_vision import StationVision

            path = stack.enter_context(tempfile.TemporaryDirectory())
            worker = stack.enter_context(closing(StationVision(path, lambda: None)))
        return _run(folder, cal, worker, measure)


def _scan(frames, worker, depth):
    assist = dict(status="unused" if worker else "disabled")

    def complete():
        completed, info = depth.prepare(SimpleNamespace(frames=frames, vision=worker), False)
        assist.update(info)
        return completed

    start = time.monotonic()
    items = coarse_detect(frames, on_missing_depth=complete if worker else None)
    # A reproducible replay compares the first ranked candidate of each type.
    first = {}
    for item in items:
        first.setdefault(item["target"], item)
    return dict(
        automatic=list(first.values()), candidates=len(items), depth=assist, detection_s=time.monotonic() - start
    )


def _measure(row, frames, folder):
    def fit(item):
        feature = "top_face" if item["target"] == "peg" else "rim"
        return measure_feature(frames, item.copy(), feature)

    start = time.monotonic()
    row["fitted"] = [fit(item) for item in row["automatic"]]
    row["fitting_s"] = time.monotonic() - start
    # The optional operator boxes are a separate comparison, never a seed.
    boxes = folder / "measurement-boxes.json"
    if boxes.is_file():
        row["manual"] = {k: fit(dict(target=k, boxes=b)) for k, b in json.loads(boxes.read_text()).items()}


def _run(folder, cal, worker, measure):
    depth = SceneDepth()
    report = json.loads((folder / "inspection.json").read_text())
    if (
        not cal.observation
        or report["capture"] != cal.observation.capture
        or report["eye_sha256"] != {r: c.sha256 for r, c in cal.eyes.items()}
        or not report["audit"]["read_only"]
    ):
        raise ValueError("requires matching recorded calibration and passive capture")
    with (folder / "events.jsonl").open() as log:
        transforms = {r["frame"]: r for r in map(json.loads, log) if r["kind"] == "camera_alignment"}
    rows = []
    for entry in report["paired_views"]:
        if not entry["robot_time"]:
            raise ValueError("missing measured robot pose")
        frames = {}
        stamps = []
        for role, meta in entry["views"].items():
            t = meta["rgb_depth_times_s"]
            with np.load(folder / meta["path"], allow_pickle=False) as raw:
                if not np.array_equal(t, raw["rgb_depth_times_s"]):
                    raise ValueError("mismatched RGB-D stamps")
            stamps.extend([*t, meta["pose_time_s"]])
            f = _frame(folder, meta)
            z = f["measured_depth_m"]
            frames[role] = dict(f, time_s=t[0], valid_mask=np.isfinite(z) & (z > 0))
        if not np.isfinite(stamps).all() or np.ptp(stamps) > cal.cfg["max_pair_skew_s"]:
            raise ValueError("unsynchronized pair")
        joints = np.array(transforms[entry["name"]]["observation_q_rad"])
        tcp = cal.chain.flange_pose(joints) @ cal.cfg["motion"]["flange_T_hand"]
        row = dict(
            pair=entry["name"],
            jaw_tcp_mm=tcp[:3, 3] * 1000,
            sync_span_s=np.ptp(stamps),
            **_scan(frames, worker, depth),
        )
        if measure:
            _measure(row, frames, folder)
        rows.append(row)
    logs = []
    for path in sorted(LOGS.glob("jaka-peg_in_hole-*")):
        if (path / "events.jsonl").is_file():
            logs.append(log_only(path))
    return _plain(
        dict(
            source="raw_rgbd",
            capture=report["capture"],
            episode=folder.name,
            valid_mask_source="finite positive registered measured depth",
            reference="operator boxes only, no absolute ground truth",
            depth_assist=worker is not None,
            cloud_calls=0,
            hardware_calls=0,
            pairs=rows,
            logs=logs,
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=RAW)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--lingbot", action="store_true", help="Use installed local weights on missing pixels only"
    )
    parser.add_argument(
        "--measure", action="store_true", help="Fit top-ranked peg face and hole rim plus optional reference boxes"
    )
    args = parser.parse_args()
    data = replay(args.folder, lingbot=args.lingbot, measure=args.measure)
    for pair in data["pairs"]:
        print(
            pair["pair"],
            "coarse ms",
            round(pair["detection_s"] * 1000, 2),
            "depth assist",
            pair["depth"]["status"],
        )
        for index, item in enumerate(pair["automatic"]):
            print(item["target"], item["source"], "center mm", item["center_mm"], "score", item["score"])
            if args.measure:
                result = pair["fitted"][index]
                print("  fit", result["method"], result["source"], "center mm", result["center_mm"],
                      "radius mm", result["radius_mm"], "confidence", result["confidence"])
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
