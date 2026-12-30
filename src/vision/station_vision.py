"""Time-matched Gemini images and isolated GPU inference for the physical station."""

import os
import select
import subprocess
import sys
import tempfile
import time
from collections import deque
from contextlib import redirect_stdout, suppress
from pathlib import Path

import cv2
import numpy as np

from src.control.jaka import GeminiBuffer, PoseHistoryUnavailable
from src.calibration.rig import check_timing, intrinsics
from src.vision.capture import CaptureWarning

ROOT = Path(__file__).resolve().parents[2]


class OptionalVisionUnavailable(RuntimeError):
    """An isolated inference worker failed while separated from the motion owner."""


def exposure(frame, received):
    # The SDK global timestamp is in the host wall clock domain, in microseconds.
    stamp = frame.get_global_timestamp_us() / 1e6 - (time.time() - time.monotonic())
    if not 0 <= received - stamp <= 0.5:
        raise ValueError("unavailable or unsynchronized Gemini global clock")
    return stamp


class StationCameras(dict):
    """Freeze a pair only after stopping. Never use callback arrival time as exposure."""

    def __init__(self, buffers, cfg, pose_at):
        super().__init__(buffers)
        self.cfg, self.pose_at = cfg, pose_at
        self.opened_at = time.monotonic()
        self.timeout = cfg.get("no_new_frame_timeout_s", 2.0)
        for buf in self.values():
            buf.gap_timeout_s = self.timeout

    def stream_status(self, now=None):
        """Read continuous USB callback timestamps without waiting for a capture."""
        now = time.monotonic() if now is None else now
        ages, missing = {}, []
        for role, buf in self.items():
            pair = buf.pair
            ages[role] = None if pair is None else max(0., now - pair[2])
            if now - (self.opened_at if pair is None else pair[2]) >= self.timeout:
                missing.append(role)
        return dict(frame_age_s=ages, missing_roles=tuple(missing),
                    last_gap_at=max((getattr(b, "last_gap_at", None) or 0. for b in self.values()), default=0.))

    def latch_closed(self):
        """Only retain existing frame references in the servo loop. Never wait for USB."""
        return {role: buf.pair for role, buf in self.items()}

    def closed_rgb(self, pairs, start, end):
        """Decode a historical RGB comparison pair after motion. Never use it for control."""
        from src.drivers.camera.check_cameras import color_to_bgr

        if any(pair is None for pair in pairs.values()):
            raise ValueError("no closed-jaw image pair")
        stamps = {role: exposure(color, rx) for role, (color, _, rx) in pairs.items()}
        if (
            not all(start <= stamp <= end for stamp in stamps.values())
            or max(stamps.values()) - min(stamps.values()) > self.cfg["max_pair_skew_s"]
        ):
            raise ValueError("reference images outside the synchronized closed-jaw interval")
        images = {}
        for role, (color, _, _) in pairs.items():
            k, d, shape = intrinsics(self[role].meta, "rgb")
            rgb = cv2.cvtColor(color_to_bgr(color), cv2.COLOR_BGR2RGB)
            if rgb.shape != (*shape, 3) or rgb.dtype != np.uint8:
                raise ValueError("bad comparison RGB frame")
            images[role] = cv2.undistort(rgb, k, d)
        return images, stamps

    def synchronized_views(self, guard):
        start = time.monotonic()
        # Keep recent candidates until the *following* JAKA packet brackets their
        # exposures. The next camera callback can arrive before that packet.
        queues = {k: deque(maxlen=8) for k in self}
        received = dict.fromkeys(self)
        age, skew = self.cfg["max_view_age_s"], self.cfg["max_pair_skew_s"]
        reason = "no matching fresh exposures"
        while time.monotonic() - start < self.cfg.get("sync_timeout_s", 2.0):
            guard()
            now = time.monotonic()
            if self.stream_status(now)["missing_roles"]:
                break
            for role, buf in self.items():
                pending = queues[role]
                while pending and pending[0][0] < now - age:
                    pending.popleft()
                pair = buf.pair
                if pair is None or pair[2] < start or pair[2] == received[role]:
                    continue
                received[role] = pair[2]
                try:
                    stamps = [exposure(f, pair[2]) for f in pair[:2]]
                except ValueError as exc:
                    reason = str(exc)
                    continue
                if min(stamps) >= start and max(stamps) - min(stamps) <= skew:
                    pending.append((min(stamps), max(stamps), pair))
            candidates = (
                (ext, wrist)
                for ext in reversed(queues["external"])
                for wrist in reversed(queues["wrist"])
                if max(ext[1], wrist[1]) - min(ext[0], wrist[0]) <= skew
            )
            for ext, wrist in candidates:
                try:
                    frozen = {}
                    for role, (_, _, pair) in (("external", ext), ("wrist", wrist)):
                        buf = GeminiBuffer(self[role].meta, exposure, self.pose_at)
                        buf.pair = pair
                        frozen[role] = buf.view()
                    check_timing(frozen, self.cfg, time.monotonic())
                except (ValueError, cv2.error, PoseHistoryUnavailable) as exc:
                    reason = str(exc)
                    continue
                if min(min(v.rgb_time, v.depth_time) for v in frozen.values()) >= start:
                    guard()
                    return frozen
            time.sleep(0.003)
        guard()
        now = time.monotonic()
        health = self.stream_status(now)
        missing = health["missing_roles"]
        return CaptureWarning("camera_unavailable" if missing else "sync_timeout",
                              now - start, health["frame_age_s"], missing, reason)


def _serve(folder):
    reply = sys.stdout.fileno()
    with redirect_stdout(sys.stderr):
        from src.vision.bbox import SAM2Small
        from src.vision.lingbot import LingBotDepth

        depth = segment = None
        for line in sys.stdin:
            with np.load(folder / "input.npz", allow_pickle=False) as item:
                if line == "depth\n":
                    depth = depth or LingBotDepth(ROOT / "assets/models")
                    answer = {"depth": depth(item["rgb"], item["z"], item["K"])}
                elif line == "mask\n":
                    segment = segment or SAM2Small(ROOT / "assets/models")
                    mask, score = segment(item["rgb"], item["box"].tolist())
                    answer = {"mask": mask, "score": score}
                else:
                    raise ValueError("unknown image operation")
            np.savez(folder / "reply.npz", **answer)
            os.write(reply, b"ok\n")


class StationVision:
    """The Orbbec Python environment does not contain Torch. No SDK use in the GPU worker."""

    def __init__(self, out, guard):
        self.guard = guard
        self.tmp = tempfile.TemporaryDirectory(prefix="peg-vision-")
        self.folder = Path(self.tmp.name)
        self.out = Path(out)
        self.worker = None

    def _request(self, name, **inputs):
        try:
            result = self._exchange(name, **inputs)
            if name == "depth":
                if result["depth"].shape != inputs["z"].shape:
                    raise ValueError("depth shape mismatch")
            elif result["mask"].shape != inputs["rgb"].shape[:2] or not np.isfinite(
                float(result["score"])
            ):
                raise ValueError("invalid segmentation reply")
            return result
        except (OSError, EOFError, KeyError, ValueError, OptionalVisionUnavailable) as exc:
            self._close_worker()
            raise OptionalVisionUnavailable(f"{name} unavailable: {exc}") from exc

    def _exchange(self, name, **inputs):
        self.guard()
        if self.worker is None:
            with (self.out / "vision.log").open("ab") as log:
                self.worker = subprocess.Popen(
                    [
                        os.environ.get("JAKA_DEPTH_PYTHON", sys.executable),
                        "-B",
                        "-E",
                        "-m",
                        "src.vision.station_vision",
                        str(self.folder),
                    ],
                    cwd=ROOT,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=log,
                    start_new_session=True,
                    env=dict(
                        os.environ, ALLOW_MOTION="0", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1"
                    ),
                )
        proc = self.worker
        np.savez(self.folder / "input.npz", **inputs)
        proc.stdin.write(name.encode() + b"\n")
        proc.stdin.flush()
        deadline = time.monotonic() + 120.0
        while not select.select([proc.stdout], [], [], 0.05)[0]:
            self.guard()
            if time.monotonic() >= deadline:
                raise OptionalVisionUnavailable("GPU worker timed out")
        self.guard()
        if proc.stdout.readline() != b"ok\n":
            raise OptionalVisionUnavailable("GPU worker failed, see vision.log")
        with np.load(self.folder / "reply.npz", allow_pickle=False) as result:
            return dict(result)

    def predict(self, rgb, z, K):
        return self._request("depth", rgb=rgb, z=z, K=K)["depth"]

    def segment(self, rgb, box):
        result = self._request("mask", rgb=rgb, box=box)
        return result["mask"], float(result["score"])

    def _close_worker(self):
        if self.worker is not None:
            self.worker.terminate()
            try:
                self.worker.wait(timeout=1)
            except subprocess.TimeoutExpired:
                self.worker.kill()
                self.worker.wait()
            for stream in (self.worker.stdin, self.worker.stdout):
                with suppress(OSError):
                    stream.close()
            self.worker = None

    def close(self):
        self._close_worker()
        self.tmp.cleanup()


if __name__ == "__main__":
    _serve(Path(sys.argv[1]))
