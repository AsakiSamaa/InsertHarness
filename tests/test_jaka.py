"""Station unit tests. All sensor and motion I/O is replaced by local fixtures."""
# ruff: noqa: E402 -- load_calibration adds the installed station packages to sys.path.
from __future__ import annotations

import io
import json
import os
import tempfile
import threading
import time
import unittest
from contextlib import ExitStack, nullcontext
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from src.calibration.calibration import load_calibration
from harness.operator_stop import JakaTerminalStop
from harness.session import ROOT
from tools.vision.cameras import Camera
from tools.vision.rgbd import DepthView

if os.environ.get("ALLOW_MOTION", "0") != "0":
    raise RuntimeError("unit tests require ALLOW_MOTION=0")

CONFIG = ROOT / "config/jaka.local.json"
if not (CONFIG.parent / json.loads(CONFIG.read_text())["station"]).is_file():
    raise unittest.SkipTest("local station checkout unavailable")
DM_CAL = load_calibration(CONFIG)
# Keep replaying the original HAND-E fixtures against the stock station.
with tempfile.TemporaryDirectory() as tmp:
    legacy = Path(tmp) / "hande.json"
    options = json.loads(CONFIG.read_text())
    for key in ("gripper_config", "flange_T_hand", "wrench_profile", "wrench_validation", "workspace_axes"):
        options.pop(key, None)
    legacy.write_text(json.dumps(dict(options, station=str(CONFIG.parent / options["station"]), stroke_m=.05)))
    CAL = load_calibration(legacy)

from src.drivers.dm_tac_g import DMTacG, FORCE, SPEED, decode_status, opening as dm_opening

from src.drivers.cameras import NAMES, CalibratedCameras
from src.control.controller import JakaController
from harness.host import JakaHost
from src.planning.tcp_path import active_pose


def hand():
    return dict(gACT=1, gSTA=3, gGTO=0, gOBJ=0, gFLT=0, position_raw=0,
                requested_position_raw=0, status_time=time.monotonic())


def packet_data(fit):
    return dict(joint_actual_position=np.rad2deg(CAL.cfg["motion"]["overview_q_rad"]).tolist(),
                actual_position=[0.]*6, torqsensor=[fit["force_setup"], [1, 0, [0.]*6, [1.]*6]])


def passive():
    reader = SimpleNamespace(snapshot=hand)
    p = JakaController(CAL, None, reader, Mock(), None, Path("."), live=False)
    data = packet_data(p.fit)
    from src.control.controller import packet
    p.robot = SimpleNamespace(sample=lambda: packet(data, time.monotonic()))
    return p


def cameras(p):
    c = object.__new__(CalibratedCameras)
    c.job, c.port, c.rec = CAL.cfg["job"], p, p.rec
    c.attach, c.vision = Mock(), Mock()
    c.frames, c.cache, c.seq, c.annotation = {}, {}, 1, 0
    for role, name in NAMES.items():
        rgb = np.ones((80, 100, 3), np.uint8)
        d = np.full(rgb.shape[:2], .5, np.float32)
        pose = np.diag([1., -1., -1., 1.])
        pose[:3, 3] = [.01 if role == "external" else 0, .4, .6]
        k = np.array([[500., 0., 50.], [0., 500., 40.], [0., 0., 1.]])
        cam = Camera.from_cv(name, k, pose, 100, 80)
        c.frames[role] = dict(rgb=rgb, depth_m=d, measured_depth_m=d.copy(),
                              T_world_camera=pose, K=k, time_s=2.)
        c.cache[name] = DepthView(name, rgb, d, cam, np.zeros_like(d, bool), frame_id=name)
    c.capture = Mock(return_value=c.cache)
    return c


class HandStartupTests(unittest.TestCase):
    """Run the installed serial loop with a fake HAND-E and no SDK or physical port."""

    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.path = Path(self.stack.enter_context(tempfile.TemporaryDirectory()))
        self.writes = []
        self.reset = dict(hand(), ready=False, gSTA=0, position_raw=70)
        self.initial = self.reset
        self.activated = 0
        self.device = Mock()
        self.device.read.side_effect = self.read
        self.device.write.side_effect = self.writes.append
        self.device.stop.return_value = {"verified": True}
        self.stop = JakaTerminalStop(io.StringIO())
        self.stop.confirm_hand_clear = Mock(return_value=True)

    def read(self):
        self.link.alive.value = self.link.telemetry.value = time.monotonic()
        if not self.writes:
            # The idle timeout must clear by polling, before any activation.
            if self.device.read.call_count == 1:
                return dict(self.reset, gFLT=9)
            return self.initial
        if self.writes == [0] or self.device.stop.called:
            return dict(self.reset, gACT=0)
        self.activated += 1
        if self.activated == 1:
            return dict(self.reset, gSTA=1)
        if self.activated == 2:
            return dict(hand(), ready=True, position_raw=234)
        return dict(hand(), ready=True, position_raw=3)

    def start(self, *, clearance=True, calibration=CAL, allow_held_start=False):
        from src.drivers.station_io import StationIO, _serial

        # Keep ALLOW_MOTION=0. Only these in-memory doubles have a live branch.
        self.stack.enter_context(patch("src.control.motion.allowed", return_value=True))
        self.stack.enter_context(patch("src.drivers.station_io.signal.signal"))
        driver = StationIO(calibration.station, self.path, wait_for_clearance=clearance,
                           allow_held_start=allow_held_start)
        self.link = driver.link
        self.link.parent = os.getppid()
        cfg = SimpleNamespace(period=.005, activation_timeout=1., driver=calibration.hand.driver)
        driver.grip = threading.Thread(target=_serial, args=(
            self.link, cfg, driver.positions, self.path, lambda _: self.device))
        driver.grip.start()

        def shutdown():
            driver.link.closing.value = 1
            driver.grip.join(2)
            self.assertFalse(driver.grip.is_alive())
            self.device.close.assert_called()
        self.stack.callback(shutdown)
        deadline = time.monotonic() + 2
        while driver.snapshot() is None:
            self.assertLess(time.monotonic(), deadline)
            time.sleep(.003)
        sample = passive().robot.sample

        def arm():
            s = sample()
            s.require_ready = Mock()
            return s

        robot = SimpleNamespace(sample=arm, preflight=arm, stop=Mock())
        port = JakaController(calibration, robot, driver, Mock(), self.stop, self.path, live=True)
        port.wrench_of = Mock(return_value=np.zeros(6))
        return port

    def start_dm(self, initial=None, *, clearance=False, allow_held_start=False):
        self.initial = initial or decode_status(1, 1, 1000, 1000)

        def sample():
            self.link.alive.value = self.link.telemetry.value = time.monotonic()
            return self.initial

        def move(count, guard):
            guard()
            target = dm_opening(count)
            self.initial = decode_status(1, 1, target, target)

        self.device.read.side_effect = sample
        self.device.prepare.side_effect = lambda guard: guard()
        self.device.move.side_effect = move
        self.device.cfg = DM_CAL.hand
        self.device.register.side_effect = {FORCE: DM_CAL.hand.force, SPEED: DM_CAL.hand.speed}.__getitem__
        self.device.adopt_hold.side_effect = lambda *a: DMTacG.adopt_hold(self.device, *a)
        self.device.verify_hold.side_effect = lambda *a, **kw: DMTacG.verify_hold(self.device, *a, **kw)
        return self.start(clearance=clearance, calibration=DM_CAL, allow_held_start=allow_held_start)


class VirtualContact:
    """Numerical feedback fixture. No SDK, serial or motion environment."""
    def __init__(self, floor=4.):
        self.m = deepcopy(CAL.cfg["motion"])
        self.dt = self.m["period_s"]  # 125 Hz by default. JAKA_SERVO_HZ=20 reruns the slow profile.
        self.reference = np.zeros(6)
        self.offset = np.array([0., 0., 40.])
        self.pose = np.diag([1., -1., -1., 1.])
        self.pose[:3, 3] = [0, .4, .141]
        self.t, self.floor = 0., floor

    def tcp(self):
        return active_pose(self.pose, self.offset)

    def action(self, **kwargs):
        return nullcontext()

    def read(self):
        position = self.pose[:3, 3].copy()
        w = np.zeros(6)
        if self.tcp()[2, 3]*1000 <= 100-self.floor:
            w[2] = 2.
        return dict(time_s=self.t, tcp_pos_m=position, target_m=position,
                    tcp_quat_wxyz=np.array([0., 1., 0., 0.]), target_rotation=self.pose[:3, :3],
                    wrench_world=w, limited=False)

    def increment(self, dx, dr, gap_mm=None):
        self.t += self.dt
        self.pose[:3, 3] += np.asarray(dx)/1000
        return self.read()
