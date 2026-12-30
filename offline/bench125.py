"""125 Hz wall-clock check. Offline by default. Never loads the SDK or drives devices.

By default a mock socket repeats one stationary capture at a nominal 212 replies/s.
--station-read-only uses only the configured 10004 data_request status channel.
Times include decoding, the actual passive receive/read callbacks, FK, wrench,
one-step IK and host pacing. Only the read-only option includes the real network.
Both exclude SDK send time, live actuation checks, file writes, vision and contact policy.
Virtual issues are timestamps, not commands. This is not a real-time guarantee.
"""
import argparse
from contextlib import closing, nullcontext
import json
import os
from pathlib import Path
from threading import Event
from time import monotonic
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from src.control.jaka import servo_goal
from src.drivers.dm_tac_g import decode_status
from src.drivers.hardware import JakaRobot, require_route
from src.drivers.native_sdk import NativeRC
from src.drivers.status_10004 import Latest10004

from src.calibration.calibration import load_calibration
from src.control.controller import JakaController

ROOT = Path(__file__).resolve().parents[1]


class FakeSocket:
    def __init__(self, hz):
        self.raw = (ROOT / "tests/data/jaka10004.zlib").read_bytes()
        self.dt = 1 / hz
        self.next_reply = None
        self.requests = 0
        self.stamps = []
        self.closed = Event()

    def settimeout(self, seconds):
        pass

    def sendall(self, data):
        if data != b'{"cmdName":"data_request"}':
            raise AssertionError("unexpected request")
        if self.requests != len(self.stamps):
            raise AssertionError("request outstanding")
        self.requests += 1
        now = monotonic()
        # Schedule a reply on the next grid slot, without replaying missed slots.
        if self.next_reply is None:
            self.next_reply = now
        self.next_reply += self.dt
        if self.next_reply < now:
            self.next_reply += (int((now - self.next_reply) / self.dt) + 1) * self.dt

    def recv(self, size):
        if self.requests != len(self.stamps) + 1:
            raise AssertionError("no pending request")
        if self.closed.wait(self.next_reply - monotonic()):
            return b""
        self.stamps.append(monotonic())
        return self.raw

    def close(self):
        self.closed.set()

    def shutdown(self, how):
        self.close()


def summary(seconds):
    ms = np.asarray(seconds) * 1000
    return {k: round(float(v), 3) for k, v in zip(
        ("p50", "p95", "p99", "max"), np.percentile(ms, [50, 95, 99, 100]))}


def run(ticks, hz, station_read_only=False):
    if os.environ.get("ALLOW_MOTION", "0") != "0":
        raise RuntimeError("Run only with ALLOW_MOTION=0")
    if ticks < 2 or not np.isfinite(hz) or hz <= 0:
        raise ValueError("Need at least two ticks and a positive finite reply rate")
    with patch.dict(os.environ, ALLOW_MOTION="0", JAKA_SERVO_HZ="125"):
        cal = load_calibration(ROOT / "config/jaka.peg.local.json")
    # The constructors would load a native library or log in. Use only snapshot getters.
    robot = JakaRobot.__new__(JakaRobot)
    rc = robot.rc = NativeRC.__new__(NativeRC)
    rc.primary_10004 = True
    stamps, joints = [], []
    def record(name, row):
        stamps.append(row["time_s"])
        joints.append(tuple(row["q"]))

    if station_read_only:
        ip = cal.station.robot_ip
        require_route(ip, cal.station.robot_interface)
        socket_context = nullcontext()
    else:
        ip = "offline"
        sock = FakeSocket(hz)
        socket_context = patch("socket.create_connection", return_value=sock)
    rec = SimpleNamespace(_append=record, event=lambda row: None)
    hand = SimpleNamespace(snapshot=lambda: dict(decode_status(1, 1, 1000, 1000), status_time=monotonic()))
    p = JakaController(cal, robot, hand, rec, None, None, live=False)
    sup = p.supervisor
    with socket_context as connect:
        with closing(Latest10004(ip, derive=p.receive)) as stream:
            rc._status_stream = stream
            p.read()
            for _ in range(ticks):
                goal = servo_goal(p.pose, (0, 0, -p.dt), (0, 0, 0))
                p.solve_servo_step(goal)
                sup.pace()
                issued = p.now()
                sup.sent(issued, p.stamp)
                sup.wait_next(issued, 0.)
                p.read()
                if p.stamp <= issued:
                    raise AssertionError("expected a newly received packet")
        if not station_read_only:
            connect.assert_called_once_with(("offline", 10004), timeout=.2)
    issued, _, ages = np.array(sup.timing).T
    gaps = np.diff(issued)
    duration = stamps[-1] - stamps[0]
    changes = sum(x != y for x, y in zip(joints, joints[1:]))
    return dict(synthetic=not station_read_only, actual_commands=0,
                nominal_reply_hz=None if station_read_only else hz, requests=None if station_read_only else sock.requests,
                joint_change_hz=round(changes / duration, 2), raw_change_hz=round(p.raw_updates / duration, 2),
                packets=len(stamps), receive_hz=round((len(stamps)-1)/duration, 2),
                packet_interval_ms=summary(np.diff(stamps)), virtual_issues=len(issued),
                virtual_hz=round(1 / gaps.mean(), 2), virtual_interval_ms=summary(gaps),
                intervals_ge_2ticks=int((gaps >= 2*p.dt).sum()), age_at_virtual_issue_ms=summary(ages),
                ages_over_2ticks=int((ages > 2*p.dt).sum()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ticks", type=int, default=500)
    parser.add_argument("--reply-hz", type=float, default=212.)
    parser.add_argument("--station-read-only", action="store_true",
                        help="Use the configured station's real status socket. No motion or SDK login.")
    args = parser.parse_args()
    print(json.dumps(run(args.ticks, args.reply_hz, args.station_read_only), indent=2))
