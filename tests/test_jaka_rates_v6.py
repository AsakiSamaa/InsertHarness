"""Check the actual structured entry and servo increments in simulation time."""
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from src.drivers import status_10004
from test_jaka_seek_v5 import held, seek, station  # noqa: F401
from test_jaka_status10004_v6 import REPLY


@pytest.mark.parametrize("distance", [6, 13, 25])
def test_unloaded_seek_is_not_clipped_to_preload_rate(held, distance):  # noqa: F811
    b, arm = held
    arm.floor = 30
    start = arm.t
    data = seek(b, distance)
    assert data["result"] == "no_contact" and data["travel_mm"] == pytest.approx(distance)
    assert data["speed_mm_s"] == 1
    assert distance <= arm.t - start <= distance + .21


@pytest.mark.parametrize("floor,target,reason,budget", [(4, 4, "target_window", 55), (30, None, "travel_limit", 120)])
def test_feed_budget_and_rate(held, floor, target, reason, budget):  # noqa: F811
    b, arm = held
    arm.floor = floor
    args = {} if target is None else dict(target_depth_mm=target)
    reply = b.send(dict(skill="act_on_contact", **args))
    assert reply["contact_evidence"]["stop_reason"] == reason
    trace = b.h.insertion["force_trace_summary"]
    assert trace["feed_mm_s"] == 1 and trace["timeout_s"] == budget
    assert trace["elapsed_s"] < (29 if target is None else 8)
    if target is None:
        assert not b.h.insertion["success"] and trace["target_depth_mm"] is None
        assert b.h.insertion["inserted_depth"] == pytest.approx(25.)


def test_independent_rates_reuse_existing_contact_without_axial_travel(held, monkeypatch):  # noqa: F811
    b, arm = held
    b.p.m.update(seek_mm_s=.8, feed_mm_s=.7)
    move = arm.increment
    increments = []

    def measured(dx, *args, **kwargs):
        increments.append(dx[2])
        return move(dx, *args, **kwargs)

    monkeypatch.setattr(arm, "increment", measured)
    assert seek(b, 3)["result"] == "contact"
    assert increments[0] == pytest.approx(-.8 * arm.dt)
    increments.clear()
    reply = b.send(dict(skill="probe_contact", axis="x_mm"))
    assert reply["contact_evidence"]["probe"]["paired"]
    assert increments and all(dz == 0 for dz in increments)
    arm.floor = 4
    increments.clear()
    b.send(dict(skill="act_on_contact", target_depth_mm=4))
    assert increments[0] == pytest.approx(-.7 * arm.dt)


@pytest.mark.parametrize("feed", [True, False])
def test_secondary_pulse_holds_one_command_without_faking_contact(held, monkeypatch, feed):  # noqa: F811
    b, arm = held
    b.p.dt = arm.dt = .05  # The secondary stream exists only in the 20 Hz profile.
    arm.floor = 4 if feed else 30
    b.p.m.update(status_10004=True, contact_stop_N=10., moment_stop_Nm=10.)
    b.p.supervisor = SimpleNamespace(station=SimpleNamespace(robot_ip="offline"))
    b.p.wrench_of = Mock(return_value=arm.reference + np.array([0, 0, 1.1, 0, 0, 0]))
    frame, = status_10004.StatusDecoder().feed(REPLY)
    # Inject one synthetic load between the first two 10000 updates. No network or SDK.
    receiver = {}

    def start(stream):
        receiver["stream"] = stream
        return stream

    monkeypatch.setattr(status_10004.Status10004, "start", start)
    move = arm.increment
    dz = []

    def step(dx, *args, **kwargs):
        dz.append(dx[2])
        if len(dz) == 1:
            stream = receiver["stream"]
            stamp = status_10004.monotonic()
            stream._record(frame, stamp)
            stream.on_packet(frame, stamp)
        return move(dx, *args, **kwargs)

    monkeypatch.setattr(arm, "increment", step)
    if feed:
        reply = b.send(dict(skill="act_on_contact", target_depth_mm=4))
        data = reply["last_result"]["data"]
        assert reply["contact_evidence"]["stop_reason"] == "target_window"
        assert b.h.insertion["force_trace_summary"]["first_contact_mm"] == pytest.approx(4, abs=.016)
    else:
        data = seek(b, .5)
        assert data["result"] == "no_contact" and data["travel_mm"] == pytest.approx(.5)
    stats = data["status_10004"]
    assert stats["holds"] == stats["packets"] == 1 and stats["peak_axial_N"] == pytest.approx(1.1)
    assert dz[:3] == pytest.approx([-.05, 0, -.05])
    assert receiver["stream"]._stop.is_set()


def test_missing_secondary_does_not_block_main_feedback(held, monkeypatch):  # noqa: F811
    b, arm = held
    b.p.dt = arm.dt = .05  # The secondary stream exists only in the 20 Hz profile.
    b.p.m.update(status_10004=True)
    b.p.supervisor = SimpleNamespace(station=SimpleNamespace(robot_ip="offline"))

    def offline(stream):
        stream.error = OSError("offline")
        return stream

    monkeypatch.setattr(status_10004.Status10004, "start", offline)
    data = seek(b, 3)
    assert data["result"] == "contact" and data["status_10004"]["error"] == "offline"
    assert data["status_10004"]["holds"] == 0
