"""125 Hz structured contact replay, with simulated time and a virtual held peg."""
from unittest.mock import patch

import numpy as np
import pytest
from src.control.primitives import Compliance, ContactPrimitives
from scipy.spatial.transform import Rotation
from test_jaka_seek_v5 import held, seek, station  # noqa: F401

from skills.decision_contact import _end
from tools.contact.rotation_window import plateau_size


@pytest.fixture
def fast(held):  # noqa: F811
    b, arm = held
    b.p.dt = arm.dt = b.p.m["period_s"] = .008
    b.s.slow_rcm_sampling = True
    b.p.m["status_10004"] = True
    with patch("src.drivers.status_10004.Status10004.start") as secondary:
        yield b, arm
        secondary.assert_not_called()


def test_plateau_is_timed_and_never_reconstructed_from_a_short_burst():
    r = Rotation.identity()
    rows = [(t * .008, np.zeros(3), r, np.zeros(6)) for t in range(100)]
    assert plateau_size(rows) == 51
    assert not _end(rows[:10])["stable"]
    assert _end(rows)["stable"]
    assert _end(rows[::2])["stable"]
    # Simulated gap is not evidence for a stationary endpoint.
    assert not _end(rows[:70] + rows[85:])["stable"]


def test_seek_preserves_speed_then_stops_in_place(fast, monkeypatch):
    b, arm = fast
    dx = []
    move = arm.increment

    def record(step, *args, **kwargs):
        dx.append(step[2])
        return move(step, *args, **kwargs)

    monkeypatch.setattr(arm, "increment", record)
    data = seek(b, 3, direction=[0, 0, -2])
    assert data["result"] == "contact"
    assert data["travel_mm"] == pytest.approx(2., abs=arm.dt + 1e-8)
    assert min(dx) == pytest.approx(-arm.dt)
    assert max(dx) == 0
    assert sum(i for i in dx if i > 0) == pytest.approx(data["unloaded_mm"])
    assert "status_10004" not in data
    assert len(b.h.contact_samples) >= 250
    assert data["peak_axial_N"] == pytest.approx(2.)


def test_125hz_free_seek_uses_the_whole_stroke(fast):
    b, arm = fast
    arm.floor = 30.
    start = arm.t
    data = seek(b, 6)
    assert data["result"] == "no_contact" and data["travel_mm"] == pytest.approx(6)
    assert 6.15 <= arm.t - start < 6.17


def test_fast_station_preserves_physical_scan_and_loaded_feed():
    # Synthetic constant axial load, above the loaded threshold but below setpoint.
    pos, t, steps = np.zeros(3), 0., []

    def read():
        return dict(time_s=t, wrench_world=np.array([0., 0., 1., 0., 0., 0.]), limited=False,
                    tcp_pos_m=pos.copy(), target_m=pos.copy(), tcp_quat_wxyz=np.array([1., 0., 0., 0.]))

    def advance(dx, dr):
        nonlocal t
        t += .008
        pos[:] += dx / 1000
        steps.append(dx)
        return read()

    ctrl = ContactPrimitives(read, advance, period_s=.008, station_rates=True)
    params = ctrl.compliance(Compliance())
    assert params.scan_mm_s == .2 and params.feed_mm_s == 1.
    ctrl.guarded_insert("-z", 2., params, "none", 4.)
    assert max(-dx[2] for dx in steps) == pytest.approx(.2 * .008)


@pytest.mark.parametrize("known", [True, False])
def test_fast_deep_jam_probe_correct_and_resume(fast, known):
    b, arm = fast
    arm.floor = 7.256
    args = {"target_depth_mm": 10.} if known else {}

    def act(skill, **kw):
        reply = b.send(dict(skill=skill, **kw))
        assert reply["event"] == "contact_feedback", reply["last_result"]
        return reply["contact_evidence"]

    first = act("act_on_contact", **args)
    assert first["stop_reason"] == ("advance_stall" if known else "quiet_stop")
    assert "options_by_hypothesis" not in first and "current_contact" in first
    assert act("probe_contact", axis="ry_mrad")["probe"]["paired"]
    report = b.s.contact_log.query("get_contact_response")["rotation_response"]
    assert report["baseline_samples"] == 51
    for leg in report["legs"]:
        assert leg["stable_start"] and leg["outbound_end"]["stable"] and leg["return_end"]["stable"]
        assert leg["turn_samples"] == 38 and leg["turn_duration_ms"] == pytest.approx(304.)
    assert act("apply_correction", direction="-ry")["executed"]
    arm.floor = 10.
    last = act("act_on_contact", state="entered")
    assert last["controller"]["resumed"]
    assert last["stop_reason"] == ("target_window" if known else "quiet_stop")
    assert "success" not in last["controller"] and last["stop_observation"]["window_samples"] > 1


def test_fast_translation_retains_signed_probe_and_correction(fast):
    b, arm = fast
    seek(b, 3)
    reply = b.send(dict(skill="probe_contact", axis="x_mm"))
    evidence = reply["contact_evidence"]["probe"]
    assert evidence["paired"]
    assert [leg["actual"] for leg in evidence["legs"]] == pytest.approx([.02, -.02])
    x_mm = np.array([s["tcp_pos_m"][0] * 1000 for s in b.h.contact_samples])
    assert np.max(abs(np.diff(x_mm))) <= .2 * arm.dt + 1.e-9
    assert b.send(dict(skill="apply_correction", direction="-x"))["contact_evidence"]["executed"]


def test_fast_stationary_tare_then_probe(held):  # noqa: F811
    from test_jaka_auto_tare_v6 import untared
    from contextlib import contextmanager
    with contextmanager(untared.__wrapped__)(held) as (b, arm, tare):
        b.p.dt = arm.dt = b.p.m["period_s"] = .008
        first = seek(b, 3)
        assert first["auto_tare"] and b.p.tare_info["samples"] >= 51
        result = b.send(dict(skill="probe_contact", axis="x_mm"))
        assert result["contact_evidence"]["probe"]["paired"]
        assert tare.call_count == 1
