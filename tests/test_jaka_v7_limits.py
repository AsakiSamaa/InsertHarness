"""Separate task-level ceilings, contact detection, force regulation and recorded motion."""
from pathlib import Path

import numpy as np
import pytest
from src.control.primitives import ContactPrimitives, MotionStop
from test_jaka_seek_v5 import held, seek, station  # noqa: F401
from test_jaka_structured import isolate  # noqa: F401

from src.calibration.calibration import load_calibration
from src.safety.table_guard import guard_wrench


@pytest.fixture
def motion_config():
    path = Path(__file__).resolve().parents[1] / "config/jaka.peg.local.json"
    return load_calibration(path, motion_profile="insertion").cfg["motion"]


def test_hard_guards_use_separate_free_and_contact_stops(motion_config):
    m = motion_config
    assert "force_ceiling_N" not in m
    assert m["force_stop_N"] == m["contact_stop_N"] == 80. and m["free_stop_N"] == 10.
    assert m["moment_stop_Nm"] == 8.
    for contact in (False, True):
        for i, v in [(0, 80. if contact else 10.), (4, -8.)]:
            w = np.zeros(6)
            w[i] = v
            with pytest.raises(MotionStop):
                guard_wrench(m, w, None, contact)
            with pytest.raises(MotionStop):
                guard_wrench(m, w / 2, -w / 2, contact)


@pytest.mark.parametrize("phase", ["seek", "feed", "spiral"])
def test_one_local_envelope_for_all_contact_phases(motion_config, phase):
    c = ContactPrimitives(None, None, limits=motion_config["contact_limits"])
    c.phase = phase
    for dx, dz, moment, expected in [
        (30, 40, 5., None), (30, 45, 0., "force_limit"),
        (31, 0, 0., "lateral_limit"), (0, 20, 5.01, "moment_limit"),
        (0, 31, 0., None),
    ]:
        wrench = np.array([dx, 0., dz, 0., moment, 0.])
        for axis in (None, np.array([1., 0., 0.]), np.array([0., 0., -1.])):
            abort = c.excess(wrench, axis)
            assert (abort.info["reason"] if abort else None) == expected


@pytest.mark.parametrize("axis,sign,amp,correct", [("ry_mrad", "+ry", 1., 2.), ("x_mm", "-x", .02, .04)])
def test_structured_probe_then_correct(held, motion_config, axis, sign, amp, correct):
    b, arm = held
    for k in ("probe_rcm", "contact_limits", "moment_stop_Nm"):
        b.p.m[k] = motion_config[k]
    b.s.slow_rcm_sampling = True
    touch = seek(b, 3.)
    assert touch["peak_axial_N"] < 50
    u = touch["unload"]
    assert u["commanded_mm"] == pytest.approx(touch["unloaded_mm"])
    assert u["measured_retreat_mm"] == pytest.approx(u["after_tcp_base_mm"][2] - u["before_tcp_base_mm"][2])
    probed = b.send(dict(skill="probe_contact", axis=axis))
    assert "unload" in probed["last_result"]["data"]
    assert [r["commanded"] for r in probed["contact_evidence"]["probe"]["legs"]] == pytest.approx([amp, -amp])
    result = b.send(dict(skill="apply_correction", direction=sign))
    assert result["contact_evidence"]["executed"]
    cycle = b.ep.objective.cycle
    assert (cycle.amount, cycle.settle_min_s, cycle.settle_max_s) == (correct, .5, 1.5)


def test_distinct_amplitude_settings_reach_controller(held, motion_config):
    b, arm = held
    b.p.m["probe_rcm"] = dict(motion_config["probe_rcm"], probe_mrad=.9, correction_mrad=1.2)
    seek(b, 3.)
    b.send(dict(skill="probe_contact", axis="ry_mrad"))
    assert b.ep.objective.cycle.amount == .9
    b.send(dict(skill="apply_correction", direction="+ry"))
    assert b.ep.objective.cycle.amount == 1.2
