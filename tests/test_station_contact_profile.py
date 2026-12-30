"""Offline checks of the insertion profile shared by the station and simulation."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from simulation.controller import Controller
from src.calibration.calibration import apply_motion_profile, load_calibration
from src.control.primitives import MotionStop
from src.safety.station import insertion_issues
from src.safety.table_guard import guard_wrench


PROFILE = Path(__file__).resolve().parents[1] / "config/jaka.peg.local.json"


def resolve(settings, **overrides):
    options = json.loads(PROFILE.read_text())
    options.update(insertion_motion=settings, **overrides)
    motion = yaml.safe_load((PROFILE.parent / options["station"]).read_text())["motion"]
    apply_motion_profile(motion, options, motion_profile="insertion")
    return motion


def test_installed_profile_matches_simulation_and_keeps_legacy_limits():
    station = load_calibration(PROFILE, motion_profile="insertion").cfg["motion"]
    simulated = Controller(SimpleNamespace(period_s=.008, engine="jaka")).m
    for motion in (station, simulated):
        assert not insertion_issues(motion)
        assert motion["free_stop_N"] == 10.
        assert motion["contact_stop_N"] == motion["force_stop_N"] == 80.
        assert motion["moment_stop_Nm"] == 8.
        assert motion["contact_limits"] == dict(force_N=50., lateral_N=30., moment_Nm=5.)
        limits = motion["unload_limits"]
        assert (limits["free_force_N"], limits["free_moment_Nm"]) == (5., 1.)
        assert (limits["residual_force_N"], limits["residual_moment_Nm"]) == (10., 2.5)
        assert "force_ceiling_N" not in motion

    legacy = load_calibration(PROFILE, motion_profile="legacy").cfg["motion"]
    assert legacy["free_stop_N"] == legacy["contact_stop_N"] == legacy["force_stop_N"] == 10.
    assert legacy["moment_stop_Nm"] == 8.
    assert not {"contact_limits", "unload_limits", "force_ceiling_N"} & legacy.keys()


@pytest.mark.parametrize("contact,axis,threshold", [(False, 2, 10.), (True, 2, 80.),
                                                   (False, 4, 8.), (True, 4, 8.)])
def test_physical_guard_checks_both_compensated_and_tared_values(contact, axis, threshold):
    motion = resolve(dict(force_stop_N=80., contact_stop_N=80.))
    wrench = np.zeros(6)
    wrench[axis] = -threshold
    guard_wrench(motion, .999 * wrench, None, contact)
    for value, reference in ((wrench, None), (wrench, wrench), (wrench / 2, -wrench / 2)):
        with pytest.raises(MotionStop, match="hard stop"):
            guard_wrench(motion, value, reference, contact)


def test_conservative_actions_keep_the_free_stop_during_contact():
    motion = resolve(dict(force_stop_N=80., contact_stop_N=80.))
    wrench = np.array([6., 8., 0., 0., 0., 0.])
    guard_wrench(motion, wrench, None, True)
    with pytest.raises(MotionStop, match="hard stop"):
        guard_wrench(motion, wrench, None, True, conservative=True)


@pytest.mark.parametrize("settings", [{}, {"force_stop_N": 80.}, {"contact_stop_N": 80.}])
def test_both_insertion_stops_must_explicitly_allow_a_higher_contact_limit(settings):
    motion = resolve(settings, force_stop_N=8., free_stop_N=7., contact_stop_N=10.)
    assert motion["free_stop_N"] == 7.
    assert motion["contact_stop_N"] == 8.
    assert motion["contact_limits"] == dict(force_N=10., lateral_N=5., moment_Nm=2.)
    limits = motion["unload_limits"]
    assert (limits["free_force_N"], limits["free_moment_Nm"]) == (.35, .04)
    assert (limits["residual_force_N"], limits["residual_moment_Nm"]) == (2., .75)


def test_legacy_phase_caps_can_only_tighten_the_resolved_limits():
    old = {"global": 200., "seek": 50., "spiral": 50., "feed": 10.}
    motion = resolve(dict(force_ceiling_N=old))
    assert "force_ceiling_N" not in motion
    assert motion["free_stop_N"] == motion["contact_stop_N"] == motion["contact_limits"]["force_N"] == 10.
    old.update({"global": 7., "spiral": 3.})
    motion = resolve(dict(force_stop_N=80., contact_stop_N=80., force_ceiling_N=old,
                          contact_limits={"force_N": 50.}))
    assert motion["force_stop_N"] == motion["free_stop_N"] == motion["contact_stop_N"] == 7.
    assert motion["contact_limits"]["force_N"] == 3.
    assert resolve(dict(force_ceiling_N=old, contact_limits={"force_N": 2.}))["contact_limits"]["force_N"] == 2.


def test_inherited_phase_limits_still_apply_after_migration():
    options = json.loads(PROFILE.read_text())
    motion = yaml.safe_load((PROFILE.parent / options["station"]).read_text())["motion"]
    motion["force_ceiling_N"] = {"global": 7., "seek": 5., "feed": 6., "spiral": 6.}
    options["insertion_motion"]["force_ceiling_N"] = {"global": 80., "seek": 7., "feed": 6., "spiral": 4.}
    apply_motion_profile(motion, options, motion_profile="insertion")
    assert "force_ceiling_N" not in motion
    assert motion["contact_stop_N"] == motion["free_stop_N"] == 7.
    assert motion["contact_limits"]["force_N"] == 4.


@pytest.mark.parametrize("field", ["force_stop_N", "contact_stop_N"])
@pytest.mark.parametrize("value", [True, 0., -1., float("nan"), float("inf"), 80.01])
def test_invalid_insertion_hard_stop_rejected(field, value):
    with pytest.raises(ValueError, match="insertion_motion." + field):
        resolve({field: value})


@pytest.mark.parametrize("field", ["force_stop_N", "free_stop_N", "contact_stop_N"])
def test_top_level_cannot_enable_a_higher_stop(field):
    with pytest.raises(ValueError, match=field):
        resolve({}, **{field: 80.})


@pytest.mark.parametrize("ceiling", [None, {"global": 7.}, {"global": 8., "seek": True, "feed": 9., "spiral": 7.},
                                     {"global": 8., "seek": 2., "feed": float("nan"), "spiral": 7.}])
def test_malformed_legacy_caps_fail_closed(ceiling):
    with pytest.raises(ValueError, match="force_ceiling_N"):
        resolve(dict(force_ceiling_N=ceiling))


def test_contact_readiness_checks_the_resolved_limits():
    motion = resolve(dict(force_stop_N=80., contact_stop_N=80.))
    assert not insertion_issues(motion)
    for patch in (dict(motion_profile="legacy"), dict(force_stop_N=81.), dict(free_stop_N=11.),
                  dict(contact_stop_N=81.), dict(contact_stop_N=True)):
        assert insertion_issues(dict(motion, **patch))
