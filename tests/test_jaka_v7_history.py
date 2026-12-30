"""Only explicit TCP selections replace a measured reference and its contact history."""

from unittest.mock import patch

import numpy as np
import pytest
from src.vision.inhand import TipFit
from test_jaka_structured import isolate, station  # noqa: F401
from test_jaka_visual_stages import _simulate_closure


def _refresh(b, length):
    tip = b.p.pose[:3, 3] * 1000 - [0, 0, length] if length is not None else None
    fit = TipFit(tip, np.array([0., 0., -1.]), .1, 22., 40, "lower_edge" if tip is not None else None)
    with patch("skills.pickup.fit_shaft", return_value=fit):
        return b.v.query("check_alignment", {"mode": "refresh"})


def test_disagreement_is_a_measurement_not_an_activation_decision(station):
    b = station
    b.measure("peg", "top_face")
    _simulate_closure(b)
    jaw = b.p.pose[:3, 3] * 1000
    fits = [TipFit(jaw - [0, 0, length], np.array([0., 0., -1.]), .1, 22., 40, "lower_edge")
            for length in (35, 55)]
    with patch("skills.pickup.fit_shaft", side_effect=fits):
        receipt = b.send(dict(skill="measure_tip"))["last_result"]
    data = receipt["data"]
    assert data["fit"]["difference_mm"] == pytest.approx(20)
    assert data["fit"]["status"] == "measured" and "accepted" not in data["fit"]
    assert data["candidate_id"] == receipt["result_id"] and b.p.offset is None
    np.testing.assert_allclose(np.array(data["base_T_tip"])[:3, 3] * 1000, jaw - [0, 0, 45])
    np.testing.assert_allclose(np.array(data["base_T_jaw"]) @ data["jaw_T_tip"], data["base_T_tip"])


@pytest.fixture
def measured(station):  # noqa: F811
    b = station
    b.measure("peg", "top_face")
    _simulate_closure(b)
    tip = _refresh(b, 40)
    assert tip["data"]["fit"]["status"] == "measured"
    assert b.p.offset is None
    b.v.query("set_tcp", {"measurement_id": tip["result_id"]})
    b.p.reference = np.arange(6.) / 20
    b.p.tare_info = dict(time_s=3.0, holding=True, hand_to_tip_mm=b.p.offset.copy())
    b.s.possible_contact = True
    b.s.contact_log.state = dict(revision=3)
    b.s.contact_log.response = dict(previous_insertion={"actual_depth_mm": 0.03})
    b.s.contact_log.history.append(dict(id=3, delta_Fx_N=0.25))
    b.s.contact_log.revision = 3
    b.v.history_ref = "current-contact-3"
    b.v.target_depth = 8.0
    b.h.datum = dict(jaw_mm=np.array([0., 0., 10.]), rotation=np.eye(3))
    return b


def _inspect(b, rid):
    fields = ["grasp", "previous_alignment_id", "active_tcp", "calibration", "measurements",
              "tare", "contact", "depths"]
    return b.v.query("inspect", dict(result_id=rid, fields=fields))["data"]


def test_measurement_does_not_replace_active_reference_or_history(measured):
    b = measured
    initial = b.v.previous_alignment_id
    old_reference, old_grasp = b.p.reference, b.v.grasp
    old_tip = b.v.active_tcp()
    missing = _refresh(b, None)
    assert missing["status"] == "partial" and missing["data"]["fit"]["hand_to_tip_mm"] is None
    assert missing["data"]["candidate_id"] is None and b.v.latest_tip_id is None
    assert b.v.grasp is old_grasp and b.v.active_tcp() == old_tip
    unchanged = _refresh(b, 40)
    selected = b.v.query("set_tcp", {"measurement_id": unchanged["result_id"]})
    assert not selected["data"]["changed"]
    assert b.p.reference is old_reference and b.s.contact_log.state == {"revision": 3}
    assert b.v.history_ref == "current-contact-3" and b.v.target_depth == 8.0
    assert b.h.datum is not None
    prior = b.v.active_tcp()
    replacement = _refresh(b, 46)
    assert replacement["data"]["fit"]["status"] == "measured"
    assert b.v.active_tcp() == prior and b.p.reference is old_reference
    assert b.v.previous_alignment_id == initial
    with patch("skills.pickup.fit_shaft", side_effect=AssertionError("refitting stored measurement")):
        selected = b.v.query("set_tcp", {"measurement_id": replacement["result_id"]})
    assert selected["data"]["changed"]
    new_key = b.v.tcp_key()
    assert b.p.offset != pytest.approx(old_tip["hand_to_tip_mm"])
    assert b.p.reference is b.p.tare_info is b.s.contact_log.state is b.v.history_ref is b.v.target_depth is None
    assert b.h.datum is None
    assert b.s.possible_contact
    rid = selected["data"]["previous_alignment_id"]
    assert rid == b.v.state()["previous_alignment_id"]
    record = _inspect(b, rid)
    assert record["historical_only"]
    data = record["data"]
    assert data["previous_alignment_id"] == initial
    assert data["grasp"]["grasp_id"] == old_grasp["grasp_id"]
    assert data["calibration"] == b.v.calibration
    assert data["measurements"]["peg"]["radius_mm"] > 0
    assert data["active_tcp"]["hand_to_tip_mm"] == pytest.approx(old_tip["hand_to_tip_mm"])
    assert data["tare"]["reference_N_Nm"] == pytest.approx(old_reference)
    assert data["contact"]["history_ref"] == "current-contact-3"
    assert data["contact"]["history"] == [dict(id=3, delta_Fx_N=0.25)]
    assert data["depths"]["target_insert_depth_mm"] == 8.0
    assert data["depths"]["rim_datum"]["jaw_mm"] == [0., 0., 10.]
    assert b.v.tcp_key() == new_key and b.p.reference is None
    assert b.s.contact_log.state is None and b.v.history_ref is None
    with pytest.raises(ValueError, match="unknown_tip_measurement"):
        b.v.query("set_tcp", {"measurement_id": rid})


@pytest.mark.parametrize("change", ["calibration", "tool", "grip"])
def test_invalidated_reference_never_restored_on_capture_failure(measured, change):
    b = measured
    old = b.v.active_tcp()["measurement_id"]
    sync = b.h.sync

    def disconnected():
        if change == "calibration":
            b.s.cameras.eyes["wrist"].sha256 = "new"
        elif change == "tool":
            b.p.tip = b.p.tip.copy()
            b.p.tip[2, 3] += 0.01
        else:
            b.h.sync = lambda: dict(sync(), holding=False)
        raise OSError("missing camera")

    b.s.cameras.capture.side_effect = disconnected
    result = b.send(dict(skill="check_alignment", mode="refresh"))
    assert result["last_result"]["status"] == "failed"
    assert result["state"]["latest_tip_id"] is None
    with pytest.raises(ValueError, match="unknown_tip_measurement"):
        b.v.query("set_tcp", {"measurement_id": old})
    assert b.v.grasp is b.p.reference is b.p.tare_info is b.p.offset is b.s.tip_report is None
    assert b.h.prior is b.s.contact_log.state is None


@pytest.mark.parametrize("installed", [False, True])
def test_interrupted_update_never_mixes_new_offset_with_old_tare(measured, installed):
    b = measured
    old_tip, old_reference = b.v.active_tcp(), b.p.reference

    def fail_install(lever):
        if installed:
            b.p.offset = lever
        raise OSError("install error")

    with patch.object(b.h, "_set_tip", side_effect=fail_install), pytest.raises(OSError, match="install error"):
        tip = _refresh(b, 45)
        b.v.query("set_tcp", {"measurement_id": tip["result_id"]})
    archive = _inspect(b, b.v.previous_alignment_id)["data"]
    assert archive["active_tcp"]["obs_id"] == old_tip["obs_id"]
    if installed:
        assert b.p.offset is b.p.reference is b.s.tip_report is b.s.contact_log.state is None
    else:
        assert b.p.reference is old_reference and b.v.active_tcp() == old_tip
        assert b.s.contact_log.state == {"revision": 3}
