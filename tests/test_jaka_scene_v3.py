"""Structured selection and verification lifetimes, using the offline paired camera fixture."""

import numpy as np
import pytest
import test_jaka_active_contact as contact
import test_jaka_structured as scene

from harness.decisions import measured

station, isolate, seated = scene.station, scene.isolate, contact.seated


@pytest.fixture
def bore(station):
    b = station
    # Fill the synthetic 50 mm rim's empty pixels with the optical Z of a 35 mm floor.
    for f in b.scene.values():
        pose = f["T_world_camera"]
        y, x = np.nonzero(f["measured_depth_m"] == 0)
        rays = pose[:3, :3] @ np.linalg.solve(f["K"], np.vstack([x, y, np.ones_like(y)]))
        f["measured_depth_m"][y, x] = (0.035 - pose[2, 3]) / rays[2]
    b.send(dict(skill="locate"))
    measured = b.measure("hole", "rim")["last_result"]
    b.send(dict(skill="select_hole", measurement_id=measured["result_id"]))
    rim = measured["data"]
    b.optical = dict(skill="locate", feature="depth", obs_id=rim["obs_id"], id=rim["id"])
    b.depth = b.send(b.optical)["last_result"]
    assert b.depth["data"]["hole_depth_mm"] == pytest.approx(15, abs=0.01)
    return b


def test_other_features_do_not_erase_hole_depth(bore):
    b = bore
    depth = b.h.depth_report
    for kind, feature in (("peg", "top_face"), ("peg", "support"), ("hole", "rim")):
        state = b.measure(kind, feature)["state"]
        assert b.h.depth_report is depth and state["depths"]["hole_depth_mm"] == depth["depth_mm"]
        confidence = state["measurements"][kind]["confidence"]
        x, y = (v["center_mm"][:2] for v in confidence["views"].values())
        assert confidence["xy_difference_mm"] == pytest.approx(np.linalg.norm(np.subtract(x, y)))


@pytest.mark.parametrize("missing_depth", [False, True])
def test_new_hole_replaces_geometry_without_inheriting_depth(bore, missing_depth):
    b = bore
    b.scene = scene.pair(board=-0.02)
    if missing_depth:
        for f in b.scene.values():
            f["measured_depth_m"][:] = 0
    b.send(dict(skill="locate"))
    result = b.measure("hole", "rim")
    assert b.h.depth_report is not None
    b.send(dict(skill="select_hole", measurement_id=result["last_result"]["result_id"]))
    assert b.h.depth_report is None
    assert measured(b.h, "hole")[0] == pytest.approx(45, abs=0.3)
    assert result["last_result"]["data"]["source"] == "stereo_rgb"
    if missing_depth:
        assert all(v["measured_pixels"] == 0 for v in result["last_result"]["data"]["views"].values())
    old = b.send(dict(skill="inspect", result_id=b.depth["result_id"], fields=["hole_depth_mm"]))
    assert old["last_result"]["data"]["historical_only"]
    assert old["last_result"]["data"]["data"]["hole_depth_mm"] == pytest.approx(15, abs=0.01)
    assert b.h.depth_report is None


def test_frozen_contact_rejects_rebinding_but_keeps_observations_readable(seated):
    b = seated
    before = b.h.geometry["hole"]
    b.scene = scene.pair(board=-0.02)
    b.send(dict(skill="locate"))
    latest = b.measure("hole", "rim")
    assert latest["last_result"]["data"]["center_mm"][0] == pytest.approx(45, abs=0.3)
    assert b.h.geometry["hole"] is before
    assert latest["contact_evidence"]["revision"] == 1


def test_verify_survives_new_frame_but_not_loss_of_grasp(seated):
    b = seated
    result = b.send(dict(skill="check_alignment", mode="verify"))
    assert result["event"] == "insertion_observed"
    b.send(dict(skill="locate"))
    current = b.s.report(dict(status="done"))
    assert current["success"] is None
    assert current["evaluation"]["last_observation"]["result_id"] == result["last_result"]["result_id"]
    b.held_sample.update(holding=False, hand=dict(b.held_sample["hand"], dm_grasp=3))
    b.send(dict(skill="locate"))
    assert b.s.report(dict(status="done"))["evaluation"]["last_observation"] is None
