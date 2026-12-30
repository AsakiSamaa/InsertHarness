"""Offline geometry only. No station session, force controller or API calls."""

from unittest.mock import Mock

import cv2
import numpy as np
import pytest
from src.vision.bbox import peg_support
from src.vision.circle_fit import _fit, measure_joint, project_box
from test_jaka_coarse import scene
from test_jaka_structured import pair

from tools.vision.vision_evidence import coarse_detect, measure_feature


def test_stereo_needs_no_raw_depth_or_model():
    frames = pair()
    for f in frames.values():
        f["measured_depth_m"].fill(0)
    model = Mock(side_effect=AssertionError("unneeded completion"))
    peg, hole = coarse_detect(frames, on_missing_depth=model)
    model.assert_not_called()
    for obj, target, feature, xyz in (
        (peg, "peg", "top_face", [-55, 400, 80]),
        (hole, "hole", "rim", [65, 400, 50]),
    ):
        assert obj["target"] == target and obj["source"] == "stereo_rgb"
        result = measure_feature(frames, obj, feature)
        assert result["source"] == "stereo_rgb"
        assert result["difference_mm"] is None  # Shared plane cannot verify Z twice.
        assert np.isfinite(result["confidence"]["joint_rms_mm"])
        assert all(v["height_mad_mm"] is None for v in result["views"].values())
        np.testing.assert_allclose(result["center_mm"], xyz, atol=1)
    top = measure_feature(frames, peg, "top_face_and_support")
    assert top["center_mm"] is not None and "support_z_mm" not in top


def test_flat_second_view_and_zero_baseline_return_monocular_evidence():
    frames = pair()
    peg = coarse_detect(frames, ["peg"])[0]
    frames["wrist"]["rgb"].fill(0)
    result = measure_feature(frames, peg, "top_face")
    assert set(result["views"]) == {"external"} and result["source"] == "raw"
    raw = frames["external"]
    raw["measured_depth_m"].fill(0)
    report = measure_joint({"external": raw, "wrist": raw}, {k: peg["boxes"]["external"] for k in frames}, "peg")
    assert report["center_mm"] is None and report["issues"]


def test_sparse_arc_and_radius_change_are_measurements():
    # Five samples on a partial arc, radius twice the seed.
    phi = np.linspace(-1, 1, 5)
    xy = np.column_stack([np.cos(phi), np.sin(phi)]) * 6
    _, radius, _, count, coverage = _fit(xy, np.array([0.0, 0.0]), 3.0)
    assert count == 5 and coverage < 9 and radius == pytest.approx(6)
    noisy = xy * np.array([1.0, 1.7, 0.6, 1.8, 1.0])[:, None]
    assert _fit(noisy, np.zeros(2), 6)[2] > 0.75
    with pytest.raises(ValueError, match="degenerate"):
        _fit(np.ones((3, 2)), np.zeros(2), 6)


def test_sparse_support_reports_actual_extent_and_dispersion():
    frame = scene()
    frame["measured_depth_m"][:] = 0
    frame["measured_depth_m"][120, 200:205] = 0.55
    support = peg_support(frame, [0.0, 0.0, 100.0], 12.0)
    assert support["support_pixels"] == 5 and support["support_z_mm"] == pytest.approx(50)
    assert support["support_nearest_mm"] < 2.5 * 12


def test_local_height_can_override_polarity_and_small_caps_are_ranked():
    frame = scene()
    frame["rgb"] = 255 - frame["rgb"]
    peg, hole = coarse_detect({"external": frame})
    assert peg["target"] == "peg" and peg["views"]["external"]["center_px"] == [80.0, 120.0]
    assert hole["target"] == "hole" and hole["views"]["external"]["center_px"] == [280.0, 120.0]
    frame["rgb"].fill(103)
    cv2.circle(frame["rgb"], (80, 120), 4, (109,) * 3, -1)
    assert any(i["boxes"]["external"][2] - i["boxes"]["external"][0] < 11 for i in coarse_detect({"external": frame}))


def test_recorded_pair_measures_each_face_once(monkeypatch):
    from offline.replay_structured import replay

    monkeypatch.setenv("ALLOW_MOTION", "0")
    result = replay(measure=True)
    assert result["hardware_calls"] == result["cloud_calls"] == 0
    for row in result["pairs"]:
        for fit in row["fitted"] + list(row["manual"].values()):
            assert fit["method"] == "joint_circle" and not fit["issues"]
    first, second = result["pairs"]
    for a, b in zip(first["fitted"], second["fitted"]):
        assert a["label"] == b["label"]
        # Regression on two static frames only. This is not a runtime gate or an accuracy claim.
        expected = {"peg": 0.0314, "hole": 0.1025}[a["label"]]
        drift = np.linalg.norm(np.subtract(a["center_mm"], b["center_mm"]))
        assert drift == pytest.approx(expected, abs=0.02)


def test_cap_verification_radius_hint_does_not_force_the_predicted_depth():
    frames = pair(shift=0.12)
    for frame in frames.values():
        frame["rgb"][frame["rgb"] == 224] = 128
    # The observed cap is at Z = 80 mm, but the initial ROI assumes Z = 75 mm.
    boxes = {k: project_box(f, np.array([65.0, 400.0, 75.0]), 11.0) for k, f in frames.items()}
    item = {"target": "peg", "boxes": boxes}
    fit = measure_feature(frames, item, "top_face", radius_hint_mm=11.0)
    assert fit["confidence"]["radius_hint_mm"] == 11.0
    assert fit["center_mm"][2] == pytest.approx(80.0, abs=1)
    assert fit["radius_mm"] != 11.0
    assert "radius_hint_mm" not in measure_feature(frames, item, "top_face")["confidence"]
