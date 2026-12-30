"""Pure RGB-D observations. No station, network, actuator or model is needed."""

from unittest.mock import Mock, patch

import cv2
import numpy as np
from src.vision import bbox, circle_fit

from tools.vision.vision_evidence import coarse_detect, measure_feature


def scene():
    depth = np.full((240, 360), 0.55)
    rgb = np.full((*depth.shape, 3), 180, np.uint8)
    # A bright pin on a bright surface, a dark bore on a dark fixture.
    rgb[:, 180:] = 95
    cv2.circle(rgb, (80, 120), 16, (240,) * 3, -1)
    cv2.circle(rgb, (280, 120), 16, (35,) * 3, -1)
    cv2.circle(depth, (80, 120), 16, 0.5, -1)
    cv2.circle(depth, (280, 120), 16, 0.7, -1)
    T = np.diag([1.0, -1.0, -1.0, 1.0])
    T[2, 3] = 0.6
    K = np.array([[500, 0, 180], [0, 500, 120], [0, 0, 1.0]])
    return dict(rgb=rgb, depth_m=depth.copy(), measured_depth_m=depth, T_world_camera=T, K=K)


def test_one_camera_no_fit_or_completion_and_bore_excluded():
    fail = Mock(side_effect=AssertionError)
    with patch.object(circle_fit, "measure_circle", fail), patch.object(bbox, "peg_support", fail):
        peg, hole = coarse_detect({"wrist": scene()}, on_missing_depth=fail)
    fail.assert_not_called()
    np.testing.assert_allclose(peg["center_mm"], [-100, 0, 100])
    np.testing.assert_allclose(hole["center_mm"], [110, 0, 50])
    assert peg["difference_mm"] is None and peg["source"] == "raw"
    assert peg["views"]["wrist"]["measured_pixels"] > 0 and peg["score"] > 0


def test_both_views_report_disagreement_without_erasing_center():
    frames = dict(external=scene(), wrist=scene())
    frames["wrist"]["T_world_camera"][0, 3] = 0.004
    peg = coarse_detect(frames, ["peg"])[0]
    np.testing.assert_allclose(peg["center_mm"], [-98, 0, 100])
    np.testing.assert_allclose(peg["xy_difference_mm"], 4)
    assert "accepted" not in peg


def test_completed_estimate_is_labeled_and_never_used_for_precision():
    frame = scene()
    frame["measured_depth_m"].fill(0)
    completed = dict(frame, filled_mask=frame["measured_depth_m"] == 0)
    frames = {"external": frame}
    callback = Mock(return_value={"external": completed})
    peg, hole = coarse_detect(frames, on_missing_depth=callback)
    callback.assert_called_once()
    assert peg["source"] == hole["source"] == "completed"
    np.testing.assert_allclose(peg["center_mm"], [-100, 0, 100])
    assert peg["views"]["external"]["measured_pixels"] == 0
    assert measure_feature(frames, peg, "top_face")["center_mm"] is None
    assert coarse_detect(frames, ["peg"])[0]["source"] == "rgb_only"


def test_support_is_opt_in_and_cannot_discard_a_fit():
    frames = dict(external=scene(), wrist=scene())
    peg = coarse_detect(frames, ["peg"])[0]
    with (
        patch.object(circle_fit, "measure_circle", wraps=circle_fit.measure_circle) as fit,
        patch.object(bbox, "peg_support", side_effect=ValueError("missing data")) as support,
    ):
        face = measure_feature(frames, peg, "top_face")
        support.assert_not_called()
        assert "support_z_mm" not in face and face["diameter_mm"] > 0
        full = measure_feature(frames, peg, "top_face_and_support")
        assert fit.call_count == support.call_count == 2
    assert full["center_mm"] == face["center_mm"]
    assert full["issues"] and "accepted" not in full and "_face" not in full


def test_large_and_many_candidates_survive():
    frame = scene()
    rgb = frame["rgb"]
    rgb[:] = 105
    cv2.circle(rgb, (100, 120), 80, (240,) * 3, -1)
    for y in (50, 120, 190):
        for x in (205, 260, 315):
            cv2.circle(rgb, (x, y), 15, (220,) * 3, -1)
    items = coarse_detect({"external": frame}, ["peg"])
    assert len(items) == 10
    assert any(i["boxes"]["external"][2] - i["boxes"]["external"][0] > 144 for i in items)
    assert [i["score"] for i in items] == sorted([i["score"] for i in items], reverse=True)
