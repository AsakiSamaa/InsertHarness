"""Offline rays, fitted components and TCP origins. No robot or provider."""

import numpy as np
import pytest
from src.vision import inhand

from harness.decisions import tip_vector
from tools.contact.structured_feedback import alignment, shaft_evidence
from tools.contact.wrench import active_tcp_wrench


def shaft_view(tilt, occluded):
    """Intersect camera rays with a finite cylinder, with optional foreground occlusion."""
    radius, distance, focal = 6., 400., 700.
    v, u = np.indices((160, 160))
    x, z = (u - 80) / focal, (80 - v) / focal
    c, s = np.cos(np.deg2rad(tilt)), np.sin(np.deg2rad(tilt))
    lateral = x * c - z * s
    disc = (1 + lateral**2) * radius**2 - (distance * lateral)**2
    d = (distance - np.sqrt(np.maximum(disc, 0))) / (1 + lateral**2)
    on_peg = (disc >= 0) & (np.abs((x * s + z * c) * d) < 25)
    depth = np.where(on_peg, d / 1000, 1.)
    if occluded:
        depth[90:] = 0.2
    T = np.eye(4)
    T[:3, :3] = [[1, 0, 0], [0, 0, 1], [0, -1, 0]]
    T[1, 3] = -distance / 1000
    frame = dict(measured_depth_m=depth, K=np.array([[focal, 0, 80], [0, focal, 80], [0, 0, 1]]),
                 T_world_camera=T)
    return frame, np.array([s, 0., c])


@pytest.mark.parametrize("tilt", [0, 5, -5])
@pytest.mark.parametrize("occluded", [False, True])
@pytest.mark.parametrize("noise_mm", [0., 1.5])
def test_no_table_or_length_and_no_tip_inferred_at_occlusion(tilt, occluded, noise_mm):
    frame, up = shaft_view(tilt, occluded)
    z = frame["measured_depth_m"]
    z += np.random.default_rng(541).normal(0, noise_mm / 1000, z.shape)
    fit = inhand.fit_shaft(frame, 25 * up, None, 6.)
    np.testing.assert_allclose(fit.axis_down, -up, atol=.01 if noise_mm else 1e-6)
    if occluded:
        assert fit.tip_mm is None and fit.endpoint is None
    else:
        np.testing.assert_allclose(fit.tip_mm, -25 * up, atol=.6)


def test_filled_background_cannot_establish_a_visible_endpoint():
    frame, up = shaft_view(5., False)
    frame["filled_mask"] = frame["measured_depth_m"] == 1.
    fit = inhand.fit_shaft(frame, 25 * up, None, 6.)
    assert fit.tip_mm is None
    np.testing.assert_allclose(fit.axis_down, -up, atol=1e-6)


@pytest.mark.parametrize("radius,length", [(1., 2.), (25., 160.)])
def test_diagnostics_do_not_suppress_solvable_sparse_axis(monkeypatch, radius, length):
    theta, z = np.mgrid[0:2*np.pi:8j, 0.4:0.6:4j]
    pts = np.column_stack((4 + radius*np.cos(theta.ravel()), radius*np.sin(theta.ravel()), length*z.ravel()))
    monkeypatch.setattr(inhand, "_returns", lambda *args: pts)
    fit = inhand.fit_shaft({}, np.zeros(3), length, radius)
    assert fit.points == 32 and fit.visible_span_mm < length * .32
    assert fit.condition_number is not None
    assert fit.lateral_offset_mm == pytest.approx(4.)
    assert fit.tip_mm is None and np.isfinite(fit.axis_down).all()


def test_single_endpoint_and_axis_are_independent():
    # No second camera, support, bore, or tilt estimate is needed to report an endpoint.
    report = dict(views=dict(external=dict(tip_mm=[0, 0, 1])), hand_to_tip_mm=[0, 0, 260])
    obs = shaft_evidence(report, np.eye(3))
    assert obs["axis"] is None and tip_vector(obs, 1.) == [0, 0, 260]
    out = alignment(np.eye(4), obs, dict(center_mm=[1, 2, 5]))
    np.testing.assert_allclose(out["tip_offset_xy_mm"], [-1, 2])
    assert out["tilt_deg"] is None
    port = type("Port", (), dict(offset=obs["hand_to_tip_mm"]))()
    row = dict(holding=True, tcp_quat_wxyz=[1, 0, 0, 0], wrench_world=[1, 0, 0, 0, 0, 0],
               tcp_pos_m=np.zeros(3), time_s=3.)
    wrench = active_tcp_wrench(port, row, None)
    np.testing.assert_allclose(wrench["moment_Nm"], [0., -.26, 0.])
    report = dict(views=dict(wrist=dict(axis_down=[0., 0., -1.])), difference_mm=9.)
    obs = shaft_evidence(report, np.eye(3))
    out = alignment(np.eye(4), obs, None)
    assert out["tilt_deg"] == 0 and out["tip_base_mm"] is None
    report["hand_to_tip_mm"] = [0., 0., 20.]
    assert tip_vector(report, 1.) == [0., 0., 20.]
