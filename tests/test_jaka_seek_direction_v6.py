"""Run the real structured seek on VirtualPeg with a base-frame load plane."""

import numpy as np
import pytest
from test_jaka_seek_v5 import held, seek, station  # noqa: F401


@pytest.mark.parametrize("direction", [[0, 4, 0], [2, -1, -2], [-2, 1, 2]])
def test_seek_projection_and_fixed_hole_frame_without_retreat(held, monkeypatch, direction):  # noqa: F811
    b, arm = held
    axis = np.asarray(direction, dtype=float) / np.linalg.norm(direction)
    start = arm.tcp()[:3, 3] * 1000
    arm.floor = 30  # Disable the fixture's original horizontal floor.
    read = arm.read
    # The task-axis measurement and hole-axis guard have distinct projections.
    force = -6 * axis + 0.4 * np.cross(axis, [0, 0, 1])
    moment = np.array([1.0, -2.0, 3.0])  # N mm about the tip
    lever = arm.pose[:3, :3] @ arm.offset
    jaw_load = np.r_[force, (moment + np.cross(lever, force)) / 1000]
    touches = []

    def read_plane():
        packet = read()
        tip = arm.tcp()[:3, 3] * 1000
        if (tip - start) @ axis >= 1.5 - 1e-8:
            packet["wrench_world"] += jaw_load
            touches.append(tip)
        return packet

    monkeypatch.setattr(arm, "read", read_plane)
    data = seek(b, 3, direction=direction)
    assert data["result"] == "contact"
    assert data["direction"] == pytest.approx(axis, abs=1e-6)
    assert data["peak_axial_N"] == pytest.approx(6)
    tip = touches[0]
    assert data["contact_pose_mm"] == pytest.approx(tip)
    assert data["travel_mm"] == pytest.approx((tip - start) @ axis, abs=1e-6)
    assert data["relative_to_mouth_mm"] == pytest.approx(100 - tip[2], abs=1e-6)
    assert data["unloaded_mm"] == 0
    assert data["actual_tcp_mm"] == pytest.approx(tip)
    assert data["unload"]["lateral_N"] == pytest.approx(np.linalg.norm(force[:2]))
    assert data["unload"]["axial_N"] == pytest.approx(force[2])

    # The trace ends before unloading. Its axes remain tied to the hole, not the seek direction.
    h = np.array([1, -1, -1])
    assert data["contact_wrench"]["force_N"] == pytest.approx(force * h, abs=1e-6)
    assert data["contact_wrench"]["moment_Nmm"] == pytest.approx(moment * h, abs=1e-6)
    assert data["actual_delta_pose"][:3] == pytest.approx((tip - start) * h, abs=1e-6)
    assert data["delta_wrench"] == pytest.approx(np.r_[force * h, moment * h], abs=1e-6)
    assert b.h.geometry["hole"]["center_mm"] == [0, 400, 100]
    assert b.ep.robot_calls["move_until_contact"] == 1


def test_oblique_free_stroke_uses_only_vertical_component_of_clearance(held):  # noqa: F811
    b, arm = held
    arm.floor = 30
    b.h.geometry["peg"] = dict(support_z_mm=98)
    # The 4 mm stroke descends only 2.4 mm, within 3 mm of available vertical travel.
    data = seek(b, 4, direction=[4, 0, -3])
    assert data["result"] == "no_contact" and data["contact_pose_mm"] is None
    assert data["direction"] == pytest.approx([0.8, 0, -0.6])
    assert data["travel_mm"] == pytest.approx(4)
    assert data["actual_tcp_mm"] == pytest.approx([3.2, 400, 99.6])
    assert data["unloaded_mm"] == 0 and data["relative_to_mouth_mm"] is None


def test_horizontal_seek_checks_side_load_against_hole_axis(held, monkeypatch):  # noqa: F811
    b, arm = held
    read = arm.read

    def read_side_load():
        packet = read()
        if arm.tcp()[0, 3] * 1000 >= 0.25:
            packet["wrench_world"][0] -= 31.0
        return packet

    monkeypatch.setattr(arm, "read", read_side_load)
    reply = b.send(dict(skill="move_to_contact", direction=[2, 0, 0], max_dist_mm=1))
    receipt = reply["last_result"]
    assert receipt["status"] == "partial" and receipt["issues"] == ["lateral_limit"]
    assert receipt["data"]["result"] == "aborted" and "contact_evidence" not in reply
    assert receipt["data"]["abort"]["value"] == pytest.approx(31.) and b.s.possible_contact
    assert receipt["data"]["unload"]["status"] == "aborted" and not b.s.over
    assert receipt["data"]["unload"]["steps"] == 0
    assert 0.25 <= arm.tcp()[0, 3] * 1000 < .25 + 1.01 * arm.dt
