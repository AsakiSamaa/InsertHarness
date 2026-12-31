"""Check the teleoperation part against the station planner with virtual feedback."""
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from test_jaka_seek_v5 import held as held
from test_jaka_structured import isolate as isolate, station as station

from src.planning.workpiece import Workpiece


PEG01 = Workpiece.load(Path(__file__).resolve().parents[1] / "config/parts/peg01.json")


@pytest.mark.parametrize("target", [22., 22.3])
def test_nominal_depth_and_explicit_feed_target(held, target):
    b, arm = held
    b.h.workpiece = PEG01
    arm.floor = 22.
    reply = b.send(dict(skill="act_on_contact", target_depth_mm=target))
    receipt = reply["last_result"]
    assert receipt["status"] == "ok", receipt
    assert receipt["data"]["target_insert_depth_mm"] == target
    assert PEG01.hole_depth_mm == 22.
    observation = reply["contact_evidence"]["stop_observation"]
    assert observation["depth_mm"] == pytest.approx(arm.floor, abs=.02)
    assert observation["target_gap_mm"] == pytest.approx(target - observation["depth_mm"], abs=1e-5)


@pytest.mark.parametrize("part", [PEG01, replace(PEG01, hole_depth_mm=None), None],
                         ids=["nominal", "unknown_depth", "no_part_file"])
def test_station_without_an_initial_target_uses_bounded_travel(held, part):
    b, arm = held
    b.h.workpiece = part
    b.h.depth_report = dict(accepted=True, depth_mm=6., conflict=False)
    arm.floor = 22.
    reply = b.send(dict(skill="act_on_contact"))
    controller = reply["contact_evidence"]["controller"]
    assert controller["target_depth_mm"] is None
    assert controller["travel_limit_mm"] == 25.
    assert controller["inserted_depth_mm"] == pytest.approx(arm.floor, abs=.02)
    assert reply["contact_evidence"]["stop_observation"]["target_gap_mm"] is None


@pytest.mark.parametrize("target,support_z,grip", [(25.1, None, 40.), (22., 79., 40.), (22., None, 21.)])
def test_physical_limits_still_block_before_motion(held, target, support_z, grip):
    b, arm = held
    b.h.workpiece = PEG01
    # Keep the same 2 mm approach height when changing how much pin protrudes.
    arm.offset[2] = grip
    arm.pose[2, 3] = (102. + grip) / 1000.
    b.v.tool = b.v.tool[0], tuple(arm.offset)
    if support_z is not None:
        b.h.geometry["peg"] = dict(support_z_mm=support_z)
    start = arm.pose.copy()
    stamp = arm.t
    receipt = b.send(dict(skill="act_on_contact", target_depth_mm=target))["last_result"]
    assert receipt["status"] == "blocked", receipt
    assert "clearance or travel limit" in str(receipt)
    assert arm.t == stamp
    np.testing.assert_array_equal(arm.pose, start)
