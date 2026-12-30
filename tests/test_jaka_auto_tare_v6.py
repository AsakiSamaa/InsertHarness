"""Run the structured contact entry through the real stationary sampler on VirtualPeg."""

from unittest.mock import patch

import numpy as np
import pytest
from test_jaka_seek_v5 import held, seek  # noqa: F401
from test_jaka_structured import station  # noqa: F401

from skills.tcp import Contact


@pytest.fixture
def untared(held):  # noqa: F811
    b, arm = held
    p, h = b.p, b.h
    # Keep the simulated sensor bias, discarding only the station's reference.
    p.reference = p.tare_info = None
    read = p.read

    def live_read():
        if p.reference is None:
            arm.t += arm.dt  # Fresh packets while stationary, before any command.
        return read()

    p.read = live_read
    with patch.object(h, "_reference_wrench", wraps=Contact._reference_wrench.__get__(h)) as tare, patch.object(
        h, "dispatch", wraps=h.dispatch
    ) as dispatch:
        yield b, arm, tare
        assert sum(c.args[0] == "reference_wrench" for c in dispatch.call_args_list) == tare.call_count


def test_first_seek_then_probe_and_correct_share_the_free_reference(untared):
    b, arm, tare = untared
    data = seek(b, 3)
    assert data["result"] == "contact" and b.count == 1
    assert data["auto_tare"] is True
    assert data["contact_wrench"]["force_N"] == pytest.approx([0, 0, -2])
    assert b.p.tare_info["samples"] >= 10
    np.testing.assert_allclose(b.p.reference, arm.reference)
    reference = b.p.reference
    assert b.send(dict(skill="probe_contact", axis="x_mm"))["contact_evidence"]["probe"]["paired"]
    assert b.send(dict(skill="apply_correction", direction="+x"))["contact_evidence"]["executed"]
    assert b.p.reference is reference
    tare.assert_called_once()


@pytest.mark.parametrize("before", ["none", "no_contact", "manual"])
def test_feed_automatically_tares_only_when_needed(untared, before):
    b, arm, tare = untared
    arm.floor = 4
    if before == "no_contact":
        assert seek(b, 0.5)["result"] == "no_contact"
    elif before == "manual":
        assert b.send(dict(skill="reference_wrench"))["last_result"]["status"] == "ok"
    assert tare.call_count == int(before != "none")
    reply = b.send(dict(skill="act_on_contact", target_depth_mm=4))
    assert reply["last_result"]["status"] == "ok", reply["last_result"]
    assert bool(reply["last_result"]["data"].get("auto_tare")) == (before == "none")
    assert b.ep.robot_calls["guarded_insert"] == 1
    assert b.count == 1 + int(before != "none")
    np.testing.assert_allclose(b.p.reference, arm.reference)
    tare.assert_called_once()


@pytest.mark.parametrize("reason", ["prior_contact", "at_mouth", "lost_hold", "no_tip"])
def test_no_automatic_zero_without_a_free_held_tip(untared, reason):
    b, arm, tare = untared
    if reason == "prior_contact":
        b.s.possible_contact = True
    elif reason == "at_mouth":
        arm.pose[2, 3] = 0.140  # A steady 2 N reaction could look like a stationary bias.
    elif reason == "lost_hold":
        read = b.p.read
        b.p.read = lambda: dict(read(), holding=False)
        b.v.reconcile()  # The agent now submits against the updated, empty hand.
    else:
        b.v.clear_tip()
    pose = arm.pose.copy()
    reply = b.send(dict(skill="move_to_contact", max_dist_mm=3))
    assert reply["last_result"]["data"]["executed"] is False
    tare.assert_not_called()
    assert b.p.reference is None and b.p.tare_info is None
    np.testing.assert_array_equal(arm.pose, pose)


def test_unstable_free_window_is_not_an_interrupted_move(untared):
    b, arm, tare = untared
    pose, read = arm.pose.copy(), b.p.read

    def noisy_read():
        row = read()
        row["wrench_world"][0] += 0.3 * (round(arm.t / arm.dt) % 2)
        return row

    b.p.read = noisy_read
    receipt = b.send(dict(skill="act_on_contact"))["last_result"]
    tare.assert_called_once()
    assert receipt["data"]["executed"] is False and b.p.reference is None
    assert not b.s.possible_contact
    np.testing.assert_array_equal(arm.pose, pose)


@pytest.mark.parametrize("action", [
    dict(skill="move_to_contact", max_dist_mm=0),
    dict(skill="act_on_contact", target_depth_mm=99),
])
def test_blocked_request_cannot_leave_its_new_reference_installed(untared, action):
    b, arm, tare = untared
    pose = arm.pose.copy()
    reply = b.send(action)
    if action.get("max_dist_mm") == 0:
        assert reply["event"] == "invalid_plan" and not reply["attempted_steps"]
        tare.assert_not_called()
    else:
        receipt = reply["last_result"]
        assert receipt["status"] == "blocked" and receipt["data"]["executed"] is False
    assert b.p.reference is None and b.p.tare_info is None
    np.testing.assert_array_equal(arm.pose, pose)
    samples_before_retry = tare.call_count
    assert seek(b, 0.5)["auto_tare"] is True
    assert tare.call_count == samples_before_retry + 1


def test_blocked_request_preserves_an_existing_manual_reference(untared):
    b, _, tare = untared
    assert b.send(dict(skill="reference_wrench"))["last_result"]["status"] == "ok"
    reference, info = b.p.reference, b.p.tare_info
    receipt = b.send(dict(skill="act_on_contact", target_depth_mm=99))["last_result"]
    assert receipt["data"]["executed"] is False
    assert b.p.reference is reference and b.p.tare_info is info
    assert not seek(b, 0.5).get("auto_tare")
    tare.assert_called_once()
