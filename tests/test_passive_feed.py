"""Pure servo fixtures for insertion resistance, measured entry and fixed-Z contact legs."""
from types import SimpleNamespace

import numpy as np
import pytest

from skills.decision_contact import ContactCycle
from src.control.primitives import ContactPrimitives


class Point:
    dt = .008

    def __init__(self, axial, *, depth=0., stuck=False):
        self.axial, self.stuck = axial, stuck
        self.target = np.array([0., 0., -depth])
        self.actual = self.target.copy()
        self.commands, self.samples = [], []
        self.control = ContactPrimitives(self.read, self.move, period_s=self.dt, station_rates=True)
        self.control.mouth_mm = np.zeros(3)

    def read(self):
        tick = len(self.commands)
        row = dict(time_s=tick * self.dt, wrench_world=np.array([0., 0., self.axial(tick), 0., 0., 0.]),
                   limited=False, holding=True, tcp_pos_m=self.actual / 1000, target_m=self.target / 1000,
                   tcp_quat_wxyz=np.array([1., 0., 0., 0.]))
        if not self.samples or self.samples[-1]["time_s"] != row["time_s"]:
            self.samples.append(row)
        return row

    def move(self, dx, dr=(0., 0., 0.)):
        self.commands.append(np.array(dx))
        self.target += dx
        if not self.stuck:
            self.actual = self.target.copy()
        return self.read()

    def feed(self, pattern="none", *, resume=False):
        return self.control.guarded_insert("-z", 2., dict(timeout_s=1.), pattern, None,
                                           travel_limit_mm=4., resume=resume)


@pytest.mark.parametrize("pattern", ["spiral", "wiggle", "none"])
def test_rim_and_bore_use_same_one_sided_resistance_rule(pattern):
    # The former rim pressure target caused reversal at 1.3 N.
    sequence = [1.3, 1.3, 1.8, 2.5, 2., .05, 1.3]

    def force(tick):
        return sequence[tick] if tick < len(sequence) else 0.

    rim, bore = Point(force), Point(force, depth=2.7)
    for point, result in ((rim, rim.feed(pattern)), (bore, bore.feed(resume=True))):
        trace = result.force_trace_summary
        assert trace["axial_control"] == "passive_feed" and trace["axial_resistance_N"] == 2.
        speed = -np.array(point.commands)[:, 2] / point.dt
        assert np.all((0. <= speed) & (speed <= 1. + 1e-9))
        assert speed[0] == pytest.approx(.2)
        assert 0. < speed[2] <= speed[0]
        assert speed[3] == speed[4] == 0.
        assert speed[5] > 0. and speed[6] == pytest.approx(speed[0])
    if pattern != "none":
        assert np.linalg.norm(rim.commands[5][:2]) > 0.


def test_low_load_and_commanded_travel_cannot_manufacture_entry():
    point = Point(lambda tick: 1.2 if tick == 0 else 0., stuck=True)
    result = point.feed("spiral")
    trace = result.force_trace_summary
    assert trace["reason"] == "timeout" and not trace["entered"] and not result.success
    assert result.inserted_depth == 0. and point.target[2] < -.1
    assert trace["search_samples"] > 1 and trace["measured_sweep_mm"] == 0.


def test_sustained_resistance_does_not_start_an_axial_retraction():
    point = Point(lambda tick: 2.6, depth=2.7)
    result = point.feed(resume=True)
    assert result.force_trace_summary["reason"] == "jam"
    assert result.inserted_depth == pytest.approx(2.7)
    assert point.commands and np.all(np.array(point.commands)[:, 2] == 0.)


def test_passive_feed_retains_local_limits_before_next_increment():
    point = Point(lambda tick: 0. if tick == 0 else 3.)
    point.control.limits["force_N"] = 2.5
    result = point.feed()
    assert result.force_trace_summary["abort"]["reason"] == "force_limit"
    assert len(point.commands) == 1


@pytest.mark.parametrize("name,args", [
    ("apply_correction", dict(direction="+x")), ("probe_contact", dict(axis="x_mm")),
])
def test_confirmed_touch_can_relax_to_zero_during_fixed_z_legs(name, args):
    point = Point(lambda tick: 1.1 if tick <= 3 else 0.)
    port = SimpleNamespace(reference=np.zeros(6), offset=np.zeros(3), region=SimpleNamespace(mouth=np.zeros(3)),
                           m=dict(rotation_speed_deg_s=1.5))
    host = SimpleNamespace(port=port, contact_samples=point.samples)
    cycle = ContactCycle(name, args)
    cycle.amount, cycle.reach = .02, 1.
    cycle.settle_min_s, cycle.settle_max_s = .5, 1.5
    result = cycle._run(point.control, host)
    assert result.executed and result.reason == "returned"
    moves = np.array(point.commands)
    assert np.all(moves[:, 2] == 0.)
    assert np.argmax(moves[:, 0] > 0.) * point.dt < .6
    assert np.sum(np.abs(moves[:, 0])) == pytest.approx(.08 if cycle.probing else .02)
    assert point.actual[0] == pytest.approx(0. if cycle.probing else .02)


def test_lateral_correction_does_not_wait_for_a_force_plateau():
    values = (4., 3., 2., .1, 1., 3.)
    point = Point(lambda tick: 1.1 if tick <= 3 else values[(tick - 4) % len(values)])
    host = SimpleNamespace(contact_samples=point.samples)
    cycle = ContactCycle("apply_correction", dict(direction="+x"))
    cycle.amount, cycle.reach = .04, 1.
    result = cycle._run(point.control, host)
    assert result.executed and result.reason == "returned"
    assert point.actual == pytest.approx([.04, 0., 0.])
    assert len(point.commands) == 3 + int(np.ceil(.04 / (.2 * point.dt)))
    assert all(dx[0] > 0 and dx[2] == 0 for dx in point.commands[3:])
