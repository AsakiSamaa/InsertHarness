"""Offline feedback traces for load-related guarded feed stops."""

import numpy as np
import pytest

from src.control.primitives import ContactPrimitives


def feed(rows, target):
    """Replay measured depth and tared loads, independently of the commanded depth."""
    reference = np.array([.2, .1, .4, .01, .02, .03])
    goal = np.array([0., 0., -rows[0][0]])
    times = []

    def sample():
        i = len(times)
        depth, axial, side, moment = rows[min(i, len(rows) - 1)]
        times.append(i * .01 + (.004 if i % 2 else 0.))  # Vary the feedback interval.
        return dict(time_s=times[-1], limited=False, target_m=goal / 1000,
                    tcp_pos_m=np.array([0., 0., -depth]) / 1000,
                    tcp_quat_wxyz=np.array([1., 0., 0., 0.]),
                    wrench_world=reference + [0., side, axial, moment, 0., 0.])

    def step(dx, dr):
        goal[:] += dx
        return sample()

    control = ContactPrimitives(sample, step)
    control.load = reference
    control.mouth_mm = np.zeros(3)
    result = control.guarded_insert("-z", 2., {}, "none", target, resume=True,
                                    travel_limit_mm=8. if target is None else None)
    return result, times


def check_window(result, times, start, condition, minimum):
    observation = result.force_trace_summary["stop_observation"]
    assert observation["condition"] == condition
    assert observation["time_s"] == times[-1]
    assert observation["window_samples"] == len(times) - start
    assert observation["window_s"] == times[-1] - times[start]
    assert times[-2] - times[start] <= minimum <= observation["window_s"]
    assert observation["depth_mm"] == result.inserted_depth
    assert observation["depth_change_mm"] == pytest.approx(.01)
    assert observation["window_start_depth_mm"] == pytest.approx(result.inserted_depth - .01)
    assert observation["axial_N"] == pytest.approx(2.1)
    assert observation["lateral_N"] == pytest.approx(.09)
    assert observation["moment_Nm"] == pytest.approx(.03)
    assert observation["axial_min_N"] == pytest.approx(1.8)
    assert observation["axial_max_N"] == pytest.approx(2.1)
    assert observation["lateral_peak_N"] == pytest.approx(.15)
    assert observation["moment_peak_Nm"] == pytest.approx(.08)
    return observation


def stop_at(depth):
    return [(depth, 1.8, .15, .08), (depth + .01, 2.1, .09, .03)]


def test_target_window_counts_from_last_depth_reset():
    rows = [(3.8, 3., .3, .13)] * 5 + stop_at(3.87)
    result, times = feed(rows, 4.)
    assert result.success and result.force_trace_summary["reason"] == "seated"
    observation = check_window(result, times, 5, "target_window", .16)
    assert observation["target_gap_mm"] == pytest.approx(.12)


@pytest.mark.parametrize("target", [4.5, None])
def test_quiet_stop_counts_only_its_final_creep_window(target):
    rows = [(3. + i * .01, 0., 0., 0.) for i in range(58)]
    rows += [(3.58, 3., .3, .13)] * 5 + stop_at(3.64)
    result, times = feed(rows, target)
    trace = result.force_trace_summary
    assert not result.success and trace["reason"] == "bottom_candidate"
    assert trace["bottom_evidence"]["candidate"]
    observation = check_window(result, times, 63, "quiet_stop", .18)
    assert observation["window_samples"] == trace["bottom_evidence"]["stable_samples"]
    assert observation["window_s"] == trace["bottom_evidence"]["stable_s"]
    if target is None:
        assert observation["target_gap_mm"] is None
    else:
        assert observation["target_gap_mm"] == pytest.approx(.85)


@pytest.mark.parametrize("target,reason,condition", [
    (4.5, "bottom_candidate", "near_target_stall"),
    (6., "jam", "advance_stall"),
    (None, "jam", "advance_stall"),
])
def test_resumed_stall_without_quiet_stop_counts_from_last_progress(target, reason, condition):
    rows = [(3.90, 3., .3, .13)] * 5 + stop_at(3.94)
    result, times = feed(rows, target)
    trace = result.force_trace_summary
    assert not result.success and trace["reason"] == reason
    assert not trace["bottom_evidence"]["candidate"]
    assert trace["bottom_evidence"]["reason"] == "insufficient_advance"
    check_window(result, times, 5, condition, .32)


def test_earlier_quiet_pulse_outside_target_range_does_not_label_later_stall():
    rows = [(2.4 + i * .01, 0., 0., 0.) for i in range(55)]
    rows += [(2.95, 3., .3, .13)] * 25 + stop_at(3.05)
    result, times = feed(rows, 4.5)
    trace = result.force_trace_summary
    assert trace["reason"] == "bottom_candidate"
    assert trace["bottom_evidence"]["candidate_depth_mm"] == pytest.approx(2.95)
    check_window(result, times, 80, "near_target_stall", .32)


def test_local_abort_preempts_target_window():
    result, times = feed([(3.9, 2., 0., 0.)] * 16 + [(3.9, 11., 0., 0.)], 4.)
    assert len(times) == 17
    assert result.force_trace_summary["reason"] == "force_limit"
    assert result.force_trace_summary["stop_observation"] is None


def test_search_exhaustion_does_not_report_an_inside_stall():
    result, _ = feed([(0., 2., 0., 0.)], 4.)
    assert result.force_trace_summary["reason"] == "search_exhausted"
    assert result.force_trace_summary["stop_observation"] is None
