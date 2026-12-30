"""Retrospective RCM observations. Never issue commands or choose a correction."""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from operator import itemgetter

import numpy as np

from tools.contact.response_tools import U, ref


@dataclass(frozen=True)
class RotationLeg:
    """Indices are exclusive boundaries in the pre-unload packet stream."""

    command_mrad: float
    start: int
    turn_end: int
    hold_end: int
    back_end: int | None = None
    returned: int | None = None


def relative_load(wrench, baseline):
    """Changes in magnitudes are signed, unlike the norm of a vector difference."""
    delta = wrench - baseline
    lateral = np.linalg.norm(wrench[..., :2], axis=-1) - np.linalg.norm(baseline[:2])
    bend = np.linalg.norm(wrench[..., 3:5], axis=-1) - np.linalg.norm(baseline[3:5])
    return delta, lateral, bend


def plateau_size(samples, end=None):
    """Smallest tail spanning 400 ms and at least ten observations, if available."""
    end = len(samples) if end is None else end
    cutoff = samples[end - 1][0] - 0.4 + 1e-9
    start = bisect_right(samples, cutoff, hi=end, key=itemgetter(0)) - 1
    return min(end, max(10, end - start))


def rotation_window(samples, axis, leg, estimate, n_pre):
    """Measure at the tip in H. Both probe signs get their own preloaded reference.

    Servo phases indicate what was commanded. Measured displacement is retained
    through settling as the physical motion may lag the command.
    """
    if axis not in ("rx_mrad", "ry_mrad"):
        raise ValueError("Expected a measured RCM axis")
    i = U.index(axis)
    a, b, c = leg.start, leg.turn_end, leg.hold_end
    boundaries = [a, b, c]
    phases = ["turn", "hold"]
    if leg.back_end is not None or leg.returned is not None:
        boundaries.extend([leg.back_end, leg.returned])
        phases.extend(["return", "return_hold"])
    if (
        None in boundaries
        or not n_pre <= a
        or boundaries[-1] > len(samples)
        or any(hi <= lo for lo, hi in zip(boundaries[:-1], boundaries[1:], strict=True))
    ):
        raise ValueError("Invalid rotation sample boundaries")
    start = estimate(samples[a - n_pre : a])
    t0 = samples[a - 1][0]
    w0 = start["w"]
    times = np.asarray([s[0] for s in samples[a - n_pre : boundaries[-1]]])
    if not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("Need distinct sequential samples")

    def measure(p, r, w):
        du = ref.diff_pose(start, dict(p=p, r=r))
        dw, df, dm = relative_load(w, w0)
        return du, dw, df, dm

    def endpoint(hold_start, end):
        # Never pool samples across the command/hold boundary.
        state = estimate(samples[hold_start:end])
        du, dw, df, dm = measure(state["p"], state["r"], state["w"])
        return dict(
            stable=state["stable"],
            actual_H_mm_mrad=du,
            delta_wrench_H_N_Nmm=dw,
            lateral_change_N=df,
            bending_change_Nmm=dm,
            compression_N=-state["w"][2],
        )

    records = []
    for phase, lo, hi in zip(phases, boundaries[:-1], boundaries[1:], strict=True):
        for t, p, r, w in samples[lo:hi]:
            du, dw, df, dm = measure(p, r, w)
            records.append(
                dict(
                    phase=phase,
                    time_s=t,
                    dt_ms=1000 * (t - t0),
                    actual_H_mm_mrad=du,
                    delta_wrench_H_N_Nmm=dw,
                    lateral_change_N=df,
                    bending_change_Nmm=dm,
                )
            )
    during = records[: b - a]

    # Limit model context only. The local log retains every packet.
    def point(row):
        du = row["actual_H_mm_mrad"]
        return [
            row["dt_ms"],
            du[i],
            du[2],
            *row["delta_wrench_H_N_Nmm"],
            row["lateral_change_N"],
            row["bending_change_Nmm"],
        ]

    selected = np.unique(np.linspace(0, len(during) - 1, min(6, len(during))).round().astype(int))
    comp = [-s[3][2] for s in samples[a:c]]
    info = dict(
        command_mrad=leg.command_mrad,
        baseline_H_N_Nmm=w0,
        stable_start=start["stable"],
        start_abs95_H_N_Nmm=None if start.get("spread") is None else start["spread"][6:],
        turn_samples=len(during),
        turn_duration_ms=during[-1]["dt_ms"],
        max_packet_gap_ms=1000 * np.max(np.diff(times)),
        turn_points=[point(during[j]) for j in selected],
        first_hold_points=[point(row) for row in records[b - a : min(c - a, b - a + 2)]],
        mean_turn_bending_change_Nmm=np.mean([row["bending_change_Nmm"] for row in during]),
        mean_turn_lateral_change_N=np.mean([row["lateral_change_N"] for row in during]),
        min_turn_and_hold_compression_N=min(comp),
        outbound_end=endpoint(b, c),
        return_end=endpoint(leg.back_end, leg.returned) if leg.returned is not None else None,
    )
    trace = dict(
        baseline_time_s=t0, baseline_H_N_Nmm=w0, command_mrad=leg.command_mrad, preloaded_samples=n_pre, records=records
    )
    return ref.clean(info), ref.clean(trace)


def rotation_evidence(samples, axis, legs, estimate):
    summary = dict(
        axis=axis,
        frame="H",
        moment_reference="estimated_peg_tip",
        baseline="per-leg preloaded median, free tare unchanged",
        turn_columns=[
            "ms",
            "actual_mrad",
            "dz_mm",
            "dFx_N",
            "dFy_N",
            "dFz_N",
            "dMx_Nmm",
            "dMy_Nmm",
            "dMz_Nmm",
            "d_lateral_norm_N",
            "d_bending_norm_Nmm",
        ],
        legs=[],
    )
    traces = []
    for leg in legs:
        n_pre = plateau_size(samples, leg.start)
        info, trace = rotation_window(samples, axis, leg, estimate, n_pre)
        summary["legs"].append(info)
        traces.append(trace)
    counts = [trace["preloaded_samples"] for trace in traces]
    summary["baseline_samples"] = counts[0] if len(set(counts)) == 1 else counts
    return summary, traces
