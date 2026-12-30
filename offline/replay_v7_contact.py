"""Offline counterfactual for finite wrench.jsonl traces. No device or control interface.

Each row uses time_s and world=[Fx,Fy,Fz,Mx,My,Mz] in base axes at the same
jaw origin, N and N·m. The initial interval must be known to be unloaded.
Speed statistics describe hypothetical caps and the zero-error damping term.
Recorded forces cannot predict motion, penetration, slip or seating.
"""

import argparse
import json
import math
from pathlib import Path

ARCHIVE = Path(__file__).resolve().parents[1] / "tests/data/shadow/wrench.jsonl"
# Frozen V7 counterfactual only. Never load the live station profile here.
CEILING_N = dict(seek=50., feed=10., spiral=50.)
FORCE_N, MOMENT_NM = 200., 8.
DETECT_N = 1.0
SETPOINT_N = {"seek": None, "feed": 2.0, "spiral": 1.0}
TARE_S, TARE_COUNT, CONTACT_COUNT = 1.0, 5, 5


def _samples(rows):
    previous = None
    for row in rows:
        t = float(row["time_s"])
        w = tuple(map(float, row["world"]))
        if len(w) != 6 or not all(map(math.isfinite, (t, *w))):
            raise ValueError("invalid archived time or wrench")
        if previous is not None and t < previous:
            raise ValueError("archive time went backwards")
        if previous == t:
            continue  # Repeated reads of one packet do not count twice.
        previous = t
        yield t, w


def _limit(w, phase=None):
    if math.hypot(*w[:3]) >= FORCE_N:
        return "force_limit"
    if math.hypot(*w[3:]) >= MOMENT_NM:
        return "moment_limit"
    if phase and math.hypot(*w[:3]) >= CEILING_N[phase]:
        return "phase_limit"
    return None


def replay(rows, phase, direction=(0, 0, -1)):
    """Score a single hypothetical phase after tare. Only aggregate evidence is returned."""
    target = SETPOINT_N[phase]
    size = math.hypot(*direction)
    if len(direction) != 3 or not math.isfinite(size) or size == 0:
        raise ValueError("expected a nonzero finite direction")
    axis = [x / size for x in direction]
    report = dict(
        profile="archived_v7", phase=phase, status="inconclusive", setpoint_N=target, detect_N=DETECT_N,
        force_ceiling_N=CEILING_N[phase], tare_samples=0,
        evidence_samples=0, contact_samples=0, first_contact_s=None, last_cap_mm_s=None,
        peak_compression_N=None, peak_lateral_term_mm_s=0.0, loaded_samples=0,
        automatic_unload=False,
    )
    initial, tare, start = [], None, None
    for t, w in _samples(rows):
        if start is None:
            start = t
        elapsed = t - start
        reason = _limit(w)
        if reason:
            return dict(report, status=reason, limit_source="world", time_s=elapsed)
        if tare is None:
            initial.append(w)
            report.update(tare_samples=len(initial), tare_span_s=elapsed)
            if elapsed >= TARE_S and len(initial) >= TARE_COUNT:
                tare = [math.fsum(channel) / len(initial) for channel in zip(*initial)]
                report["tare_world"] = tare
            continue

        delta = [v - ref for v, ref in zip(w, tare)]
        reason = _limit(delta, phase)
        if reason:
            return dict(report, status=reason, limit_source="delta", time_s=elapsed)
        force = delta[:3]
        axial = -sum(v * a for v, a in zip(force, axis))
        peak = report["peak_compression_N"]
        report["peak_compression_N"] = axial if peak is None else max(peak, axial)
        report["evidence_samples"] += 1
        if axial >= DETECT_N:
            if report["contact_samples"] == 0:
                report["first_contact_s"] = elapsed
            report["contact_samples"] += 1
        if phase == "seek":
            # Count distinct crossings or sustained above-threshold readings.
            # After the first hit the hypothetical advance stays paused.
            report["last_cap_mm_s"] = 0.0 if report["contact_samples"] else 4.0
            if report["contact_samples"] == CONTACT_COUNT:
                return dict(report, status="contact_confirmed", time_s=elapsed,
                            confirmation_span_s=elapsed - report["first_contact_s"])
        else:
            # Reuse the V6 load fraction and lateral damping (2 N·s/mm).
            # A spiral is a loaded phase. Neither phase asserts task success.
            loaded = phase == "spiral" or axial >= 0.45 * target
            report["loaded_samples"] += int(loaded)
            report["last_cap_mm_s"] = 1.0 if loaded else 2.0
            lateral = math.hypot(*(v + axial * a for v, a in zip(force, axis)))
            term = min(1.0, lateral / 2.0)
            report["peak_lateral_term_mm_s"] = max(report["peak_lateral_term_mm_s"], term)
    return dict(report, reason="insufficient_tare" if tare is None else "end_of_trace")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", nargs="?", type=Path, default=ARCHIVE)
    parser.add_argument("--direction", nargs=3, type=float, default=(0, 0, -1))
    args = parser.parse_args()
    with args.archive.open() as f:
        rows = [json.loads(line) for line in f if line.strip()]
    # These are independent replays over the same recorded data.
    result = dict(
        source=str(args.archive), rows=len(rows), offline=True,
        reference="jaw center, base XYZ, N and Nm", force_limit_N=FORCE_N,
        moment_limit_Nm=MOMENT_NM, direction=args.direction,
        phases=[replay(rows, phase, args.direction) for phase in SETPOINT_N],
    )
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
